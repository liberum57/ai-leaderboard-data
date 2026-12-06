#!/usr/bin/env python3
"""
Offline unit & fault-tolerance tests for scripts/fetch_leaderboard.py and config/model_map.json.
Runs with Python stdlib unittest (zero extra dependencies, zero network/API quota usage).
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import fetch_leaderboard as fl  # noqa: E402


class ConfigValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config_path = ROOT_DIR / "config" / "model_map.json"
        self.config = fl.load_json_file(self.config_path)

    def test_config_loads_with_required_sections(self) -> None:
        self.assertIsInstance(self.config, dict)
        for section in ("arena", "selection", "reasoning_tiers", "matching", "tags", "value_score"):
            self.assertIn(section, self.config, f"Missing required section '{section}' in model_map.json")

        variant = self.config["arena"]["variant"]
        self.assertIn(variant, self.config["arena"]["parquet_urls"])
        self.assertTrue(self.config["arena"]["parquet_urls"][variant].startswith("https://"))

    def test_open_weights_regex_patterns_compile(self) -> None:
        patterns = self.config["tags"].get("open_weights_name_patterns", [])
        self.assertIsInstance(patterns, list)
        for pat in patterns:
            re.compile(pat, flags=re.IGNORECASE)

    def test_explicit_map_and_overrides_types(self) -> None:
        explicit = self.config["matching"].get("explicit_map", {})
        self.assertIsInstance(explicit, dict)
        for k, v in explicit.items():
            self.assertIsInstance(k, str)
            self.assertTrue(v is None or isinstance(v, str), f"Invalid explicit_map value for {k}: {v!r}")

        overrides = self.config["tags"].get("overrides", {})
        for flag_name, flag_map in overrides.items():
            self.assertIsInstance(flag_map, dict)
            for mk, mv in flag_map.items():
                self.assertIsInstance(mv, bool, f"Override {flag_name}.{mk} must be bool")


class ParsingAndFormulaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = fl.load_json_file(ROOT_DIR / "config" / "model_map.json")
        assert self.config is not None

    def test_strict_performance_v3_ignores_legacy_performance(self) -> None:
        legacy_only = {
            "performance": {
                "median_output_tokens_per_second": 199.5,
                "median_time_to_first_token_seconds": 1.2,
            },
            "performance_v3": None,
        }
        res_legacy = fl.extract_aa_performance_v3(legacy_only)
        self.assertIsNone(res_legacy["output_tokens_per_second"])
        self.assertIsNone(res_legacy["time_to_first_token_seconds"])

        with_v3 = {
            "performance": {"median_output_tokens_per_second": 999.0},
            "performance_v3": {
                "mean_output_tokens_per_second": 123.456,
                "mean_time_to_first_token_seconds": 2.345,
                "mean_time_to_first_answer_token_seconds": 5.678,
            },
        }
        res_v3 = fl.extract_aa_performance_v3(with_v3)
        self.assertEqual(res_v3["output_tokens_per_second"], 123.46)
        self.assertEqual(res_v3["time_to_first_token_seconds"], 2.35)
        self.assertEqual(res_v3["time_to_first_answer_token_seconds"], 5.68)

    def test_blended_3to1_price_calculation(self) -> None:
        item = {"pricing": {"price_1m_input_tokens": 4.0, "price_1m_output_tokens": 20.0}}
        pricing = fl.extract_aa_pricing(item)
        self.assertEqual(pricing["blended_3to1_per_1m"], 8.0)

        zero_item = {"pricing": {"price_1m_input_tokens": 0.0, "price_1m_output_tokens": 0.0}}
        self.assertEqual(fl.extract_aa_pricing(zero_item)["blended_3to1_per_1m"], 0.0)

        partial_item = {"pricing": {"price_1m_input_tokens": 2.0, "price_1m_output_tokens": None}}
        self.assertIsNone(fl.extract_aa_pricing(partial_item)["blended_3to1_per_1m"])

    def test_arena_score_column_autodetection(self) -> None:
        self.assertEqual(fl.detect_column(["model_name", "rating"], fl.ARENA_SCORE_CANDIDATE_COLS, "score"), "rating")
        self.assertEqual(fl.detect_column(["model_name", "score"], fl.ARENA_SCORE_CANDIDATE_COLS, "score"), "score")
        self.assertEqual(fl.detect_column(["model_name", "index_score"], fl.ARENA_SCORE_CANDIDATE_COLS, "score"), "index_score")
        with self.assertRaises(RuntimeError):
            fl.detect_column(["model_name", "unknown"], fl.ARENA_SCORE_CANDIDATE_COLS, "score")

    def test_effort_tier_extraction_and_product_name_safety(self) -> None:
        tier_cfg = self.config["reasoning_tiers"]
        clean, base, tier = fl.extract_effort_tier(
            "Claude Fable 5.2 (Max, Default Fallback)", "claude-fable-5-2", None, tier_cfg
        )
        self.assertEqual(clean, "Claude Fable 5.2 (Max)")
        self.assertEqual(base, "Claude Fable 5.2")
        self.assertEqual(tier, "Max")

        # Must NOT strip product name "Max" from "Qwen4 Max"
        clean_q, base_q, tier_q = fl.extract_effort_tier("Qwen4 Max", "qwen4-max", None, tier_cfg)
        self.assertEqual(clean_q, "Qwen4 Max")
        self.assertEqual(base_q, "Qwen4 Max")
        self.assertIsNone(tier_q)

        # Multi-parentheses + double spaces must NOT cause slice-index corruption
        clean_s, base_s, tier_s = fl.extract_effort_tier(
            "Model   Alpha  (2026)  (High, Default Fallback)", "model-alpha", None, tier_cfg
        )
        self.assertEqual(clean_s, "Model Alpha (2026) (High)")
        self.assertEqual(base_s, "Model Alpha (2026)")
        self.assertEqual(tier_s, "High")

    def test_arena_shard_selection_and_latest_publish_date_filtering(self) -> None:
        # Must prefer latest-* over 60MB full-* archive, and non-full over full-*
        self.assertEqual(
            fl.select_arena_parquet_shards(
                ["text_style_control/full-00000-of-00001.parquet", "text_style_control/latest-00000-of-00001.parquet"]
            ),
            ["text_style_control/latest-00000-of-00001.parquet"],
        )
        self.assertEqual(
            fl.select_arena_parquet_shards(
                ["text_style_control/full-00000-of-00001.parquet", "text_style_control/current-00000-of-00001.parquet"]
            ),
            ["text_style_control/current-00000-of-00001.parquet"],
        )

        # Even if a Parquet contains mixed historical publish dates, only max(leaderboard_publish_date) rows survive
        mixed_rows = [
            {"model_name": "Model A", "rating": 1600.0, "rank": 1, "category": "overall", "leaderboard_publish_date": "2025-01-01"},
            {"model_name": "Model A", "rating": 1480.0, "rank": 5, "category": "overall", "leaderboard_publish_date": "2026-12-01"},
            {"model_name": "Model B", "rating": 1520.0, "rank": 1, "category": "overall", "leaderboard_publish_date": "2026-12-01"},
        ]
        cols = ["model_name", "rating", "rank", "category", "leaderboard_publish_date"]
        with mock.patch.object(fl, "download_arena_parquet_rows", return_value=(mixed_rows, cols, ["mock://arena"])):
            recs, pub_date, _ = fl.fetch_arena_models(None, self.config)
        self.assertEqual(pub_date, "2026-12-01")
        self.assertEqual([r["model_name"] for r in recs], ["Model B", "Model A"])
        model_a = next(r for r in recs if r["model_name"] == "Model A")
        self.assertEqual(model_a["score"], 1480.0)
        self.assertEqual(model_a["rank"], 5)

    def test_hex_color_normalization(self) -> None:
        self.assertEqual(fl.normalize_hex_color("black"), "#000000")
        self.assertEqual(fl.normalize_hex_color("#fff"), "#ffffff")
        self.assertEqual(fl.normalize_hex_color("#34A853"), "#34A853")
        self.assertIsNone(fl.normalize_hex_color(""))

    def test_fetch_aa_raises_when_zero_scored_models(self) -> None:
        unscored = [
            {"id": "m1", "slug": "m1", "name": "Model 1", "evaluations": {}},
            {"id": "m2", "slug": "m2", "name": "Model 2", "evaluations": {"other_metric": 99}},
        ]
        with (
            mock.patch.dict("os.environ", {"AA_API_KEY": "test-key"}),
            mock.patch.object(fl, "fetch_aa_raw_pages", return_value=(unscored, {})),
        ):
            with self.assertRaisesRegex(RuntimeError, "0 have an intelligence_index"):
                fl.fetch_aa_models(None, self.config)


class MatchingAndFaultToleranceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = fl.load_json_file(ROOT_DIR / "config" / "model_map.json")
        assert self.config is not None

    def test_conservative_matching_blocks_false_positives(self) -> None:
        arena_records = [
            {"model_name": "Gemini 4 Neon (High)", "base_name": "Gemini 4 Neon", "effort_tier": "High", "score": 1512.23, "rank": 3, "organization": "google", "license": "Proprietary"},
            {"model_name": "Muse Wonder (Max)", "base_name": "Muse Wonder", "effort_tier": "Max", "score": 1511.90, "rank": 4, "organization": "meta", "license": "Proprietary"},
            {"model_name": "Kimi K3 (Max)", "base_name": "Kimi K3", "effort_tier": "Max", "score": 1487.90, "rank": 22, "organization": "moonshot", "license": "Kimi K3 license"},
            {"model_name": "DeepSeek-V4.1-Flash-20260910 (Max)", "base_name": "DeepSeek-V4.1-Flash-20260910", "effort_tier": "Max", "score": 1474.37, "rank": 43, "organization": "deepseek", "license": "MIT"},
        ]
        lookup = fl.build_arena_lookup(arena_records, self.config)

        # Valid same-series tier fallback: Gemini 4 Neon (xHigh) -> Gemini 4 Neon (High)
        rec, mtype = fl.match_model_to_arena(
            {"aa_slug": "gemini-4-neon", "name": "Gemini 4 Neon (xHigh)", "base_name": "Gemini 4 Neon", "effort_tier": "xHigh", "creator": "Google"},
            lookup,
            self.config,
            allow_series_fallback=True,
        )
        self.assertIsNotNone(rec)
        self.assertEqual(rec["model_name"], "Gemini 4 Neon (High)")
        self.assertEqual(mtype, "series_tier_fallback")

        # Distinct models / mismatched low tier MUST still return None without needing static null blocks
        for blocked in (
            {"aa_slug": "muse-wonder-full", "name": "Muse Wonder Full (Max)", "base_name": "Muse Wonder Full", "effort_tier": "Max", "creator": "Meta"},
            {"aa_slug": "kimi-k3-low", "name": "Kimi K3 (Low)", "base_name": "Kimi K3", "effort_tier": "Low", "creator": "Kimi"},
            {"aa_slug": "deepseek-v4-1-flash-1017", "name": "DeepSeek V4.1 Flash 1017 (Max)", "base_name": "DeepSeek V4.1 Flash 1017", "effort_tier": "Max", "creator": "DeepSeek"},
        ):
            rec_b, mtype_b = fl.match_model_to_arena(blocked, lookup, self.config, allow_series_fallback=True)
            self.assertIsNone(rec_b, f"Should NOT match {blocked['aa_slug']}")
            self.assertIsNone(mtype_b)

        # And if Arena later adds Muse Wonder Full (Max), it matches automatically (no stale null block)
        arena_with_new = arena_records + [
            {"model_name": "Muse Wonder Full (Max)", "base_name": "Muse Wonder Full", "effort_tier": "Max", "score": 1520.0, "rank": 2, "organization": "meta", "license": "Proprietary"},
        ]
        lookup_new = fl.build_arena_lookup(arena_with_new, self.config)
        rec_new, mtype_new = fl.match_model_to_arena(
            {"aa_slug": "muse-wonder-full", "name": "Muse Wonder Full (Max)", "base_name": "Muse Wonder Full", "effort_tier": "Max", "creator": "Meta"},
            lookup_new,
            self.config,
            allow_series_fallback=True,
        )
        self.assertIsNotNone(rec_new)
        self.assertEqual(rec_new["model_name"], "Muse Wonder Full (Max)")
        self.assertEqual(mtype_new, "exact")

    def test_slug_quant_and_org_prefix_matching_and_uniqueness(self) -> None:
        arena_records = [
            {"model_name": "Gemini 3.1 Flash-Lite Preview", "base_name": "Gemini 3.1 Flash-Lite Preview", "effort_tier": None, "score": 1433.12, "rank": 118, "organization": "google", "license": "Proprietary"},
            {"model_name": "NVIDIA-Nemotron-3-Ultra-550B-A55B (NVFP4)", "base_name": "NVIDIA-Nemotron-3-Ultra-550B-A55B (NVFP4)", "effort_tier": None, "score": 1426.82, "rank": 124, "organization": "nvidia", "license": "NVIDIA Open Model"},
        ]
        lookup = fl.build_arena_lookup(arena_records, self.config)

        # Slug match: Gemini 3.1 Flash-Lite (slug has -preview) -> Gemini 3.1 Flash-Lite Preview
        rec_g, mtype_g = fl.match_model_to_arena(
            {"aa_slug": "gemini-3-1-flash-lite-preview", "name": "Gemini 3.1 Flash-Lite", "base_name": "Gemini 3.1 Flash-Lite", "effort_tier": None, "creator": "Google"},
            lookup,
            self.config,
            allow_series_fallback=False,
        )
        self.assertIsNotNone(rec_g)
        self.assertEqual(rec_g["model_name"], "Gemini 3.1 Flash-Lite Preview")
        self.assertEqual(mtype_g, "normalized_exact")

        # Quantization tag + creator prefix auto-match without explicit_map
        rec_n, mtype_n = fl.match_model_to_arena(
            {"aa_slug": "nvidia-nemotron-3-ultra-550b-a55b", "name": "Nemotron 3 Ultra 550B A55B (Reasoning)", "base_name": "Nemotron 3 Ultra 550B A55B", "effort_tier": "Reasoning", "creator": "NVIDIA"},
            lookup,
            self.config,
            allow_series_fallback=True,
        )
        self.assertIsNotNone(rec_n)
        self.assertEqual(rec_n["model_name"], "NVIDIA-Nemotron-3-Ultra-550B-A55B (NVFP4)")
        self.assertEqual(mtype_n, "series_tier_fallback")

        # 1-to-1 Arena uniqueness guard: exact match wins over series_tier_fallback
        m_exact = {"name": "Model A", "aa": {"intelligence_index": 50.0}, "arena": {"model_name": "Shared Arena", "match_type": "exact"}}
        m_fb = {"name": "Model B", "aa": {"intelligence_index": 60.0}, "arena": {"model_name": "Shared Arena", "match_type": "series_tier_fallback"}}
        fl.enforce_unique_arena_matches([m_fb, m_exact])
        self.assertIsNotNone(m_exact["arena"])
        self.assertIsNone(m_fb["arena"])

    def test_cohort_divergent_timezone_new_and_fallback_license_refresh(self) -> None:
        models = self._make_mock_aa_models(12)
        # Model 0: raw Arena rank #25 (raw gap = 1 - 25 = -24 >= 10),
        # but cohort Arena rank #2 (cohort gap = 1 - 2 = -1 < 10) -> NOT divergent
        for i, m in enumerate(models):
            m["creator_color"] = "black" if i == 0 else "#123456"
            m["release_date"] = "2026-12-07" if i == 0 else "2026-10-01"
            m["arena"] = {
                "model_name": f"TestModel {i + 1} (High)",
                "effort_tier": "High",
                "score": 1500.0 - i if i > 0 else 1499.5,
                "rank": 25 + i,
                "organization": "openai",
                "license": "Proprietary",
                "match_type": "exact",
            }
        # Make last model genuinely divergent in cohort (AA #12 vs Arena #1 -> cohort gap = +11)
        models[11]["arena"]["score"] = 1600.0
        models[11]["arena"]["rank"] = 1

        out = fl.compute_tags_ranks_and_scores(models, self.config, date(2026, 12, 6))
        self.assertEqual(out[0]["creator_color"], "#000000")
        self.assertTrue(out[0]["tags"]["is_new"])  # UTC+8 launch day (today + 1)
        self.assertFalse(out[0]["tags"]["is_divergent"])  # raw gap -24, cohort gap -1
        self.assertTrue(out[11]["tags"]["is_divergent"])  # cohort gap +11 >= 10

        # When AA fails and Arena refreshes with MIT license, fresh license overrides old fallback tag
        restored = fl.restore_raw_flags_from_old(out[0])
        restored["arena"]["license"] = "MIT"
        recomputed = fl.compute_tags_ranks_and_scores([restored], self.config, date(2026, 12, 6))
        self.assertTrue(recomputed[0]["tags"]["is_open_weights"])

    def test_arena_fail_fallback_blocks_low_tier_stealing_high_tier_arena(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "leaderboard.json"
            base_models = self._make_mock_aa_models(12)
            base_models[0]["id"] = "kimi-k3-max"
            base_models[0]["aa_id"] = "uuid-kimi-max"
            base_models[0]["aa_slug"] = "kimi-k3-max"
            base_models[0]["name"] = "Kimi K3 (Max)"
            base_models[0]["raw_name"] = "Kimi K3 (Max)"
            base_models[0]["base_name"] = "Kimi K3"
            base_models[0]["effort_tier"] = "Max"
            base_models[0]["creator"] = "Kimi"

            arena_recs = self._make_mock_arena_records(12)
            arena_recs[0]["model_name"] = "Kimi K3 (Max)"
            arena_recs[0]["base_name"] = "Kimi K3"
            arena_recs[0]["effort_tier"] = "Max"
            arena_recs[0]["organization"] = "moonshot"

            # Initial run succeeds with Kimi K3 (Max) matched
            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(base_models, "2026-12-05", {"_raw_total_count": 12, "_scored_raw_count": 12})),
                mock.patch.object(fl, "fetch_arena_models", return_value=(arena_recs, "2026-12-05", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)

            # Next run: Arena fails, AA now has Kimi K3 (Low) instead of Max -> must NOT inherit Max's Arena score
            aa_next = self._make_mock_aa_models(12)
            aa_next[0]["id"] = "kimi-k3-low"
            aa_next[0]["aa_id"] = "uuid-kimi-low"
            aa_next[0]["aa_slug"] = "kimi-k3-low"
            aa_next[0]["name"] = "Kimi K3 (Low)"
            aa_next[0]["raw_name"] = "Kimi K3 (Low)"
            aa_next[0]["base_name"] = "Kimi K3"
            aa_next[0]["effort_tier"] = "Low"
            aa_next[0]["creator"] = "Kimi"

            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(aa_next, "2026-12-06", {"_raw_total_count": 12, "_scored_raw_count": 12})),
                mock.patch.object(fl, "fetch_arena_models", side_effect=RuntimeError("HF down")),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)

            d_after = json.loads(out_path.read_text(encoding="utf-8"))
            kimi_low = next(m for m in d_after["models"] if m["aa_slug"] == "kimi-k3-low")
            self.assertIsNone(kimi_low["arena"])

    def _make_mock_aa_models(self, count: int = 12, score_offset: float = 0.0) -> list[dict]:
        models = []
        for i in range(1, count + 1):
            models.append(
                {
                    "id": f"model-{i}",
                    "aa_id": f"uuid-{i}",
                    "aa_slug": f"model-{i}",
                    "name": f"TestModel {i} (High)",
                    "raw_name": f"TestModel {i} (High)",
                    "base_name": f"TestModel {i}",
                    "effort_tier": "High",
                    "creator": "OpenAI" if i % 2 else "DeepSeek",
                    "creator_id": f"c-{i % 2}",
                    "creator_color": "#000000",
                    "release_date": "2026-12-01",
                    "aa": {"intelligence_index": 70.0 - i + score_offset, "index_total_cost_usd": 100.0, "rank": None},
                    "pricing": {"input_per_1m": 1.0, "output_per_1m": 5.0, "blended_3to1_per_1m": 2.0, "cache_hit_per_1m": None, "cache_write_per_1m": None},
                    "performance": {"output_tokens_per_second": 100.0 + i, "time_to_first_token_seconds": 1.0, "time_to_first_answer_token_seconds": 1.5},
                    "raw_flags": {"is_open_weights": None, "is_reasoning": None},
                }
            )
        return models

    def _make_mock_arena_records(self, count: int = 12, score_offset: float = 0.0) -> list[dict]:
        return [
            {
                "model_name": f"TestModel {i} (High)",
                "base_name": f"TestModel {i}",
                "effort_tier": "High",
                "score": 1500.0 - i + score_offset,
                "rank": i,
                "rating_lower": 1490.0 - i,
                "rating_upper": 1510.0 - i,
                "vote_count": 5000,
                "organization": "openai" if i % 2 else "deepseek",
                "license": "Proprietary" if i % 2 else "MIT",
                "publish_date": "2026-12-01",
            }
            for i in range(1, count + 1)
        ]

    def test_dual_track_fault_tolerance_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "leaderboard.json"

            # 1. Initial successful run (both sources ok)
            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(self._make_mock_aa_models(12), "2026-12-04", {"_raw_total_count": 12, "_scored_raw_count": 12, "intelligence_index_version": 5})),
                mock.patch.object(fl, "fetch_arena_models", return_value=(self._make_mock_arena_records(12), "2026-12-01", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)

            d0 = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(set(d0.keys()), {"meta", "models"})
            self.assertEqual(len(d0["models"]), 12)
            self.assertEqual(d0["meta"]["sources"]["aa"]["status"], "ok")
            self.assertEqual(d0["meta"]["sources"]["arena"]["status"], "ok")

            # 2. AA fails, Arena updates (+10 score) -> old AA preserved, Arena refreshed
            with (
                mock.patch.object(fl, "fetch_aa_models", side_effect=RuntimeError("AA 503")),
                mock.patch.object(fl, "fetch_arena_models", return_value=(self._make_mock_arena_records(12, score_offset=10.0), "2026-12-03", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)

            d1 = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(d1["meta"]["sources"]["aa"]["status"], "failed")
            self.assertEqual(d1["meta"]["sources"]["aa"]["snapshot_date"], "2026-12-04")
            self.assertEqual(d1["meta"]["sources"]["arena"]["status"], "ok")
            self.assertEqual(d1["meta"]["sources"]["arena"]["publish_date"], "2026-12-03")
            self.assertEqual(d1["models"][0]["aa"]["intelligence_index"], 69.0)
            self.assertEqual(d1["models"][0]["arena"]["score"], 1509.0)

            # 3. Arena fails, AA updates (+5 score) -> AA refreshed, old Arena preserved
            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(self._make_mock_aa_models(12, score_offset=5.0), "2026-12-05", {"_raw_total_count": 12, "_scored_raw_count": 12, "intelligence_index_version": 5})),
                mock.patch.object(fl, "fetch_arena_models", side_effect=RuntimeError("HF timeout")),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)

            d2 = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(d2["meta"]["sources"]["aa"]["status"], "ok")
            self.assertEqual(d2["meta"]["sources"]["arena"]["status"], "failed")
            self.assertEqual(d2["meta"]["sources"]["arena"]["publish_date"], "2026-12-03")
            self.assertEqual(d2["models"][0]["aa"]["intelligence_index"], 74.0)
            self.assertEqual(d2["models"][0]["arena"]["score"], 1509.0)

            # 4. Both fail -> must exit non-zero and preserve file untouched
            bytes_before = out_path.read_bytes()
            with (
                mock.patch.object(fl, "fetch_aa_models", side_effect=RuntimeError("AA down")),
                mock.patch.object(fl, "fetch_arena_models", side_effect=RuntimeError("Arena down")),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 1)
            self.assertEqual(out_path.read_bytes(), bytes_before)

            # 5. Less than 10 valid models -> must abort and preserve file untouched
            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(self._make_mock_aa_models(5), "2026-12-06", {"_raw_total_count": 5, "_scored_raw_count": 5})),
                mock.patch.object(fl, "fetch_arena_models", return_value=(self._make_mock_arena_records(5), "2026-12-06", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 1)
            self.assertEqual(out_path.read_bytes(), bytes_before)

    def test_relative_retention_drop_guard_and_staleness_alert(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "leaderboard.json"
            gh_out = Path(tmpdir) / "gh_out.txt"

            # Seed with 40 valid models
            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(self._make_mock_aa_models(40), "2026-12-05", {"_raw_total_count": 40, "_scored_raw_count": 40})),
                mock.patch.object(fl, "fetch_arena_models", return_value=(self._make_mock_arena_records(40), "2026-12-01", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)
            bytes_40 = out_path.read_bytes()

            # Sudden partial pagination truncation (40 -> 15 models, >= 10 but < 50% retention) must abort!
            with (
                mock.patch.object(fl, "fetch_aa_models", return_value=(self._make_mock_aa_models(15), "2026-12-06", {"_raw_total_count": 15, "_scored_raw_count": 15})),
                mock.patch.object(fl, "fetch_arena_models", return_value=(self._make_mock_arena_records(40), "2026-12-01", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 1)
            self.assertEqual(out_path.read_bytes(), bytes_40)

            # Stale Arena dataset (>45 days old) should succeed in updating AA while flagging degraded=true
            with (
                mock.patch.dict("os.environ", {"GITHUB_OUTPUT": str(gh_out)}),
                mock.patch.object(fl, "utc_today", return_value=date(2026, 12, 6)),
                mock.patch.object(fl, "fetch_aa_models", return_value=(self._make_mock_aa_models(40, score_offset=1.0), "2026-12-06", {"_raw_total_count": 40, "_scored_raw_count": 40})),
                mock.patch.object(fl, "fetch_arena_models", return_value=(self._make_mock_arena_records(40), "2026-09-01", {"variant": "text_style_control", "category": "overall"})),
                mock.patch.object(sys, "argv", ["fetch_leaderboard.py", "--output", str(out_path)]),
            ):
                self.assertEqual(fl.main(), 0)
            gh_text = gh_out.read_text(encoding="utf-8")
            self.assertIn("degraded=true", gh_text)
            self.assertIn("Arena dataset stale", gh_text)


class CommittedDatasetInvariantTests(unittest.TestCase):
    def test_committed_leaderboard_json_invariants(self) -> None:
        data_path = ROOT_DIR / "data" / "leaderboard.json"
        self.assertTrue(data_path.exists(), "data/leaderboard.json must exist")
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        self.assertEqual(set(payload.keys()), {"meta", "models"})
        models = payload["models"]
        self.assertGreaterEqual(len(models), 10)
        ids = [m["id"] for m in models]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate model ids in data/leaderboard.json")
        arena_names = [m["arena"]["model_name"] for m in models if isinstance(m.get("arena"), dict)]
        self.assertEqual(len(arena_names), len(set(arena_names)), "Duplicate Arena bindings in data/leaderboard.json")


if __name__ == "__main__":
    unittest.main()
