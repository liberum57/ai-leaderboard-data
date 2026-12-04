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

        # Explicitly blocked models MUST return None
        for blocked in (
            {"aa_slug": "muse-wonder-full", "name": "Muse Wonder Full (Max)", "base_name": "Muse Wonder Full", "effort_tier": "Max", "creator": "Meta"},
            {"aa_slug": "kimi-k3-low", "name": "Kimi K3 (Low)", "base_name": "Kimi K3", "effort_tier": "Low", "creator": "Kimi"},
            {"aa_slug": "deepseek-v4-1-flash-1017", "name": "DeepSeek V4.1 Flash 1017 (Max)", "base_name": "DeepSeek V4.1 Flash 1017", "effort_tier": "Max", "creator": "DeepSeek"},
        ):
            rec_b, mtype_b = fl.match_model_to_arena(blocked, lookup, self.config, allow_series_fallback=True)
            self.assertIsNone(rec_b, f"Should NOT match {blocked['aa_slug']}")
            self.assertIsNone(mtype_b)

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


if __name__ == "__main__":
    unittest.main()
