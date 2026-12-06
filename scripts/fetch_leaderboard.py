#!/usr/bin/env python3
"""
Fetch, clean, align, and merge official Artificial Analysis and Arena leaderboard data
into a static frontend-ready JSON file (`data/leaderboard.json`).

Official sources only (zero web scraping):
1. Artificial Analysis Free API v2:
   GET https://artificialanalysis.ai/api/v2/language/models/free (header: x-api-key)
   - Reads output speed strictly from `performance_v3` (never deprecated `performance`).
   - Computes 3:1 blended price from input & output pricing: (3 * in + 1 * out) / 4.
2. Arena Official Hugging Face Dataset (`lmarena-ai/leaderboard-dataset`):
   - Direct Parquet download via pure `pyarrow` (zero pandas dependency, avoids `datasets-server` 429).
   - Automatic HF Tree API fallback if Parquet shard count or filename prefix ever changes.
   - Defaults to `text_style_control` (matching Arena's official default text view).

Maintenance Map (where to look if upstream ever changes years from now):
  - AA API endpoint / field changes   -> `AA_FREE_ENDPOINT`, `parse_aa_item()`, `extract_aa_*()`
  - Arena Parquet URL / column rename -> `config/model_map.json` (`arena`), `ARENA_*_CANDIDATE_COLS`, `fetch_arena_models()`
  - Model matching / tag rules        -> `config/model_map.json` (`matching`, `tags`), `match_model_to_arena()`
  - Dual-track fallback & alerting    -> `main()`, `.github/workflows/update-leaderboard.yml`
  - Offline verification              -> `python -m unittest discover -s tests -v`
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "model_map.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "data" / "leaderboard.json"

AA_FREE_ENDPOINT = "https://artificialanalysis.ai/api/v2/language/models/free"
MAX_AA_PAGES = 200
SCHEMA_VERSION = "2.0.0"

ARENA_SCORE_CANDIDATE_COLS = ("rating", "score", "index_score")
ARENA_NAME_CANDIDATE_COLS = ("model_name", "model", "name")

CSS_NAMED_COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "orange": "#ffa500",
    "purple": "#800080",
    "gray": "#808080",
    "grey": "#808080",
    "silver": "#c0c0c0",
    "navy": "#000080",
    "teal": "#008080",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
}

QUANT_TAG_RE = re.compile(
    r"\(\s*(?:nvfp4|fp8|fp16|bf16|int4|int8|awq|gptq|gguf)\s*\)",
    flags=re.IGNORECASE,
)

MATCH_TYPE_PRIORITY: dict[str, int] = {
    "explicit": 4,
    "exact": 3,
    "normalized_exact": 2,
    "series_tier_fallback": 1,
}


# ---------------------------------------------------------------------------
# HTTP & Generic Helpers
# ---------------------------------------------------------------------------


def build_http_session() -> requests.Session:
    try:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
    except ImportError as exc:
        raise RuntimeError(
            "requests is required for network fetches (`pip install -r requirements.txt`)."
        ) from exc

    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "ai-leaderboard-data/1.0 (+https://github.com/liberum57/ai-leaderboard-data)",
        }
    )
    return session


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


def to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def to_int(value: Any) -> int | None:
    num = to_float(value)
    if num is None:
        return None
    return int(round(num))


def to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1", "open", "open_weights", "open-weights"):
            return True
        if v in ("false", "no", "0", "proprietary", "closed"):
            return False
    return None


def normalize_date_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "null", "nat"):
        return None
    m = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    m_ym = re.match(r"^(\d{4}-\d{2})$", s)
    if m_ym:
        return f"{m_ym.group(1)}-01"
    return None


def parse_date_safe(date_str: str | None) -> date | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def load_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else None
    except Exception as exc:
        print(f"[WARN] Failed to read existing JSON at {path}: {exc}", file=sys.stderr)
        return None


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp_path, path)


def payload_semantic_signature(payload: dict[str, Any] | None) -> str | None:
    """Serialize payload ignoring only volatile `updated_at_utc` for no-op diff detection."""
    if not isinstance(payload, dict):
        return None
    cloned = copy.deepcopy(payload)
    meta = cloned.get("meta")
    if isinstance(meta, dict):
        meta.pop("updated_at_utc", None)
    return json.dumps(cloned, ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# Normalization & Reasoning Effort Tier Extraction
# ---------------------------------------------------------------------------


def normalize_hex_color(value: Any) -> str | None:
    if not value:
        return None
    s = str(value).strip()
    if not s:
        return None
    low = s.lower()
    if low in CSS_NAMED_COLORS:
        return CSS_NAMED_COLORS[low]
    if re.fullmatch(r"#[0-9a-f]{6}", low):
        return s
    if re.fullmatch(r"#[0-9a-f]{3}", low):
        return f"#{low[1]*2}{low[2]*2}{low[3]*2}"
    return s


def normalize_text(text: str) -> str:
    """Conservative normalization preserving digits, decimals, and word boundaries."""
    s = text.strip().lower()
    s = re.sub(r"[()\[\]{},:/_\\|]+", " ", s)
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)
    s = re.sub(r"-+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def to_slug_key(text: str) -> str:
    """Canonical lowercase alphanumeric-hyphen slug key for unambiguous slug-to-name matching."""
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


def strip_quant_tags(text: str) -> str:
    """Strip standalone quantization/precision parenthetical notes like (NVFP4), (BF16) for matching."""
    return re.sub(r"\s+", " ", QUANT_TAG_RE.sub(" ", text)).strip()


def strip_creator_prefix(norm_text: str, creator_norm: str) -> str | None:
    """If norm_text starts with '<creator_norm> ', return the remainder."""
    if creator_norm and norm_text.startswith(creator_norm + " "):
        rem = norm_text[len(creator_norm) + 1 :].strip()
        if rem:
            return rem
    return None


def canonical_creator(creator: str | None, config: dict[str, Any]) -> str:
    if not creator:
        return ""
    c = creator.strip().lower()
    aliases = {
        k.lower(): v.lower()
        for k, v in config.get("matching", {}).get("creator_aliases", {}).items()
    }
    return aliases.get(c, c)


def extract_effort_tier(
    name: str,
    slug: str | None,
    raw_reasoning_hint: Any,
    tier_config: dict[str, Any],
) -> tuple[str, str, str | None]:
    """
    Parse model name to extract:
      - clean_name: display name with AA-specific evaluation notes (e.g. "Default Fallback") removed
      - base_name: model series name with effort tier removed
      - effort_tier: canonical tier label (Max, xHigh, High, Medium, Low, Minimal, Adaptive,
                     Thinking, Reasoning, Non-reasoning, or None)
    """
    aliases: dict[str, str] = {
        k.lower(): v for k, v in tier_config.get("tier_aliases", {}).items()
    }
    strip_notes: set[str] = {
        n.strip().lower() for n in tier_config.get("strip_parenthetical_notes", [])
    }

    # Normalize whitespace BEFORE computing parenthetical spans so slicing indices never shift
    normalized_input = re.sub(r"\s+", " ", name).strip()
    clean_name = normalized_input
    base_name = normalized_input
    detected_tier: str | None = None

    # 1. Process parenthesized qualifiers from right to left (indices on the left stay invariant)
    paren_matches = list(re.finditer(r"\(([^()]+)\)", normalized_input))
    for match in reversed(paren_matches):
        inner = match.group(1).strip()
        parts = [p.strip() for p in re.split(r"[,;/]", inner) if p.strip()]
        remaining_for_base: list[str] = []
        remaining_for_clean: list[str] = []
        changed_base = False
        changed_clean = False

        for part in parts:
            key = re.sub(r"\s+", " ", part.lower()).strip()
            key_no_effort = re.sub(r"\s+(effort|reasoning)$", "", key).strip()

            if key in strip_notes:
                changed_base = True
                changed_clean = True
                continue

            if key in aliases:
                if detected_tier is None:
                    detected_tier = aliases[key]
                remaining_for_clean.append(aliases[key])
                changed_base = True
                changed_clean = True
            elif key_no_effort in aliases and (
                key.endswith(" effort") or key.endswith(" reasoning")
            ):
                if detected_tier is None:
                    detected_tier = aliases[key_no_effort]
                remaining_for_clean.append(aliases[key_no_effort])
                changed_base = True
                changed_clean = True
            else:
                remaining_for_base.append(part)
                remaining_for_clean.append(part)

        if changed_base:
            rep_base = f"({', '.join(remaining_for_base)})" if remaining_for_base else ""
            base_name = base_name[: match.start()] + rep_base + base_name[match.end() :]
        if changed_clean:
            rep_clean = f"({', '.join(remaining_for_clean)})" if remaining_for_clean else ""
            clean_name = clean_name[: match.start()] + rep_clean + clean_name[match.end() :]

    base_name = re.sub(r"\s+", " ", base_name).strip()
    clean_name = re.sub(r"\s+", " ", clean_name).strip()

    # 2. Trailing explicit effort token outside parens (never strip product line "Max" like "Qwen4 Max")
    if detected_tier is None:
        for alias_key in sorted(aliases.keys(), key=len, reverse=True):
            if alias_key in ("max", "thinking", "reasoning"):
                continue
            pattern = rf"(?:[\s\-_]+){re.escape(alias_key)}$"
            if re.search(pattern, base_name, flags=re.IGNORECASE):
                detected_tier = aliases[alias_key]
                base_name = re.sub(pattern, "", base_name, flags=re.IGNORECASE).strip()
                break

    # 3. Fallback to explicit API reasoning effort hint
    if detected_tier is None and isinstance(raw_reasoning_hint, str):
        hint_key = raw_reasoning_hint.strip().lower()
        if hint_key in aliases:
            detected_tier = aliases[hint_key]

    # 4. Fallback to slug suffix
    if detected_tier is None and slug:
        slug_lower = slug.lower()
        for suffix, canonical in (
            ("-xhigh", "xHigh"),
            ("-extra-high", "xHigh"),
            ("-high-reasoning", "High"),
            ("-medium-reasoning", "Medium"),
            ("-low-reasoning", "Low"),
            ("-minimal-reasoning", "Minimal"),
            ("-adaptive-reasoning", "Adaptive"),
            ("-non-reasoning", "Non-reasoning"),
        ):
            if slug_lower.endswith(suffix):
                detected_tier = canonical
                break

    return clean_name or name.strip(), base_name or name.strip(), detected_tier


# ---------------------------------------------------------------------------
# Artificial Analysis Fetcher & Parser (Official Free API v2)
# ---------------------------------------------------------------------------


def fetch_aa_raw_pages(
    session: requests.Session | None,
    api_key: str,
    max_pages: int = MAX_AA_PAGES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if session is None:
        session = build_http_session()
    headers = {
        "x-api-key": api_key,
        "Accept": "application/json",
    }
    all_items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    first_meta: dict[str, Any] = {}
    pages_fetched = 0

    for page in range(1, max_pages + 1):
        resp = session.get(
            AA_FREE_ENDPOINT,
            headers=headers,
            params={"page": page},
            timeout=30,
        )
        if resp.status_code == 401:
            raise RuntimeError("AA API returned HTTP 401 Unauthorized (check AA_API_KEY).")
        if resp.status_code == 403:
            raise RuntimeError("AA API returned HTTP 403 Forbidden (check API key tier/permissions).")
        resp.raise_for_status()

        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected AA API response type on page {page}: {type(payload).__name__}")

        if page == 1:
            first_meta = {k: v for k, v in payload.items() if k != "data"}

        items = payload.get("data")
        if items is None and isinstance(payload.get("models"), list):
            items = payload["models"]
        if not isinstance(items, list):
            raise RuntimeError(f"AA API response missing list 'data' on page {page}.")

        pages_fetched += 1
        if not items:
            break

        new_count = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            dedup_key = str(item.get("id") or item.get("slug") or item.get("name") or len(all_items))
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                all_items.append(item)
                new_count += 1

        pagination = payload.get("pagination") if isinstance(payload.get("pagination"), dict) else {}
        has_more = pagination.get("has_more")
        total_pages = to_int(pagination.get("total_pages"))
        page_size = to_int(pagination.get("page_size") or pagination.get("per_page") or pagination.get("limit"))
        next_hint = pagination.get("next_page") or pagination.get("next")

        if has_more is False:
            break
        if total_pages is not None and page >= total_pages:
            break
        if new_count == 0:
            break
        if has_more is None and total_pages is None and not next_hint:
            if page_size is not None and len(items) < page_size:
                break
            if page_size is None:
                break
        if page == max_pages:
            print(
                f"[WARN] AA API pagination hit safety cap max_pages={max_pages}; "
                "results may be truncated.",
                file=sys.stderr,
            )

        time.sleep(0.15)

    first_meta["_pages_fetched"] = pages_fetched
    return all_items, first_meta


def extract_aa_performance_v3(item: dict[str, Any]) -> dict[str, float | None]:
    """
    Strictly read output speed & latency from `performance_v3` ONLY.
    Never reads deprecated legacy `performance`.
    """
    perf_v3 = item.get("performance_v3")
    if not isinstance(perf_v3, dict):
        return {
            "output_tokens_per_second": None,
            "time_to_first_token_seconds": None,
            "time_to_first_answer_token_seconds": None,
        }

    def pick_first(keys: tuple[str, ...]) -> float | None:
        for k in keys:
            val = to_float(perf_v3.get(k))
            if val is not None:
                return round(val, 2)
        return None

    return {
        "output_tokens_per_second": pick_first(
            (
                "mean_output_tokens_per_second",
                "median_output_tokens_per_second",
                "output_tokens_per_second",
            )
        ),
        "time_to_first_token_seconds": pick_first(
            (
                "mean_time_to_first_token_seconds",
                "median_time_to_first_token_seconds",
                "time_to_first_token_seconds",
            )
        ),
        "time_to_first_answer_token_seconds": pick_first(
            (
                "mean_time_to_first_answer_token_seconds",
                "median_time_to_first_answer_token_seconds",
                "time_to_first_answer_token_seconds",
            )
        ),
    }


def extract_aa_pricing(item: dict[str, Any]) -> dict[str, float | None]:
    """
    Extract input/output per-1M-token prices and compute 3:1 blended price:
    (3 * input_price + 1 * output_price) / 4
    """
    pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}

    input_price = to_float(pricing.get("price_1m_input_tokens"))
    output_price = to_float(pricing.get("price_1m_output_tokens"))
    cache_hit_price = to_float(pricing.get("price_1m_cache_hit_tokens"))
    cache_write_price = to_float(pricing.get("price_1m_cache_write_tokens"))

    blended_price: float | None = None
    if input_price is not None and output_price is not None:
        blended_price = round((3.0 * input_price + 1.0 * output_price) / 4.0, 4)

    return {
        "input_per_1m": round(input_price, 4) if input_price is not None else None,
        "output_per_1m": round(output_price, 4) if output_price is not None else None,
        "blended_3to1_per_1m": blended_price,
        "cache_hit_per_1m": round(cache_hit_price, 4) if cache_hit_price is not None else None,
        "cache_write_per_1m": round(cache_write_price, 4) if cache_write_price is not None else None,
    }


def parse_aa_item(item: dict[str, Any], config: dict[str, Any]) -> dict[str, Any] | None:
    raw_name = str(item.get("name") or "").strip()
    slug = str(item.get("slug") or "").strip() or None
    model_id = str(item.get("id") or slug or raw_name).strip()
    if not raw_name:
        return None

    creator_obj = item.get("model_creator") or {}
    if isinstance(creator_obj, dict):
        creator_name = str(creator_obj.get("name") or "Unknown").strip()
        creator_id = str(creator_obj.get("id") or "").strip() or None
        creator_color = normalize_hex_color(creator_obj.get("color"))
    else:
        creator_name = str(creator_obj or "Unknown").strip()
        creator_id = None
        creator_color = None

    evaluations = item.get("evaluations") if isinstance(item.get("evaluations"), dict) else {}
    intelligence_index = to_float(evaluations.get("artificial_analysis_intelligence_index"))

    index_cost_obj = (
        item.get("artificial_analysis_intelligence_index_cost")
        if isinstance(item.get("artificial_analysis_intelligence_index_cost"), dict)
        else {}
    )
    index_total_cost = to_float(index_cost_obj.get("total_cost"))

    pricing = extract_aa_pricing(item)
    performance = extract_aa_performance_v3(item)
    release_date = normalize_date_str(item.get("release_date"))

    raw_open = to_bool(item.get("is_open_weights") if "is_open_weights" in item else item.get("open_weights"))
    raw_reasoning = to_bool(item.get("is_reasoning") if "is_reasoning" in item else item.get("reasoning"))

    clean_name, base_name, effort_tier = extract_effort_tier(
        name=raw_name,
        slug=slug,
        raw_reasoning_hint=item.get("reasoning_effort"),
        tier_config=config.get("reasoning_tiers", {}),
    )

    return {
        "id": slug or model_id,
        "aa_id": model_id,
        "aa_slug": slug,
        "name": clean_name,
        "raw_name": raw_name,
        "base_name": base_name,
        "effort_tier": effort_tier,
        "creator": creator_name,
        "creator_id": creator_id,
        "creator_color": creator_color,
        "release_date": release_date,
        "aa": {
            "intelligence_index": round(intelligence_index, 2) if intelligence_index is not None else None,
            "index_total_cost_usd": round(index_total_cost, 2) if index_total_cost is not None else None,
            "rank": None,
        },
        "pricing": pricing,
        "performance": performance,
        "raw_flags": {
            "is_open_weights": raw_open,
            "is_reasoning": raw_reasoning,
        },
    }


def fetch_aa_models(
    session: requests.Session,
    config: dict[str, Any],
    simulate_fail: bool = False,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    if simulate_fail:
        raise RuntimeError("Simulated AA failure (--simulate-aa-fail).")

    api_key = os.environ.get("AA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("AA_API_KEY environment variable is missing or empty.")

    raw_items, raw_meta = fetch_aa_raw_pages(session, api_key)
    if not raw_items:
        raise RuntimeError("AA API returned 0 models.")

    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        rec = parse_aa_item(item, config)
        if rec is not None:
            parsed.append(rec)

    if not parsed:
        raise RuntimeError("AA API returned items, but 0 valid models could be parsed.")

    raw_total = len(parsed)
    require_idx = bool(config.get("selection", {}).get("require_intelligence_index", True))
    if require_idx:
        scored = [m for m in parsed if m["aa"]["intelligence_index"] is not None]
        if not scored:
            raise RuntimeError(
                f"AA API returned {raw_total} models, but 0 have an intelligence_index "
                "(upstream API schema may have changed)."
            )
        parsed = scored

    raw_meta["_raw_total_count"] = raw_total
    raw_meta["_scored_raw_count"] = len(parsed)

    snapshot_date = (
        normalize_date_str(
            raw_meta.get("snapshot_date")
            or raw_meta.get("updated_at")
            or raw_meta.get("generated_at")
        )
        or utc_today().isoformat()
    )
    return parsed, snapshot_date, raw_meta


# ---------------------------------------------------------------------------
# Arena Official Hugging Face Parquet Fetcher (with Multi-Shard Fallback)
# ---------------------------------------------------------------------------


def detect_column(columns: list[str], candidates: tuple[str, ...], label: str) -> str:
    col_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    raise RuntimeError(
        f"Arena Parquet missing expected {label} column (checked {candidates}, found {columns})."
    )


def select_arena_parquet_shards(all_parquets: list[str]) -> list[str]:
    """
    Pick Arena Parquet shard paths safely:
      1. Prefer `latest-*.parquet` (single or multi-shard current snapshot).
      2. Otherwise prefer non-`full-*.parquet` shards to avoid downloading ~60MB historical archives.
      3. Only fall back to `full-*.parquet` as a last resort (caller filters to max publish_date).
    """
    latest_shards = [p for p in all_parquets if Path(p).name.startswith("latest-")]
    if latest_shards:
        return latest_shards
    non_full_shards = [p for p in all_parquets if not Path(p).name.startswith("full-")]
    if non_full_shards:
        return non_full_shards
    return list(all_parquets)


def download_arena_parquet_rows(
    session: requests.Session | None,
    primary_url: str,
    hf_repo_id: str,
    variant: str,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """
    Download Arena Parquet directly with pyarrow (lazy-imported so offline tests run with stdlib only).
    If the single-shard path ever returns 404 (e.g., future multi-shard split or filename change),
    automatically discover `latest-*.parquet` via HF Tree API while avoiding accidental 60MB `full-*` downloads.
    """
    if session is None:
        session = build_http_session()
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to parse Arena Parquet files (`pip install -r requirements.txt`).") from exc

    resp = session.get(primary_url, timeout=60)
    if resp.status_code == 200 and resp.content:
        table = pq.read_table(io.BytesIO(resp.content))
        return table.to_pylist(), list(table.column_names), [primary_url]

    if resp.status_code != 404:
        resp.raise_for_status()

    # Fallback: discover Parquet shards from Hugging Face official tree API
    tree_url = f"https://huggingface.co/api/datasets/{hf_repo_id}/tree/main/{variant}"
    tree_resp = session.get(tree_url, timeout=30)
    tree_resp.raise_for_status()
    entries = tree_resp.json()
    all_parquets = sorted(
        e["path"]
        for e in entries
        if isinstance(e, dict)
        and isinstance(e.get("path"), str)
        and e["path"].endswith(".parquet")
    )
    shard_paths = select_arena_parquet_shards(all_parquets)
    if not shard_paths:
        raise RuntimeError(f"No .parquet files found at {tree_url}")
    if all(Path(p).name.startswith("full-") for p in shard_paths):
        print(
            f"[WARN] Arena Tree API fallback found only full historical archive shards ({shard_paths}); "
            "filtering strictly to latest leaderboard_publish_date.",
            file=sys.stderr,
        )

    rows: list[dict[str, Any]] = []
    columns: list[str] = []
    loaded_urls: list[str] = []
    for sp in shard_paths:
        shard_url = f"https://huggingface.co/datasets/{hf_repo_id}/resolve/main/{sp}"
        s_resp = session.get(shard_url, timeout=60)
        s_resp.raise_for_status()
        tbl = pq.read_table(io.BytesIO(s_resp.content))
        for col in tbl.column_names:
            if col not in columns:
                columns.append(col)
        rows.extend(tbl.to_pylist())
        loaded_urls.append(shard_url)

    return rows, columns, loaded_urls


def fetch_arena_models(
    session: requests.Session,
    config: dict[str, Any],
    variant_override: str | None = None,
    simulate_fail: bool = False,
) -> tuple[list[dict[str, Any]], str | None, dict[str, Any]]:
    if simulate_fail:
        raise RuntimeError("Simulated Arena failure (--simulate-arena-fail).")

    arena_cfg = config.get("arena", {})
    variant = variant_override or arena_cfg.get("variant", "text_style_control")
    category = arena_cfg.get("category", "overall")
    hf_repo_id = arena_cfg.get("hf_repo_id", "lmarena-ai/leaderboard-dataset")
    urls = arena_cfg.get("parquet_urls", {})
    url = urls.get(variant) or (
        f"https://huggingface.co/datasets/{hf_repo_id}/resolve/main/{variant}/latest-00000-of-00001.parquet"
    )

    rows, columns, loaded_urls = download_arena_parquet_rows(session, url, hf_repo_id, variant)
    if not rows:
        raise RuntimeError("Arena Parquet dataset is empty.")

    name_col = detect_column(columns, ARENA_NAME_CANDIDATE_COLS, "model name")
    score_col = detect_column(columns, ARENA_SCORE_CANDIDATE_COLS, "score")

    if "category" in columns:
        rows = [r for r in rows if r.get("category") == category]
    if not rows:
        raise RuntimeError(f"Arena Parquet contains 0 rows for category == '{category}'.")

    publish_date: str | None = None
    if "leaderboard_publish_date" in columns:
        dates = [
            d
            for d in (normalize_date_str(r.get("leaderboard_publish_date")) for r in rows)
            if d
        ]
        if dates:
            publish_date = max(dates)
            # Filter strictly to the latest publish_date so multi-snapshot/full Parquet files
            # can NEVER let older higher-ranked snapshots overwrite current scores.
            latest_rows = [
                r
                for r in rows
                if normalize_date_str(r.get("leaderboard_publish_date")) == publish_date
            ]
            if latest_rows:
                rows = latest_rows

    has_rank = "rank" in columns

    def row_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        sc = to_float(row.get(score_col))
        if has_rank:
            rk = to_int(row.get("rank"))
            return (
                1 if rk is None else 0,
                rk if rk is not None else 0,
                1 if sc is None else 0,
                -(sc if sc is not None else 0.0),
            )
        return (1 if sc is None else 0, -(sc if sc is not None else 0.0))

    rows.sort(key=row_sort_key)

    tier_cfg = config.get("reasoning_tiers", {})
    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        model_name = str(row.get(name_col) or "").strip()
        if not model_name or model_name in seen_names:
            continue
        seen_names.add(model_name)

        score = to_float(row.get(score_col))
        rank = to_int(row.get("rank")) if has_rank else idx
        if score is None:
            continue

        _, arena_base, arena_tier = extract_effort_tier(
            name=model_name,
            slug=None,
            raw_reasoning_hint=None,
            tier_config=tier_cfg,
        )

        records.append(
            {
                "model_name": model_name,
                "base_name": arena_base,
                "effort_tier": arena_tier,
                "score": round(score, 2),
                "rank": rank if rank is not None else idx,
                "rating_lower": round(to_float(row.get("rating_lower")), 2)
                if to_float(row.get("rating_lower")) is not None
                else None,
                "rating_upper": round(to_float(row.get("rating_upper")), 2)
                if to_float(row.get("rating_upper")) is not None
                else None,
                "vote_count": to_int(row.get("vote_count")),
                "organization": str(row.get("organization") or "").strip() or None,
                "license": str(row.get("license") or "").strip() or None,
                "publish_date": normalize_date_str(row.get("leaderboard_publish_date"))
                or publish_date,
            }
        )

    if not records:
        raise RuntimeError("Arena Parquet parsed 0 valid overall model entries.")

    meta = {
        "variant": variant,
        "category": category,
        "score_column": score_col,
        "source_urls": loaded_urls,
        "raw_count": len(records),
    }
    return records, publish_date, meta


# ---------------------------------------------------------------------------
# Alignment, Reasoning Tier Deduplication, Tagging & Value Score
# ---------------------------------------------------------------------------


def build_arena_lookup(
    arena_records: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    by_exact: dict[str, dict[str, Any]] = {}
    by_lower: dict[str, dict[str, Any]] = {}
    by_norm_full: dict[str, list[dict[str, Any]]] = {}
    by_slug_full: dict[str, list[dict[str, Any]]] = {}
    by_norm_base: dict[str, list[dict[str, Any]]] = {}

    for rec in arena_records:
        name = rec["model_name"]
        by_exact[name] = rec
        by_lower[name.lower()] = rec

        stripped_name = strip_quant_tags(name)
        for cand_full in {name, stripped_name}:
            if cand_full:
                by_norm_full.setdefault(normalize_text(cand_full), []).append(rec)
                sk = to_slug_key(cand_full)
                if sk:
                    by_slug_full.setdefault(sk, []).append(rec)

        base_candidates = {
            normalize_text(rec["base_name"]),
            normalize_text(strip_quant_tags(rec["base_name"])),
        }
        org_canon = canonical_creator(rec.get("organization"), config)
        org_raw = normalize_text(rec.get("organization") or "")
        for bn in list(base_candidates):
            for pref in {org_canon, org_raw}:
                stripped_org = strip_creator_prefix(bn, pref)
                if stripped_org:
                    base_candidates.add(stripped_org)
        for bn in base_candidates:
            if bn:
                existing = by_norm_base.setdefault(bn, [])
                if rec not in existing:
                    existing.append(rec)

    for alias, target in config.get("matching", {}).get("arena_aliases", {}).items():
        target_rec = by_exact.get(target) or by_lower.get(str(target).lower())
        if target_rec:
            by_norm_full.setdefault(normalize_text(alias), []).append(target_rec)
            sk = to_slug_key(alias)
            if sk:
                by_slug_full.setdefault(sk, []).append(target_rec)

    def unique_records(bucket: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, recs in bucket.items():
            uniq = {r["model_name"]: r for r in recs}
            if len(uniq) == 1:
                out[k] = next(iter(uniq.values()))
        return out

    return {
        "exact": by_exact,
        "lower": by_lower,
        "norm_unique": unique_records(by_norm_full),
        "slug_unique": unique_records(by_slug_full),
        "by_norm_base": by_norm_base,
    }


def is_explicitly_blocked(model: dict[str, Any], config: dict[str, Any]) -> bool:
    explicit_map: dict[str, Any] = config.get("matching", {}).get("explicit_map", {})
    explicit_lower = {k.lower(): v for k, v in explicit_map.items()}
    for key in (model.get("aa_id"), model.get("aa_slug"), model.get("id"), model.get("raw_name"), model.get("name")):
        if not key:
            continue
        if key in explicit_map:
            return explicit_map[key] is None
        if key.lower() in explicit_lower:
            return explicit_lower[key.lower()] is None
    return False


def match_model_to_arena(
    model: dict[str, Any],
    arena_lookup: dict[str, Any],
    config: dict[str, Any],
    allow_series_fallback: bool = False,
    excluded_arena_names: set[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Conservative model matcher (strictly refuses fuzzy guessing):
      1. Explicit map (`config/model_map.json` -> matching.explicit_map).
         An explicit `null` value blocks automatic matching.
      2. Exact case-insensitive match or unambiguous normalized/slug full-name match (preserving tier).
      3. Optional strict series-level fallback (only after deduplication):
         Requires EXACT normalized base-model equality (ignoring quantization tags & redundant creator
         prefix) AND compatible creator/org, and blocks mismatched low-effort vs high-effort tiers.
    """
    excluded = excluded_arena_names or set()
    matching_cfg = config.get("matching", {})
    explicit_map: dict[str, Any] = matching_cfg.get("explicit_map", {})
    explicit_lower = {k.lower(): v for k, v in explicit_map.items()}

    candidate_keys = [
        k
        for k in (
            model.get("aa_id"),
            model.get("aa_slug"),
            model.get("raw_name"),
            model.get("name"),
        )
        if k
    ]

    # 1. Explicit mapping (supports explicit null block)
    for key in candidate_keys:
        if key in explicit_map or key.lower() in explicit_lower:
            mapped = explicit_map[key] if key in explicit_map else explicit_lower[key.lower()]
            if mapped is None:
                return None, None
            rec = arena_lookup["exact"].get(mapped) or arena_lookup["lower"].get(str(mapped).lower())
            if rec and rec["model_name"] not in excluded:
                return rec, "explicit"
            return None, None

    if not matching_cfg.get("allow_exact_normalized_match", True):
        return None, None

    # 2. Exact case-insensitive match on clean or raw name
    for nm in (model.get("name"), model.get("raw_name")):
        if nm and nm.lower() in arena_lookup["lower"]:
            rec = arena_lookup["lower"][nm.lower()]
            if rec["model_name"] not in excluded:
                return rec, "exact"

    # 3. Unambiguous normalized full-name or exact aa_slug match (preserves effort tier)
    for nm in (model.get("name"), model.get("raw_name")):
        if nm:
            norm_full = normalize_text(nm)
            rec = arena_lookup["norm_unique"].get(norm_full)
            if rec and rec["model_name"] not in excluded:
                return rec, "normalized_exact"

    aa_slug = model.get("aa_slug")
    if aa_slug:
        slug_key = to_slug_key(aa_slug)
        rec = arena_lookup.get("slug_unique", {}).get(slug_key)
        if rec and rec["model_name"] not in excluded and rec.get("effort_tier") == model.get("effort_tier"):
            aa_creator = canonical_creator(model.get("creator"), config)
            if (
                not aa_creator
                or not rec.get("organization")
                or canonical_creator(rec["organization"], config) == aa_creator
            ):
                return rec, "normalized_exact"

    # 4. Strict same-series tier fallback (only when base_name matches 100% identically)
    if allow_series_fallback and matching_cfg.get("allow_series_tier_fallback", True):
        aa_creator = canonical_creator(model.get("creator"), config)
        raw_base_norm = normalize_text(strip_quant_tags(model.get("base_name") or model["name"]))
        base_lookup_keys = [raw_base_norm]
        stripped_aa_org = strip_creator_prefix(raw_base_norm, aa_creator)
        if stripped_aa_org and stripped_aa_org not in base_lookup_keys:
            base_lookup_keys.append(stripped_aa_org)
        if aa_creator:
            prefixed = f"{aa_creator} {raw_base_norm}"
            if prefixed not in base_lookup_keys:
                base_lookup_keys.append(prefixed)

        cands: list[dict[str, Any]] = []
        seen_cands: set[str] = set()
        for bk in base_lookup_keys:
            for c in arena_lookup["by_norm_base"].get(bk, []):
                if c["model_name"] not in seen_cands and c["model_name"] not in excluded:
                    seen_cands.add(c["model_name"])
                    cands.append(c)

        if cands:
            compatible = [
                c
                for c in cands
                if not aa_creator
                or not c.get("organization")
                or canonical_creator(c["organization"], config) == aa_creator
            ]
            if compatible:
                aa_tier = model.get("effort_tier")
                # Guard: never map a Low/Minimal/Non-reasoning AA variant onto a Max/xHigh/High Arena variant
                low_tiers = {"Low", "Minimal", "Non-reasoning"}
                high_tiers = {"Max", "xHigh", "High"}

                # Prefer exact tier match if present in compatible list
                exact_tier = [c for c in compatible if c.get("effort_tier") == aa_tier]
                if exact_tier:
                    best = max(exact_tier, key=lambda c: c["score"])
                    return best, "normalized_exact"

                filtered = [
                    c
                    for c in compatible
                    if not (aa_tier in low_tiers and c.get("effort_tier") in high_tiers)
                    and not (aa_tier in high_tiers and c.get("effort_tier") == "Non-reasoning")
                ]
                if filtered:
                    tier_priority = config.get("reasoning_tiers", {}).get("tier_priority", {})
                    best = max(
                        filtered,
                        key=lambda c: (
                            tier_priority.get(c.get("effort_tier") or "", 3),
                            c["score"],
                        ),
                    )
                    return best, "series_tier_fallback"

    return None, None


def enforce_unique_arena_matches(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure 1-to-1 binding: no two AA models can claim the same Arena model_name."""
    by_arena_name: dict[str, list[dict[str, Any]]] = {}
    for m in models:
        arena = m.get("arena")
        if isinstance(arena, dict) and arena.get("model_name"):
            by_arena_name.setdefault(arena["model_name"], []).append(m)

    for claimants in by_arena_name.values():
        if len(claimants) <= 1:
            continue
        claimants.sort(
            key=lambda m: (
                MATCH_TYPE_PRIORITY.get((m.get("arena") or {}).get("match_type") or "", 0),
                m.get("aa", {}).get("intelligence_index") if m.get("aa", {}).get("intelligence_index") is not None else -1.0,
                m.get("name", "").lower(),
            ),
            reverse=True,
        )
        for loser in claimants[1:]:
            loser["arena"] = None
    return models


def deduplicate_reasoning_tiers(
    models: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    tier_cfg = config.get("reasoning_tiers", {})
    mode = tier_cfg.get("dedupe_mode", "keep_highest_score")
    keep_non_reasoning_separate = bool(tier_cfg.get("keep_non_reasoning_separate", False))
    tier_priority: dict[str, int] = tier_cfg.get("tier_priority", {})

    if mode != "keep_highest_score":
        for m in models:
            m["merged_variants_count"] = 1
            m["available_tiers"] = [m["effort_tier"]] if m.get("effort_tier") else []
        return models

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for m in models:
        creator_key = canonical_creator(m.get("creator"), config)
        series_key = normalize_text(m.get("base_name") or m["name"])
        bucket = (
            "non_reasoning"
            if (keep_non_reasoning_separate and m.get("effort_tier") == "Non-reasoning")
            else "default"
        )
        groups.setdefault((creator_key, series_key, bucket), []).append(m)

    def sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        aa_idx = item.get("aa", {}).get("intelligence_index")
        has_exact_arena = 1 if isinstance(item.get("arena"), dict) else 0
        arena_score = item["arena"].get("score") if isinstance(item.get("arena"), dict) else -1.0
        tier_prio = tier_priority.get(item.get("effort_tier") or "", 0)
        speed = item.get("performance", {}).get("output_tokens_per_second")
        rel = item.get("release_date") or ""
        return (
            1 if aa_idx is not None else 0,
            aa_idx if aa_idx is not None else -1.0,
            has_exact_arena,
            arena_score if arena_score is not None else -1.0,
            tier_prio,
            speed if speed is not None else -1.0,
            rel,
        )

    deduped: list[dict[str, Any]] = []
    for variants in groups.values():
        variants_sorted = sorted(variants, key=sort_key, reverse=True)
        winner = copy.deepcopy(variants_sorted[0])
        tiers: list[str] = []
        for v in variants_sorted:
            t = v.get("effort_tier")
            if t and t not in tiers:
                tiers.append(t)
        winner["merged_variants_count"] = len(variants_sorted)
        winner["available_tiers"] = tiers
        deduped.append(winner)

    return deduped


def format_arena_block(
    arena_rec: dict[str, Any] | None,
    match_type: str | None,
) -> dict[str, Any] | None:
    if not arena_rec:
        return None
    return {
        "model_name": arena_rec.get("model_name"),
        "effort_tier": arena_rec.get("effort_tier"),
        "score": arena_rec.get("score"),
        "rank": arena_rec.get("rank"),
        "rating_lower": arena_rec.get("rating_lower"),
        "rating_upper": arena_rec.get("rating_upper"),
        "vote_count": arena_rec.get("vote_count"),
        "organization": arena_rec.get("organization"),
        "license": arena_rec.get("license"),
        "match_type": match_type,
    }


def ensure_unique_model_ids(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee unique `id` per model so rank/value maps never silently collide across creators."""
    seen: set[str] = set()
    for m in models:
        base_id = str(m.get("id") or to_slug_key(m.get("name") or "model") or "model")
        cand = base_id
        if cand in seen:
            creator_slug = to_slug_key(m.get("creator") or "")
            if creator_slug and f"{base_id}-{creator_slug}" not in seen:
                cand = f"{base_id}-{creator_slug}"
            else:
                suffix = 2
                while f"{base_id}-{suffix}" in seen:
                    suffix += 1
                cand = f"{base_id}-{suffix}"
        seen.add(cand)
        m["id"] = cand
    return models


def compute_tags_ranks_and_scores(
    models: list[dict[str, Any]],
    config: dict[str, Any],
    today: date,
) -> list[dict[str, Any]]:
    models = ensure_unique_model_ids(models)
    selection_cfg = config.get("selection", {})
    tags_cfg = config.get("tags", {})
    val_cfg = config.get("value_score", {})

    new_release_days = int(selection_cfg.get("new_release_days", 30))
    divergence_threshold = int(selection_cfg.get("rank_divergence_threshold", 10))

    chinese_creators = {c.lower() for c in tags_cfg.get("chinese_creators", [])}
    chinese_prefixes = tuple(p.lower() for p in tags_cfg.get("chinese_model_prefixes", []))
    non_open_licenses = {lic.lower() for lic in tags_cfg.get("non_open_licenses", [])}
    open_creators = {c.lower() for c in tags_cfg.get("open_weights_creators", [])}
    open_patterns = [
        re.compile(pat, flags=re.IGNORECASE)
        for pat in tags_cfg.get("open_weights_name_patterns", [])
    ]
    reasoning_keywords = tuple(k.lower() for k in tags_cfg.get("reasoning_name_keywords", []))
    overrides = tags_cfg.get("overrides", {})

    price_floor = float(val_cfg.get("price_floor_usd", 0.05))
    log_scale = float(val_cfg.get("log_price_scale", 10.0))
    log_offset = float(val_cfg.get("log_price_offset", 2.0))

    # 1. Assign 1-based AA intelligence rank across deduplicated scored models
    indexed = [m for m in models if m.get("aa", {}).get("intelligence_index") is not None]
    indexed.sort(
        key=lambda m: (
            -(m["aa"]["intelligence_index"]),
            -(m["arena"]["score"] if isinstance(m.get("arena"), dict) and m["arena"].get("score") is not None else -1.0),
            m["name"].lower(),
        )
    )
    for rank_i, m in enumerate(indexed, start=1):
        m["aa"]["rank"] = rank_i
    for m in models:
        if m.get("aa", {}).get("intelligence_index") is None:
            m.setdefault("aa", {})["rank"] = None

    # 1b. Assign 1-based speed rank (strictly from performance_v3 output_tokens_per_second)
    with_speed = [
        m for m in models if m.get("performance", {}).get("output_tokens_per_second") is not None
    ]
    with_speed.sort(
        key=lambda m: (
            -(m["performance"]["output_tokens_per_second"]),
            -(m.get("aa", {}).get("intelligence_index") or -1.0),
            m["name"].lower(),
        )
    )
    for spd_i, m in enumerate(with_speed, start=1):
        m["performance"]["speed_rank"] = spd_i
    for m in models:
        if m.get("performance", {}).get("output_tokens_per_second") is None:
            m.setdefault("performance", {})["speed_rank"] = None

    # 1c. Assign apples-to-apples cohort ranks among models that have BOTH AA & Arena scores
    both_scored = [
        m
        for m in models
        if m.get("aa", {}).get("rank") is not None
        and isinstance(m.get("arena"), dict)
        and m["arena"].get("score") is not None
    ]
    aa_cohort_order = sorted(both_scored, key=lambda m: m["aa"]["rank"])
    aa_cohort_rank_map = {m["id"]: idx for idx, m in enumerate(aa_cohort_order, start=1)}
    arena_cohort_order = sorted(
        both_scored,
        key=lambda m: (
            -(m["arena"]["score"]),
            m["arena"].get("rank") or 999999,
            m["name"].lower(),
        ),
    )
    arena_cohort_rank_map = {m["id"]: idx for idx, m in enumerate(arena_cohort_order, start=1)}

    # 2. Compute tags and raw value scores
    raw_value_scores: dict[str, float] = {}

    for m in models:
        key_candidates = [
            k for k in (m.get("aa_id"), m.get("aa_slug"), m.get("id"), m.get("name"), m.get("base_name")) if k
        ]

        def get_override(flag_name: str) -> bool | None:
            ov_map = overrides.get(flag_name, {})
            if not isinstance(ov_map, dict):
                return None
            ov_lower = {k.lower(): v for k, v in ov_map.items()}
            for ck in key_candidates:
                if ck in ov_map:
                    return bool(ov_map[ck])
                if ck.lower() in ov_lower:
                    return bool(ov_lower[ck.lower()])
            return None

        creator_l = (m.get("creator") or "").strip().lower()
        arena_org_l = (
            (m["arena"].get("organization") or "").strip().lower()
            if isinstance(m.get("arena"), dict)
            else ""
        )
        name_l = m["name"].strip().lower()

        # is_chinese
        ov_cn = get_override("is_chinese")
        if ov_cn is not None:
            is_chinese = ov_cn
        else:
            is_chinese = (
                creator_l in chinese_creators
                or arena_org_l in chinese_creators
                or any(name_l.startswith(pref) for pref in chinese_prefixes)
            )

        # is_open_weights (priority: explicit override -> live AA flag -> Arena license -> creator/name rules -> fallback tag)
        ov_open = get_override("is_open_weights")
        raw_flags = m.get("raw_flags") or {}
        fallback_tags = m.get("_fallback_tags") or {}
        if ov_open is not None:
            is_open_weights = ov_open
        elif raw_flags.get("is_open_weights") is not None:
            is_open_weights = bool(raw_flags["is_open_weights"])
        elif isinstance(m.get("arena"), dict) and m["arena"].get("license"):
            lic_l = m["arena"]["license"].strip().lower()
            is_open_weights = lic_l not in non_open_licenses
        elif creator_l in open_creators:
            is_open_weights = True
        elif any(pat.search(m["name"]) for pat in open_patterns):
            is_open_weights = True
        else:
            is_open_weights = bool(fallback_tags.get("is_open_weights", False))

        # is_reasoning
        ov_reason = get_override("is_reasoning")
        tier = m.get("effort_tier")
        if ov_reason is not None:
            is_reasoning = ov_reason
        elif tier == "Non-reasoning":
            is_reasoning = False
        elif raw_flags.get("is_reasoning") is not None:
            is_reasoning = bool(raw_flags["is_reasoning"])
        elif tier is not None:
            is_reasoning = True
        elif isinstance(m.get("arena"), dict) and m["arena"].get("effort_tier") not in (None, "Non-reasoning"):
            is_reasoning = True
        elif any(kw in name_l for kw in reasoning_keywords):
            is_reasoning = True
        else:
            is_reasoning = bool(fallback_tags.get("is_reasoning", False))

        # is_new (released within N days of today UTC; allow -1 day for UTC+ timezones on launch day)
        rel_dt = parse_date_safe(m.get("release_date"))
        is_new = bool(rel_dt is not None and -1 <= (today - rel_dt).days <= new_release_days)

        # rank divergence (keep both raw and apples-to-apples cohort gaps; base is_divergent on cohort gap)
        aa_rank = m.get("aa", {}).get("rank")
        arena_rank = m["arena"].get("rank") if isinstance(m.get("arena"), dict) else None
        if aa_rank is not None and arena_rank is not None:
            rank_gap: int | None = aa_rank - arena_rank
            abs_rank_gap: int | None = abs(rank_gap)
        else:
            rank_gap = None
            abs_rank_gap = None

        aa_cohort_rank = aa_cohort_rank_map.get(m["id"])
        arena_cohort_rank = arena_cohort_rank_map.get(m["id"])
        if aa_cohort_rank is not None and arena_cohort_rank is not None:
            cohort_rank_gap: int | None = aa_cohort_rank - arena_cohort_rank
            abs_cohort_rank_gap: int | None = abs(cohort_rank_gap)
            is_divergent = abs_cohort_rank_gap >= divergence_threshold
        else:
            cohort_rank_gap = None
            abs_cohort_rank_gap = None
            is_divergent = False

        m["tags"] = {
            "is_chinese": is_chinese,
            "is_open_weights": is_open_weights,
            "is_reasoning": is_reasoning,
            "is_new": is_new,
            "is_divergent": is_divergent,
        }
        m["comparison"] = {
            "aa_rank": aa_rank,
            "arena_rank": arena_rank,
            "rank_gap": rank_gap,
            "abs_rank_gap": abs_rank_gap,
            "aa_cohort_rank": aa_cohort_rank,
            "arena_cohort_rank": arena_cohort_rank,
            "cohort_rank_gap": cohort_rank_gap,
            "abs_cohort_rank_gap": abs_cohort_rank_gap,
        }

        # Composite value / cost-performance metric (for paid commercial API models: price > 0)
        aa_idx = m.get("aa", {}).get("intelligence_index")
        blended_price = m.get("pricing", {}).get("blended_3to1_per_1m")
        if aa_idx is not None and blended_price is not None and blended_price > 0:
            effective_price = max(blended_price, price_floor)
            denom = math.log10(effective_price * log_scale + log_offset)
            raw_val = aa_idx / denom if denom > 0 else None
            ipd = round(aa_idx / blended_price, 2)
            if raw_val is not None:
                raw_value_scores[m["id"]] = raw_val
            m["metrics"] = {
                "value_score": None,
                "value_score_raw": round(raw_val, 2) if raw_val is not None else None,
                "value_rank": None,
                "intelligence_per_dollar": ipd,
            }
        else:
            m["metrics"] = {
                "value_score": None,
                "value_score_raw": None,
                "value_rank": None,
                "intelligence_per_dollar": None,
            }

    # Normalize value_score to 0-100 scale and assign value_rank
    if raw_value_scores:
        max_raw = max(raw_value_scores.values())
        ranked_val_ids = sorted(
            raw_value_scores.keys(),
            key=lambda mid: raw_value_scores[mid],
            reverse=True,
        )
        val_rank_map = {mid: idx for idx, mid in enumerate(ranked_val_ids, start=1)}
        for m in models:
            mid = m["id"]
            if mid in raw_value_scores and max_raw > 0:
                m["metrics"]["value_score"] = round((raw_value_scores[mid] / max_raw) * 100.0, 1)
                m["metrics"]["value_rank"] = val_rank_map[mid]

    # Sort final list: AA intelligence index desc -> Arena score desc -> name asc
    models.sort(
        key=lambda m: (
            0 if m.get("aa", {}).get("intelligence_index") is not None else 1,
            -(m["aa"]["intelligence_index"] if m.get("aa", {}).get("intelligence_index") is not None else -1.0),
            0 if isinstance(m.get("arena"), dict) and m["arena"].get("score") is not None else 1,
            -(m["arena"]["score"] if isinstance(m.get("arena"), dict) and m["arena"].get("score") is not None else -1.0),
            m["name"].lower(),
        )
    )

    clean_models: list[dict[str, Any]] = []
    for m in models:
        out = copy.deepcopy(m)
        out.pop("raw_flags", None)
        out.pop("_fallback_tags", None)
        out["creator_color"] = normalize_hex_color(out.get("creator_color"))
        clean_models.append(out)
    return clean_models


def build_meta_catalog_stats(models: list[dict[str, Any]]) -> tuple[dict[str, int], list[dict[str, Any]]]:
    tag_counts = {
        "chinese": sum(1 for m in models if m["tags"]["is_chinese"]),
        "open_weights": sum(1 for m in models if m["tags"]["is_open_weights"]),
        "reasoning": sum(1 for m in models if m["tags"]["is_reasoning"]),
        "new": sum(1 for m in models if m["tags"]["is_new"]),
        "divergent": sum(1 for m in models if m["tags"]["is_divergent"]),
        "has_arena": sum(1 for m in models if isinstance(m.get("arena"), dict)),
        "has_speed": sum(1 for m in models if m["performance"]["output_tokens_per_second"] is not None),
        "has_value": sum(1 for m in models if m["metrics"]["value_score"] is not None),
    }

    creator_map: dict[str, dict[str, Any]] = {}
    for m in models:
        c = m.get("creator") or "Unknown"
        if c not in creator_map:
            creator_map[c] = {
                "name": c,
                "color": m.get("creator_color"),
                "is_chinese": bool(m["tags"]["is_chinese"]),
                "model_count": 0,
            }
        creator_map[c]["model_count"] += 1
        creator_map[c]["is_chinese"] = creator_map[c]["is_chinese"] or bool(m["tags"]["is_chinese"])
        if not creator_map[c]["color"] and m.get("creator_color"):
            creator_map[c]["color"] = m["creator_color"]

    creators = sorted(creator_map.values(), key=lambda x: (-x["model_count"], x["name"].lower()))
    return tag_counts, creators


# ---------------------------------------------------------------------------
# Dual-Track Fallback Helpers
# ---------------------------------------------------------------------------


def extract_old_models(old_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not old_data:
        return []
    models = old_data.get("models")
    if isinstance(models, list) and models:
        return copy.deepcopy(models)
    featured = old_data.get("featured")
    if isinstance(featured, list) and featured:
        return copy.deepcopy(featured)
    return []


def extract_old_arena_maps(
    old_models: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[dict[str, Any], str | None]]]:
    exact_map: dict[str, dict[str, Any]] = {}
    base_buckets: dict[str, list[tuple[dict[str, Any], str | None]]] = {}
    for m in old_models:
        arena = m.get("arena")
        if not isinstance(arena, dict):
            continue
        for key in (m.get("aa_id"), m.get("aa_slug"), m.get("id"), m.get("name")):
            if key:
                exact_map[str(key).lower()] = copy.deepcopy(arena)
        base_name = m.get("base_name")
        if base_name:
            base_buckets.setdefault(str(base_name).lower(), []).append(
                (copy.deepcopy(arena), m.get("effort_tier"))
            )

    base_unique: dict[str, tuple[dict[str, Any], str | None]] = {}
    for bk, entries in base_buckets.items():
        arena_names = {e[0].get("model_name") for e in entries}
        if len(arena_names) == 1:
            base_unique[bk] = entries[0]
    return exact_map, base_unique


def restore_raw_flags_from_old(model: dict[str, Any]) -> dict[str, Any]:
    """
    Preserve prior derived tags as low-priority fallback when AA fails and Arena refreshes,
    so fresh Arena licenses can still override stale guesses.
    """
    tags = model.get("tags") if isinstance(model.get("tags"), dict) else {}
    m = copy.deepcopy(model)
    m["raw_flags"] = {
        "is_open_weights": None,
        "is_reasoning": None,
    }
    m["_fallback_tags"] = {
        "is_open_weights": tags.get("is_open_weights"),
        "is_reasoning": tags.get("is_reasoning"),
    }
    return m


def build_arena_only_models(arena_records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Cold-start fallback builder if Arena succeeds when no prior leaderboard.json exists."""
    models: list[dict[str, Any]] = []
    for rec in arena_records:
        name = rec["model_name"]
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        models.append(
            {
                "id": slug or name,
                "aa_id": None,
                "aa_slug": None,
                "name": name,
                "raw_name": name,
                "base_name": rec["base_name"],
                "effort_tier": rec.get("effort_tier"),
                "creator": rec.get("organization") or "Unknown",
                "creator_id": None,
                "creator_color": None,
                "release_date": None,
                "aa": {
                    "intelligence_index": None,
                    "index_total_cost_usd": None,
                    "rank": None,
                },
                "pricing": {
                    "input_per_1m": None,
                    "output_per_1m": None,
                    "blended_3to1_per_1m": None,
                    "cache_hit_per_1m": None,
                    "cache_write_per_1m": None,
                },
                "performance": {
                    "output_tokens_per_second": None,
                    "time_to_first_token_seconds": None,
                    "time_to_first_answer_token_seconds": None,
                },
                "arena": format_arena_block(rec, "arena_only"),
                "merged_variants_count": 1,
                "available_tiers": [rec["effort_tier"]] if rec.get("effort_tier") else [],
                "raw_flags": {
                    "is_open_weights": None,
                    "is_reasoning": None,
                },
            }
        )
    return models


# ---------------------------------------------------------------------------
# Inspection Modes
# ---------------------------------------------------------------------------


def inspect_aa_api(session: requests.Session) -> int:
    api_key = os.environ.get("AA_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] AA_API_KEY is not set. Set $env:AA_API_KEY first.", file=sys.stderr)
        return 1

    print(f"Fetching {AA_FREE_ENDPOINT} ...")
    items, meta = fetch_aa_raw_pages(session, api_key)
    print("\n=== AA TOP-LEVEL METADATA ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\nTotal models fetched across {meta.get('_pages_fetched')} page(s): {len(items)}")

    if items:
        all_top_keys = sorted({k for item in items for k in item.keys()})
        print("\n=== ALL DISCOVERED MODEL KEYS ===")
        print(all_top_keys)

        nested_keys: dict[str, list[str]] = {}
        for k in all_top_keys:
            sub = sorted(
                {
                    sk
                    for item in items
                    if isinstance(item.get(k), dict)
                    for sk in item[k].keys()
                }
            )
            if sub:
                nested_keys[k] = sub
        print("\n=== NESTED DICT KEYS ===")
        print(json.dumps(nested_keys, ensure_ascii=False, indent=2))

        scored_sample = next(
            (x for x in items if (x.get("evaluations") or {}).get("artificial_analysis_intelligence_index") is not None),
            items[0],
        )
        print("\n=== SAMPLE SCORED MODEL ===")
        print(json.dumps(scored_sample, ensure_ascii=False, indent=2))
    return 0


def inspect_arena_variants(session: requests.Session, config: dict[str, Any]) -> int:
    for variant in ("text", "text_style_control"):
        print("=" * 72)
        print(f"ARENA VARIANT: {variant}")
        recs, pub_date, meta = fetch_arena_models(session, config, variant_override=variant)
        print(f"Publish date: {pub_date} | Rows: {len(recs)} | Score col: {meta['score_column']}")
        for r in recs[:10]:
            print(
                f"  #{r['rank']:<3} {r['model_name']:<38} score={r['score']:<8} org={r['organization']}"
            )
    return 0


# ---------------------------------------------------------------------------
# Summary Printer & GitHub Actions Step Summary
# ---------------------------------------------------------------------------


def print_summary(payload: dict[str, Any], output_path: Path, write_status: str) -> None:
    meta = payload["meta"]
    models = payload["models"]

    aa_src = meta["sources"]["aa"]
    arena_src = meta["sources"]["arena"]

    print("\n" + "=" * 86)
    print("LEADERBOARD SYNC SUMMARY")
    print("=" * 86)
    print(f"Updated (UTC) : {meta['updated_at_utc']}")
    print(
        f"Source AA     : status={aa_src['status']} | snapshot_date={aa_src['snapshot_date']} "
        f"| raw={aa_src.get('raw_total_count')} scored={aa_src.get('scored_raw_count')} | error={aa_src['error']}"
    )
    print(
        f"Source Arena  : status={arena_src['status']} | publish_date={arena_src['publish_date']} "
        f"| variant={arena_src.get('variant')} | raw={arena_src.get('raw_count')} | error={arena_src['error']}"
    )
    print(
        f"Models        : total={meta['total_models_count']} | arena_matched={meta['matched_arena_count']}/{meta['total_models_count']} ({meta['match_rate_pct']}%)"
    )
    print(f"Output File   : {output_path} ({write_status})")

    print("\n--- TOP 5 PREVIEW ---")
    header = (
        f"{'#':<3} {'Model':<30} {'Creator':<12} {'AA':>4} "
        f"{'Arena':>12} {'Speed':>8} {'Price(3:1)':>10} {'Val':>5}  Tags"
    )
    print(header)
    print("-" * len(header))
    for i, m in enumerate(models[:5], start=1):
        aa_idx = m["aa"]["intelligence_index"]
        aa_str = f"{aa_idx:.0f}" if aa_idx is not None else "N/A"

        arena = m.get("arena")
        if isinstance(arena, dict) and arena.get("score") is not None:
            arena_str = f"{arena['score']:.0f}(#{arena['rank']})"
        else:
            arena_str = "null"

        spd = m["performance"]["output_tokens_per_second"]
        spd_str = f"{spd:.0f}t/s" if spd is not None else "N/A"

        price = m["pricing"]["blended_3to1_per_1m"]
        price_str = f"${price:.2f}" if price is not None else "N/A"

        val = m["metrics"]["value_score"]
        val_str = f"{val:.1f}" if val is not None else "N/A"

        active_tags = [k.replace("is_", "") for k, v in m["tags"].items() if v]
        tag_str = ",".join(active_tags) if active_tags else "-"

        print(
            f"{i:<3} {m['name'][:29]:<30} {(m['creator'] or '')[:11]:<12} {aa_str:>4} "
            f"{arena_str:>12} {spd_str:>8} {price_str:>10} {val_str:>5}  {tag_str}"
        )

    unmatched_top = meta.get("unmatched_top_models", [])
    if unmatched_top:
        print(f"\nUnmatched in Top 36 ({len(unmatched_top)}): {', '.join(unmatched_top)}")
    print("=" * 86)


def write_github_step_summary(payload: dict[str, Any], write_status: str) -> None:
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_file:
        return
    meta = payload["meta"]
    aa_src = meta["sources"]["aa"]
    arena_src = meta["sources"]["arena"]
    lines = [
        "## AI Leaderboard Sync Summary",
        "",
        f"- **Updated (UTC):** `{meta['updated_at_utc']}` ({write_status})",
        f"- **Artificial Analysis:** `{aa_src['status']}` (snapshot `{aa_src['snapshot_date']}`, error: `{aa_src['error']}`)",
        f"- **Arena ({arena_src.get('variant')}):** `{arena_src['status']}` (publish `{arena_src['publish_date']}`, error: `{arena_src['error']}`)",
        f"- **Arena Match Rate:** `{meta['matched_arena_count']}/{meta['total_models_count']}` (`{meta['match_rate_pct']}%`)",
        "",
        "### Top 10 Preview",
        "",
        "| # | Model | Creator | AA Index | Arena | Speed (v3) | Blended Price (3:1) | Value |",
        "| :- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, m in enumerate(payload["models"][:10], start=1):
        aa_idx = m["aa"]["intelligence_index"]
        arena = m.get("arena")
        arena_str = f"{arena['score']:.1f} (#{arena['rank']})" if isinstance(arena, dict) else "—"
        spd = m["performance"]["output_tokens_per_second"]
        spd_str = f"{spd:.0f} t/s" if spd is not None else "—"
        price = m["pricing"]["blended_3to1_per_1m"]
        price_str = f"${price:.2f}" if price is not None else "—"
        val = m["metrics"]["value_score"]
        val_str = f"{val:.1f}" if val is not None else "—"
        lines.append(
            f"| {i} | {m['name']} | {m['creator']} | {aa_idx if aa_idx is not None else '—'} "
            f"| {arena_str} | {spd_str} | {price_str} | {val_str} |"
        )

    unmatched = meta.get("unmatched_top_models", [])
    if unmatched:
        lines.extend(
            [
                "",
                f"### Unmatched Models in Top 36 ({len(unmatched)})",
                "",
                ", ".join(f"`{u}`" for u in unmatched),
            ]
        )

    try:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except Exception as exc:
        print(f"[WARN] Failed to write GITHUB_STEP_SUMMARY: {exc}", file=sys.stderr)


def write_github_outputs(
    aa_status: str,
    arena_status: str,
    degraded: bool,
    summary: str,
) -> None:
    gh_output = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not gh_output:
        return
    try:
        safe_summary = summary.replace("\n", " ").replace("\r", " ").strip()
        with open(gh_output, "a", encoding="utf-8") as fh:
            fh.write(f"aa_status={aa_status}\n")
            fh.write(f"arena_status={arena_status}\n")
            fh.write(f"degraded={'true' if degraded else 'false'}\n")
            fh.write(f"degraded_summary={safe_summary}\n")
    except Exception as exc:
        print(f"[WARN] Failed to write GITHUB_OUTPUT: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Main Orchestrator (Dual-Track Independent Fault Tolerance)
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and merge Artificial Analysis + Arena official leaderboards."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--inspect-aa", action="store_true", help="Print real AA API schema & sample.")
    parser.add_argument("--inspect-arena", action="store_true", help="Compare Arena text vs text_style_control.")
    parser.add_argument("--dry-run", action="store_true", help="Run full pipeline without writing output JSON.")
    parser.add_argument("--force-write", action="store_true", help="Write output JSON even if data content is unchanged.")
    parser.add_argument("--simulate-aa-fail", action="store_true", help="Simulate AA failure for fault-tolerance testing.")
    parser.add_argument("--simulate-arena-fail", action="store_true", help="Simulate Arena failure for fault-tolerance testing.")
    args = parser.parse_args()

    config = load_json_file(args.config)
    if not config:
        print(f"[ERROR] Failed to load config file: {args.config}", file=sys.stderr)
        return 1

    if args.inspect_aa:
        return inspect_aa_api(build_http_session())
    if args.inspect_arena:
        return inspect_arena_variants(build_http_session(), config)

    session: Any = None
    if not args.simulate_aa_fail or not args.simulate_arena_fail:
        try:
            session = build_http_session()
        except RuntimeError:
            # Allow offline unit tests that mock fetch_aa_models / fetch_arena_models to run without requests
            session = None

    # 1. Load previous leaderboard.json first (for dual-track fallback & diff check)
    old_data = load_json_file(args.output)
    old_models = extract_old_models(old_data)
    old_meta = old_data.get("meta", {}) if isinstance(old_data, dict) else {}
    old_sources = old_meta.get("sources", {}) if isinstance(old_meta, dict) else {}

    now_iso = utc_now_iso()
    today = utc_today()

    # 2. Independent Track A: Artificial Analysis
    aa_ok = False
    aa_models: list[dict[str, Any]] = []
    aa_snapshot_date: str | None = (old_sources.get("aa") or {}).get("snapshot_date")
    aa_error: str | None = None
    aa_raw_meta: dict[str, Any] = {}

    try:
        aa_models, aa_snapshot_date, aa_raw_meta = fetch_aa_models(
            session,
            config,
            simulate_fail=args.simulate_aa_fail,
        )
        aa_ok = True
        print(
            f"[OK] Artificial Analysis fetched: {aa_raw_meta.get('_raw_total_count')} total, "
            f"{len(aa_models)} active scored models (snapshot={aa_snapshot_date})"
        )
    except Exception as exc:
        aa_error = str(exc)
        print(f"[WARN] Artificial Analysis fetch failed: {aa_error}", file=sys.stderr)

    # 3. Independent Track B: Arena Official Parquet
    arena_ok = False
    arena_records: list[dict[str, Any]] = []
    arena_publish_date: str | None = (old_sources.get("arena") or {}).get("publish_date")
    arena_error: str | None = None
    arena_variant = config.get("arena", {}).get("variant", "text_style_control")
    arena_meta: dict[str, Any] = {"variant": arena_variant}

    try:
        arena_records, arena_publish_date, arena_meta = fetch_arena_models(
            session,
            config,
            simulate_fail=args.simulate_arena_fail,
        )
        arena_ok = True
        print(
            f"[OK] Arena ({arena_meta['variant']}) fetched: {len(arena_records)} overall models "
            f"(publish_date={arena_publish_date})"
        )
    except Exception as exc:
        arena_error = str(exc)
        print(f"[WARN] Arena fetch failed: {arena_error}", file=sys.stderr)

    # 4. Guard: if BOTH sources failed, never touch existing data/leaderboard.json
    if not aa_ok and not arena_ok:
        err_msg = (
            f"Both sources failed. Artificial Analysis: {aa_error} | Arena: {arena_error}"
        )
        print(
            "[ERROR] Both Artificial Analysis and Arena failed. "
            "Preserving existing data/leaderboard.json untouched.",
            file=sys.stderr,
        )
        write_github_outputs("failed", "failed", True, err_msg)
        return 1

    # 5. Merge according to which track(s) succeeded
    if aa_ok and arena_ok:
        arena_lookup = build_arena_lookup(arena_records, config)
        # Pass 1: exact / explicit match before dedup so tied AA tiers prefer Arena-matched tier
        for m in aa_models:
            matched_rec, match_type = match_model_to_arena(
                m, arena_lookup, config, allow_series_fallback=False
            )
            m["arena"] = format_arena_block(matched_rec, match_type)
        merged_models = deduplicate_reasoning_tiers(aa_models, config)
        merged_models = enforce_unique_arena_matches(merged_models)
        claimed_arena_names = {
            m["arena"]["model_name"]
            for m in merged_models
            if isinstance(m.get("arena"), dict) and m["arena"].get("model_name")
        }
        # Pass 2: strict same-series tier fallback on deduplicated winners (ordered by AA index desc)
        fallback_order = sorted(
            [m for m in merged_models if m.get("arena") is None],
            key=lambda m: (
                m.get("aa", {}).get("intelligence_index")
                if m.get("aa", {}).get("intelligence_index") is not None
                else -1.0
            ),
            reverse=True,
        )
        for m in fallback_order:
            matched_rec, match_type = match_model_to_arena(
                m,
                arena_lookup,
                config,
                allow_series_fallback=True,
                excluded_arena_names=claimed_arena_names,
            )
            if matched_rec:
                m["arena"] = format_arena_block(matched_rec, match_type)
                claimed_arena_names.add(matched_rec["model_name"])
        merged_models = enforce_unique_arena_matches(merged_models)

    elif aa_ok and not arena_ok:
        # AA succeeded, Arena failed -> preserve old Arena block per model safely
        old_exact_map, old_base_map = extract_old_arena_maps(old_models)
        for m in aa_models:
            if is_explicitly_blocked(m, config):
                m["arena"] = None
                continue
            preserved = None
            for k in (m.get("aa_id"), m.get("aa_slug"), m.get("id"), m.get("name")):
                if k and str(k).lower() in old_exact_map:
                    preserved = copy.deepcopy(old_exact_map[str(k).lower()])
                    break
            m["arena"] = preserved
        merged_models = deduplicate_reasoning_tiers(aa_models, config)
        low_tiers = {"Low", "Minimal", "Non-reasoning"}
        high_tiers = {"Max", "xHigh", "High"}
        for m in merged_models:
            if m.get("arena") is None and m.get("base_name") and not is_explicitly_blocked(m, config):
                entry = old_base_map.get(m["base_name"].lower())
                if entry:
                    preserved_arena, prev_tier = entry
                    aa_tier = m.get("effort_tier")
                    arena_tier = preserved_arena.get("effort_tier") or prev_tier
                    if not (aa_tier in low_tiers and arena_tier in high_tiers) and not (
                        aa_tier in high_tiers and arena_tier == "Non-reasoning"
                    ):
                        m["arena"] = copy.deepcopy(preserved_arena)
        merged_models = enforce_unique_arena_matches(merged_models)

    else:
        # AA failed, Arena succeeded -> preserve old AA fields, refresh Arena
        arena_lookup = build_arena_lookup(arena_records, config)
        if old_models:
            merged_models = [restore_raw_flags_from_old(old_m) for old_m in old_models]
            for m in merged_models:
                matched_rec, match_type = match_model_to_arena(
                    m, arena_lookup, config, allow_series_fallback=False
                )
                m["arena"] = format_arena_block(matched_rec, match_type)
            merged_models = enforce_unique_arena_matches(merged_models)
            claimed_arena_names = {
                m["arena"]["model_name"]
                for m in merged_models
                if isinstance(m.get("arena"), dict) and m["arena"].get("model_name")
            }
            for m in merged_models:
                if m.get("arena") is None:
                    matched_rec, match_type = match_model_to_arena(
                        m,
                        arena_lookup,
                        config,
                        allow_series_fallback=True,
                        excluded_arena_names=claimed_arena_names,
                    )
                    if matched_rec:
                        m["arena"] = format_arena_block(matched_rec, match_type)
                        claimed_arena_names.add(matched_rec["model_name"])
            merged_models = enforce_unique_arena_matches(merged_models)
        else:
            merged_models = build_arena_only_models(arena_records, config)

    # 6. Compute ranks, filter tags, and value scores
    final_models = compute_tags_ranks_and_scores(merged_models, config, today)

    # Validate minimum threshold (>= 10 valid models) AND relative retention guard against partial pagination truncation
    selection_cfg = config.get("selection", {})
    min_valid = int(selection_cfg.get("min_valid_models", 10))
    min_retention_ratio = float(selection_cfg.get("min_retention_ratio", 0.5))
    valid_count = sum(
        1
        for m in final_models
        if m.get("aa", {}).get("intelligence_index") is not None
        or (isinstance(m.get("arena"), dict) and m["arena"].get("score") is not None)
    )
    if valid_count < min_valid:
        err_msg = (
            f"Valid model count ({valid_count}) < minimum required ({min_valid}); "
            "aborted write to protect existing data."
        )
        print(
            f"[ERROR] Valid model count ({valid_count}) < minimum required ({min_valid}). "
            "Aborting write to protect existing data.",
            file=sys.stderr,
        )
        write_github_outputs(
            "ok" if aa_ok else "failed",
            "ok" if arena_ok else "failed",
            True,
            err_msg,
        )
        return 1

    old_count = len(old_models)
    if (
        not args.force_write
        and old_count >= 30
        and min_retention_ratio > 0
        and valid_count < int(math.floor(old_count * min_retention_ratio))
    ):
        err_msg = (
            f"Suspicious model count drop ({valid_count} vs previous {old_count}, "
            f"below {int(min_retention_ratio * 100)}% retention threshold); "
            "aborted write to protect existing data (pass --force-write to override)."
        )
        print(f"[ERROR] {err_msg}", file=sys.stderr)
        write_github_outputs(
            "ok" if aa_ok else "failed",
            "ok" if arena_ok else "failed",
            True,
            err_msg,
        )
        return 1

    tag_counts, creators = build_meta_catalog_stats(final_models)
    total_matched = sum(1 for m in final_models if isinstance(m.get("arena"), dict))
    match_rate_pct = round((total_matched / len(final_models)) * 100.0, 1) if final_models else 0.0
    unmatched_top = [
        f"{m['name']} ({m.get('aa_slug') or m['id']})"
        for m in final_models[:36]
        if not isinstance(m.get("arena"), dict)
    ]

    old_aa_src = old_sources.get("aa") or {}
    old_arena_src = old_sources.get("arena") or {}

    arena_pub_dt = parse_date_safe(arena_publish_date)
    arena_age_days = (today - arena_pub_dt).days if arena_pub_dt is not None else None
    max_arena_stale_days = int(selection_cfg.get("max_arena_stale_days", 45))
    min_match_rate_pct = float(selection_cfg.get("min_match_rate_pct", 25.0))

    payload: dict[str, Any] = {
        "meta": {
            "schema_version": SCHEMA_VERSION,
            "updated_at_utc": now_iso,
            "total_models_count": len(final_models),
            "matched_arena_count": total_matched,
            "match_rate_pct": match_rate_pct,
            "tag_counts": tag_counts,
            "creators": creators,
            "unmatched_top_models": unmatched_top,
            "sources": {
                "aa": {
                    "status": "ok" if aa_ok else "failed",
                    "snapshot_date": aa_snapshot_date,
                    "error": aa_error,
                    "raw_total_count": aa_raw_meta.get("_raw_total_count")
                    if aa_ok
                    else old_aa_src.get("raw_total_count"),
                    "scored_raw_count": aa_raw_meta.get("_scored_raw_count")
                    if aa_ok
                    else old_aa_src.get("scored_raw_count"),
                    "intelligence_index_version": aa_raw_meta.get("intelligence_index_version")
                    if aa_ok
                    else old_aa_src.get("intelligence_index_version"),
                },
                "arena": {
                    "status": "ok" if arena_ok else "failed",
                    "publish_date": arena_publish_date,
                    "error": arena_error,
                    "variant": arena_meta.get("variant") or old_arena_src.get("variant"),
                    "category": arena_meta.get("category") or config.get("arena", {}).get("category", "overall"),
                    "raw_count": len(arena_records) if arena_ok else old_arena_src.get("raw_count"),
                },
            },
            "attribution": [
                {
                    "name": "Artificial Analysis",
                    "url": "https://artificialanalysis.ai",
                    "note": "Model intelligence index, performance_v3 throughput, and token pricing via Artificial Analysis Free Data API v2.",
                },
                {
                    "name": "Arena (lmarena-ai/leaderboard-dataset)",
                    "url": "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset",
                    "license": "CC-BY-4.0",
                    "note": "Human preference text leaderboard ratings and rankings via official Hugging Face Parquet dataset.",
                },
            ],
            "config_summary": {
                "new_release_days": config.get("selection", {}).get("new_release_days", 30),
                "rank_divergence_threshold": config.get("selection", {}).get("rank_divergence_threshold", 10),
                "dedupe_mode": config.get("reasoning_tiers", {}).get("dedupe_mode", "keep_highest_score"),
                "blended_price_formula": "(3 * input_price + 1 * output_price) / 4",
                "value_score_formula": "normalized(intelligence_index / log10(max(blended_price, price_floor) * 10 + 2)) * 100 (paid models with blended_price > 0)",
            },
        },
        "models": final_models,
    }

    if args.dry_run:
        write_status = "DRY-RUN / NOT WRITTEN"
    else:
        old_sig = payload_semantic_signature(old_data)
        new_sig = payload_semantic_signature(payload)
        if not args.force_write and old_sig is not None and old_sig == new_sig:
            write_status = "UNCHANGED / SKIPPED WRITE"
        else:
            write_json_atomic(args.output, payload)
            write_status = "WRITTEN"

    print_summary(payload, args.output, write_status)
    write_github_step_summary(payload, write_status)

    degraded_parts: list[str] = []
    if not aa_ok:
        degraded_parts.append(f"Artificial Analysis failed: {aa_error}")
    if not arena_ok:
        degraded_parts.append(f"Arena failed: {arena_error}")
    if (
        arena_ok
        and max_arena_stale_days > 0
        and arena_age_days is not None
        and arena_age_days > max_arena_stale_days
    ):
        degraded_parts.append(
            f"Arena dataset stale: publish_date={arena_publish_date} ({arena_age_days}d old > {max_arena_stale_days}d threshold)"
        )
    if (
        aa_ok
        and arena_ok
        and min_match_rate_pct > 0
        and len(final_models) >= 20
        and match_rate_pct < min_match_rate_pct
    ):
        degraded_parts.append(
            f"Arena match rate abnormally low: {match_rate_pct}% ({total_matched}/{len(final_models)} < {min_match_rate_pct}% threshold)"
        )

    if degraded_parts and os.environ.get("GITHUB_ACTIONS") == "true":
        for msg in degraded_parts:
            print(f"::warning title=AI Leaderboard Degraded Sync::{msg}")

    write_github_outputs(
        "ok" if aa_ok else "failed",
        "ok" if arena_ok else "failed",
        bool(degraded_parts),
        " | ".join(degraded_parts),
    )

    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
