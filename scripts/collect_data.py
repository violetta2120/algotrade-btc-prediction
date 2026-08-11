"""
collect_data.py
───────────────
Main data collection script. Orchestrates all fetch modules and
produces the final raw_dataset.csv used by feature engineering.

Usage
-----
    python collect_data.py                  # use defaults from config.yaml
    python collect_data.py --start 2020-01-01
    python collect_data.py --skip-trends    # skip Google Trends (rate-limit prone)
    python collect_data.py --verbose        # debug logging

Output
------
    data/raw/btc_daily_ohlcv.csv
    data/raw/btc_4h_ohlcv.csv
    data/external/macro_data.csv
    data/external/fear_greed.csv
    data/external/google_trends.csv
    data/external/onchain_metrics.csv
    data/raw/raw_dataset.csv              ← feeds into feature engineering
    data/raw/metadata.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

# ── Add project root to path (needed when running from any directory) ─────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    fetch_binance_ohlcv,
    aggregate_4h_to_daily,
    fetch_macro_data,
    fetch_fear_greed,
    fetch_google_trends,
    fetch_all_onchain,
    merge_all_sources,
    validate_dataset,
)


# ── Logging setup ─────────────────────────────────────────────────────────────
def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(PROJECT_ROOT / "data" / "collection.log", mode="w"),
        ],
    )


# ── Config loader ─────────────────────────────────────────────────────────────
def load_config(config_path: Path) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args: argparse.Namespace) -> None:
    logger = logging.getLogger("collect_data")

    # Load config
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    cfg = load_config(cfg_path)

    start_date = args.start or cfg["asset"]["start_date"]
    symbol     = cfg["asset"]["symbol"]
    cm_asset   = cfg["asset"]["cm_asset"]

    # Resolve output directories
    raw_dir  = PROJECT_ROOT / cfg["paths"]["raw"]
    ext_dir  = PROJECT_ROOT / cfg["paths"]["external"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("BTC Direction Prediction — Data Collection")
    logger.info("=" * 60)
    logger.info("Start date : %s", start_date)
    logger.info("Symbol     : %s", symbol)
    logger.info("Output dir : %s", raw_dir)

    # ── 1. Price Data ─────────────────────────────────────────────────────────
    logger.info("\n[1/5] Fetching Binance OHLCV ...")

    btc_daily = fetch_binance_ohlcv(
        symbol=symbol,
        timeframe=cfg["timeframes"]["daily"],
        start_date=start_date,
        save_path=raw_dir / "btc_daily_ohlcv.csv",
    )

    btc_4h = fetch_binance_ohlcv(
        symbol=symbol,
        timeframe=cfg["timeframes"]["intraday"],
        start_date=start_date,
        save_path=raw_dir / "btc_4h_ohlcv.csv",
    )

    btc_4h_daily = aggregate_4h_to_daily(btc_4h) if not btc_4h.empty else None

    # ── 2. Macro Data ─────────────────────────────────────────────────────────
    logger.info("\n[2/5] Fetching macro data ...")
    macro_df = fetch_macro_data(
        tickers_dict=cfg["macro"]["tickers"],
        start_date=start_date,
        ffill_limit=cfg["macro"]["ffill_limit"],
        save_path=ext_dir / "macro_data.csv",
    )

    # ── 3. Sentiment ──────────────────────────────────────────────────────────
    logger.info("\n[3/5] Fetching sentiment data ...")

    fng_df = fetch_fear_greed(save_path=ext_dir / "fear_greed.csv")

    trends_df = None
    if not args.skip_trends:
        trends_df = fetch_google_trends(
            keywords=cfg["sentiment"]["trends_keywords"],
            start_date=start_date,
            ffill_limit=cfg["sentiment"]["trends_ffill_limit"],
            save_path=ext_dir / "google_trends.csv",
        )
    else:
        logger.info("   Google Trends skipped (--skip-trends)")

    # ── 4. On-Chain ───────────────────────────────────────────────────────────
    logger.info("\n[4/5] Fetching on-chain metrics ...")
    onchain_df = fetch_all_onchain(
        metrics_list=cfg["onchain"]["metrics"],
        asset=cm_asset,
        start_date=start_date,
        rate_limit_sleep=cfg["onchain"]["rate_limit_sleep"],
        save_path=ext_dir / "onchain_metrics.csv",
    )

    # ── 5. Merge & Validate ───────────────────────────────────────────────────
    logger.info("\n[5/5] Merging all sources ...")
    raw_dataset = merge_all_sources(
        price_df      =btc_daily,
        intraday_4h_df=btc_4h_daily,
        macro_df      =macro_df,
        fng_df        =fng_df,
        trends_df     =trends_df,
        onchain_df    =onchain_df,
        ffill_limit   =cfg["merge"]["ffill_limit"],
        max_missing_pct=cfg["merge"]["max_missing_pct"],
    )

    # Validate
    report = validate_dataset(raw_dataset)

    # ── Save outputs ──────────────────────────────────────────────────────────
    csv_path = raw_dir / "raw_dataset.csv"
    raw_dataset.to_csv(csv_path)
    logger.info("\n✅ Saved raw_dataset.csv → %s", csv_path)

    try:
        raw_dataset.to_parquet(raw_dir / "raw_dataset.parquet")
        logger.info("✅ Saved raw_dataset.parquet")
    except ImportError:
        logger.warning("pyarrow not installed — skipping Parquet save")

    # Save metadata
    meta = {
        "created_at":   datetime.now().isoformat(),
        "start_date":   start_date,
        "shape":        list(raw_dataset.shape),
        "date_start":   str(raw_dataset.index[0].date()),
        "date_end":     str(raw_dataset.index[-1].date()),
        "columns":      raw_dataset.columns.tolist(),
        "missing_pct":  report["missing_value_pct"].round(4).to_dict(),
        "validation":   {k: str(v) for k, v in report.items() if k != "missing_value_pct"},
    }
    meta_path = raw_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("✅ Saved metadata.json → %s", meta_path)

    logger.info("\n%s", "=" * 60)
    logger.info("COLLECTION COMPLETE")
    logger.info("Dataset: %d days × %d features", *raw_dataset.shape)
    logger.info("Next step: python feature_engineering.py")
    logger.info("%s", "=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect all raw data for BTC direction prediction."
    )
    parser.add_argument(
        "--start", type=str, default=None,
        help="Override start date (YYYY-MM-DD). Default: from config.yaml"
    )
    parser.add_argument(
        "--skip-trends", action="store_true",
        help="Skip Google Trends fetch (useful when hitting rate limits)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG-level logging"
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    main(args)
