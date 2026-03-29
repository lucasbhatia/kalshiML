#!/usr/bin/env python3
"""One-time historical data pull. Run this before backtesting."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.historical import HistoricalBackfill
from src.utils.db import init_db
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.backfill")


def main():
    init_db()
    backfill = HistoricalBackfill()

    logger.info("Starting historical data backfill...")
    logger.info("This may take several hours for the full dataset.")

    result = backfill.run_full_backfill()

    logger.info(f"Backfill complete:")
    logger.info(f"  Markets: {result['markets']}")
    logger.info(f"  Trades:  {result['trades']}")
    logger.info(f"  Candles: {result['candles']}")
    logger.info(f"  Time:    {result['elapsed_seconds']:.0f}s")


if __name__ == "__main__":
    main()
