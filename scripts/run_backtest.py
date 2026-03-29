#!/usr/bin/env python3
"""Run walk-forward backtest on historical data.

Usage:
    python scripts/run_backtest.py                  # Basic baseline-only backtest
    python scripts/run_backtest.py --enhanced       # Full ensemble backtest with per-category analysis
    python scripts/run_backtest.py --enhanced --train-months 3 --test-months 1
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.db import init_db
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.backtest")


def main():
    parser = argparse.ArgumentParser(description="Walk-forward backtesting")
    parser.add_argument("--enhanced", action="store_true", help="Use full ensemble with per-category tracking")
    parser.add_argument("--train-months", type=int, default=6, help="Training window in months")
    parser.add_argument("--test-months", type=int, default=1, help="Test window in months")
    args = parser.parse_args()

    init_db()

    if args.enhanced:
        from src.backtest.enhanced_engine import EnhancedBacktestEngine
        engine = EnhancedBacktestEngine()

        min_date, max_date = engine.get_date_range()
        if not min_date:
            logger.error("No historical data. Run backfill first: python scripts/backfill_historical.py")
            sys.exit(1)

        logger.info(f"Data range: {min_date} to {max_date}")
        logger.info("Starting enhanced walk-forward backtest...")

        result = engine.run_walk_forward(
            train_months=args.train_months,
            test_months=args.test_months,
            use_ensemble=True,
        )
        engine.print_summary(result)
    else:
        from src.backtest.engine import BacktestEngine
        engine = BacktestEngine()

        min_date, max_date = engine.get_date_range()
        if not min_date:
            logger.error("No historical data. Run backfill first: python scripts/backfill_historical.py")
            sys.exit(1)

        logger.info(f"Data range: {min_date} to {max_date}")
        logger.info("Starting walk-forward backtest...")

        results = engine.run_walk_forward(
            train_months=args.train_months,
            test_months=args.test_months,
        )
        engine.print_summary(results)


if __name__ == "__main__":
    main()
