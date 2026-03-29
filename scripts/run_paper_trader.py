#!/usr/bin/env python3
"""Start paper trading. Requires data collector to be running."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from apscheduler.schedulers.blocking import BlockingScheduler

from src.execution.paper_trader import PaperTrader
from src.utils.db import init_db
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.paper_trader")


def main():
    init_db()
    trader = PaperTrader()

    logger.info("Fitting baseline model on historical data...")
    trader.fit_model()

    summary = trader.model.summary()
    if not summary["fitted"]:
        logger.error("Model could not be fitted. Run historical backfill first.")
        sys.exit(1)

    logger.info(f"Model fitted with {summary['num_buckets']} price buckets")

    scheduler = BlockingScheduler()
    scheduler.add_job(
        trader.run_cycle,
        "interval",
        minutes=15,
        id="paper_trader",
        max_instances=1,
    )

    logger.info("Starting paper trader (every 15 minutes)")
    logger.info("Running initial cycle...")
    trader.run_cycle()

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        perf = trader.get_performance_summary()
        logger.info("Paper trader stopped. Final performance:")
        for k, v in perf.items():
            logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
