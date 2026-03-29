#!/usr/bin/env python3
"""Start the data collector daemon. Runs every 15 minutes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from apscheduler.schedulers.blocking import BlockingScheduler

from src.data.collector import MarketCollector
from src.utils.db import init_db
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.collector")


def main():
    init_db()
    collector = MarketCollector()

    scheduler = BlockingScheduler()
    scheduler.add_job(
        collector.run_collection_cycle,
        "interval",
        minutes=15,
        id="market_collector",
        max_instances=1,
    )

    logger.info("Starting data collector (every 15 minutes)")
    logger.info("Running initial collection...")
    collector.run_collection_cycle()

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Collector stopped")


if __name__ == "__main__":
    main()
