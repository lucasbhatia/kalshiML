"""Database connection and query utilities for SQLite."""

import sqlite3
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import yaml


def get_db_path() -> str:
    config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    db_rel_path = config["data"]["db_path"]
    return str(Path(__file__).parent.parent.parent / db_rel_path)


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    if db_path is None:
        db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def get_db(db_path: Optional[str] = None):
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None):
    """Create all tables if they don't exist."""
    with get_db(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


SCHEMA_SQL = """
-- Markets snapshot (collected every 15 min)
CREATE TABLE IF NOT EXISTS market_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    snapshot_ts DATETIME NOT NULL,
    title TEXT,
    series_ticker TEXT,
    event_ticker TEXT,
    category TEXT,
    status TEXT,
    yes_bid_dollars REAL,
    no_bid_dollars REAL,
    yes_ask_dollars REAL,
    no_ask_dollars REAL,
    yes_bid_size_fp REAL,
    yes_ask_size_fp REAL,
    volume REAL,
    open_interest REAL,
    close_time DATETIME,
    created_time DATETIME,
    settlement_time DATETIME
);
CREATE INDEX IF NOT EXISTS idx_snapshots_ticker ON market_snapshots(ticker);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON market_snapshots(snapshot_ts);
CREATE INDEX IF NOT EXISTS idx_snapshots_ticker_ts ON market_snapshots(ticker, snapshot_ts);

-- Historical settled markets (backfill)
CREATE TABLE IF NOT EXISTS historical_markets (
    ticker TEXT PRIMARY KEY,
    title TEXT,
    series_ticker TEXT,
    event_ticker TEXT,
    category TEXT,
    result TEXT,
    yes_price_at_close REAL,
    volume REAL,
    close_time DATETIME,
    settlement_time DATETIME,
    created_time DATETIME
);
CREATE INDEX IF NOT EXISTS idx_hist_category ON historical_markets(category);
CREATE INDEX IF NOT EXISTS idx_hist_result ON historical_markets(result);
CREATE INDEX IF NOT EXISTS idx_hist_close ON historical_markets(close_time);

-- Candlestick data
CREATE TABLE IF NOT EXISTS candlesticks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    timestamp DATETIME NOT NULL,
    open_price REAL,
    high_price REAL,
    low_price REAL,
    close_price REAL,
    volume REAL,
    UNIQUE(ticker, timestamp)
);
CREATE INDEX IF NOT EXISTS idx_candles_ticker ON candlesticks(ticker);

-- Historical trades
CREATE TABLE IF NOT EXISTS historical_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    trade_id TEXT,
    timestamp DATETIME NOT NULL,
    price REAL,
    count INTEGER,
    taker_side TEXT,
    UNIQUE(ticker, trade_id)
);
CREATE INDEX IF NOT EXISTS idx_htrades_ticker ON historical_trades(ticker);
CREATE INDEX IF NOT EXISTS idx_htrades_ts ON historical_trades(timestamp);

-- Orderbook snapshots
CREATE TABLE IF NOT EXISTS orderbook_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    snapshot_ts DATETIME NOT NULL,
    side TEXT NOT NULL,
    price_dollars REAL,
    quantity_fp REAL
);
CREATE INDEX IF NOT EXISTS idx_ob_ticker ON orderbook_snapshots(ticker);
CREATE INDEX IF NOT EXISTS idx_ob_ts ON orderbook_snapshots(snapshot_ts);

-- Paper trades
CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    entry_time DATETIME NOT NULL,
    entry_price REAL NOT NULL,
    side TEXT NOT NULL,
    contracts REAL NOT NULL,
    maker_fee REAL NOT NULL,
    fill_time DATETIME,
    settlement_time DATETIME,
    settlement_result TEXT,
    pnl REAL,
    bankroll_before REAL,
    bankroll_after REAL
);
CREATE INDEX IF NOT EXISTS idx_pt_ticker ON paper_trades(ticker);
CREATE INDEX IF NOT EXISTS idx_pt_entry ON paper_trades(entry_time);

-- Daily performance log
CREATE TABLE IF NOT EXISTS daily_performance (
    date DATE PRIMARY KEY,
    starting_bankroll REAL,
    ending_bankroll REAL,
    trades_placed INTEGER,
    trades_settled INTEGER,
    wins INTEGER,
    losses INTEGER,
    gross_pnl REAL,
    fees_paid REAL,
    net_pnl REAL,
    max_drawdown_pct REAL,
    sharpe_ratio REAL
);

-- Backtest results
CREATE TABLE IF NOT EXISTS backtest_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_ts DATETIME NOT NULL,
    train_start DATE,
    train_end DATE,
    test_start DATE,
    test_end DATE,
    total_trades INTEGER,
    win_rate REAL,
    gross_pnl REAL,
    net_pnl REAL,
    sharpe_ratio REAL,
    max_drawdown_pct REAL,
    avg_edge REAL,
    brier_score REAL,
    params_json TEXT
);

-- Prediction log: every ensemble prediction, reconciled with outcomes
CREATE TABLE IF NOT EXISTS prediction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    prediction_ts DATETIME NOT NULL,
    model_prob REAL NOT NULL,
    yes_bid REAL,
    no_bid REAL,
    best_side TEXT,
    best_edge REAL,
    net_edge REAL,
    confidence TEXT,
    should_trade INTEGER,
    category TEXT,
    signals_json TEXT,
    trade_placed INTEGER DEFAULT 0,
    trade_side TEXT,
    trade_price REAL,
    trade_contracts INTEGER,
    settlement_result TEXT,
    settlement_time DATETIME,
    outcome INTEGER,
    pnl REAL,
    brier_contribution REAL
);
CREATE INDEX IF NOT EXISTS idx_predlog_ticker ON prediction_log(ticker);
CREATE INDEX IF NOT EXISTS idx_predlog_ts ON prediction_log(prediction_ts);
CREATE INDEX IF NOT EXISTS idx_predlog_category ON prediction_log(category);
CREATE INDEX IF NOT EXISTS idx_predlog_settled ON prediction_log(settlement_result);

-- Model performance: daily aggregated metrics per signal source
CREATE TABLE IF NOT EXISTS model_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date DATE NOT NULL,
    signal_source TEXT NOT NULL,
    category TEXT DEFAULT 'all',
    num_predictions INTEGER,
    num_settled INTEGER,
    brier_score REAL,
    log_loss REAL,
    accuracy REAL,
    avg_edge REAL,
    avg_confidence REAL,
    calibration_json TEXT,
    UNIQUE(date, signal_source, category)
);
CREATE INDEX IF NOT EXISTS idx_modperf_date ON model_performance(date);
CREATE INDEX IF NOT EXISTS idx_modperf_source ON model_performance(signal_source);
"""
