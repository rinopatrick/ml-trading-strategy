import sqlite3

import pandas as pd

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ohlcv (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    date DATE NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume INTEGER,
    asset_type TEXT,
    UNIQUE(symbol, date)
);

CREATE TABLE IF NOT EXISTS features (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    date DATE NOT NULL,
    feature_name TEXT NOT NULL,
    value REAL,
    UNIQUE(symbol, date, feature_name)
);

CREATE TABLE IF NOT EXISTS backtest_results (
    id INTEGER PRIMARY KEY,
    strategy TEXT NOT NULL,
    run_date DATETIME,
    sharpe REAL, sortino REAL, max_dd REAL,
    win_rate REAL, profit_factor REAL,
    parameters TEXT
);
"""

_DB_PATH: str = "trading_data.db"


def _get_conn() -> sqlite3.Connection:
    return sqlite3.connect(_DB_PATH)


def init_db(db_path: str = "trading_data.db") -> sqlite3.Connection:
    """Initialize database with tables for OHLCV, features, signals."""
    global _DB_PATH
    _DB_PATH = db_path
    conn = _get_conn()
    conn.executescript(_SCHEMA)
    conn.close()
    return _get_conn()


def save_ohlcv(data: pd.DataFrame, asset_type: str) -> None:
    """Save OHLCV data to database.

    Expects columns: symbol, date, open, high, low, close, volume.
    The DataFrame is written to the ``ohlcv`` table with the given
    *asset_type*.  Duplicate (symbol, date) rows are silently replaced.
    """
    if data.empty:
        return
    df = data[["symbol", "date", "open", "high", "low", "close", "volume"]].copy()
    df["asset_type"] = asset_type
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    conn = _get_conn()
    try:
        df.to_sql("ohlcv", conn, if_exists="append", index=False, method=_upsert_ohlcv)
        conn.commit()
    finally:
        conn.close()


def _upsert_ohlcv(table, conn, keys, data_iter):
    """INSERT OR REPLACE into ohlcv to honour the UNIQUE(symbol, date) constraint."""
    data_rows = list(data_iter)
    cols = ", ".join(keys)
    placeholders = ", ".join(["?"] * len(keys))
    sql = f"INSERT OR REPLACE INTO {table.name} ({cols}) VALUES ({placeholders})"
    conn.executemany(sql, data_rows)


def load_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Load OHLCV data from database for *symbol* between *start* and *end* (inclusive)."""
    conn = _get_conn()
    try:
        sql = (
            "SELECT symbol, date, open, high, low, close, volume, asset_type "
            "FROM ohlcv WHERE symbol = ? AND date >= ? AND date <= ? ORDER BY date"
        )
        df = pd.read_sql_query(sql, conn, params=(symbol, start, end))
        df["date"] = pd.to_datetime(df["date"])
        return df
    finally:
        conn.close()


def save_features(features: pd.DataFrame, symbol: str) -> None:
    """Save computed features to database.

    Expects a DataFrame whose index is a DatetimeIndex (dates) and whose
    columns are feature names.  Each (symbol, date, feature_name) triple is
    stored as one row.  Duplicates are silently replaced.
    """
    if features.empty:
        return
    records = []
    for date, row in features.iterrows():
        date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
        for col in features.columns:
            records.append((symbol, date_str, col, float(row[col])))
    conn = _get_conn()
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO features (symbol, date, feature_name, value) "
            "VALUES (?, ?, ?, ?)",
            records,
        )
        conn.commit()
    finally:
        conn.close()


def save_backtest_results(results: dict) -> None:
    """Save backtest results to database.

    *results* must contain at least ``strategy``.  Optional keys:
    run_date, sharpe, sortino, max_dd, win_rate, profit_factor, parameters.
    """
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO backtest_results "
            "(strategy, run_date, sharpe, sortino, max_dd, win_rate, profit_factor, parameters) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                results.get("strategy"),
                results.get("run_date"),
                results.get("sharpe"),
                results.get("sortino"),
                results.get("max_dd"),
                results.get("win_rate"),
                results.get("profit_factor"),
                results.get("parameters"),
            ),
        )
        conn.commit()
    finally:
        conn.close()
