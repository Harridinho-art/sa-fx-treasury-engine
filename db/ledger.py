"""
db/ledger.py
Lightweight SQLite Trade Blotter & Treasury Governance Audit Trail.
Replaces fragile spreadsheets with traceable trade execution records and policy logs.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


DEFAULT_DB_PATH = Path("db/treasury_ledger.db")


class TreasuryLedger:
    """Manages persistent OTC hedge trades and governance audit events in SQLite."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trade_blotter (
                    trade_id TEXT PRIMARY KEY,
                    executed_at TEXT NOT NULL,
                    trade_type TEXT NOT NULL,
                    bank_name TEXT NOT NULL,
                    pair TEXT NOT NULL,
                    maturity_date TEXT NOT NULL,
                    notional_fcy REAL NOT NULL,
                    strike_or_rate REAL NOT NULL,
                    t0_npv_zar REAL NOT NULL,
                    allocated_cva_zar REAL DEFAULT 0.0,
                    ifrs9_designated TEXT DEFAULT 'Yes'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details TEXT NOT NULL
                )
            """)
            conn.commit()

    def sync_trade_book(
        self,
        trade_book: pd.DataFrame,
        alloc_df: Optional[pd.DataFrame] = None,
        actor: str = "Treasury Automation Engine",
    ) -> int:
        """Upserts the active ORE trade book into SQLite and logs an audit entry."""
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cva_map = {}
        if alloc_df is not None and not alloc_df.empty:
            cva_map = dict(zip(alloc_df["trade_id"], alloc_df["allocated_cva_zar"]))

        with self._connect() as conn:
            for _, tr in trade_book.iterrows():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO trade_blotter (
                        trade_id, executed_at, trade_type, bank_name, pair,
                        maturity_date, notional_fcy, strike_or_rate, t0_npv_zar,
                        allocated_cva_zar, ifrs9_designated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(tr["trade_id"]),
                        now_iso,
                        str(tr["trade_type"]),
                        str(tr["bank_name"]),
                        str(tr["pair"]),
                        str(tr["maturity_date"]),
                        float(tr["notional_fcy"]),
                        float(tr["strike_or_rate"]),
                        float(tr.get("t0_npv_zar", 0.0)),
                        float(cva_map.get(tr["trade_id"], 0.0)),
                        "Yes (Cash Flow Hedge)",
                    ),
                )
            conn.execute(
                "INSERT INTO audit_log (timestamp, event_type, actor, details) VALUES (?, ?, ?, ?)",
                (
                    now_iso,
                    "HEDGE_BOOK_SYNC",
                    actor,
                    f"Synced {len(trade_book)} OTC FX hedges across SA Authorised Dealers.",
                ),
            )
            conn.commit()
        return len(trade_book)

    def log_event(self, event_type: str, details: str, actor: str = "Treasurer") -> None:
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (timestamp, event_type, actor, details) VALUES (?, ?, ?, ?)",
                (now_iso, event_type, actor, details),
            )
            conn.commit()

    def get_blotter(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM trade_blotter ORDER BY maturity_date ASC", conn)

    def get_audit_log(self, limit: int = 20) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM audit_log ORDER BY id DESC LIMIT {int(limit)}", conn
            )