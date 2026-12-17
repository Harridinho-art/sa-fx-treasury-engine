"""
core/smart_ingestion.py
Universal CSV/Excel Smart Ingestion & Treasury Context Extractor.

Handles:
- Standard vertical FX transaction ledgers (zero-click pass-through)
- Non-standard vertical tables with header mapping & title-row skipping
- Multi-sheet horizontal cash-flow forecasts (Weeks, Months, Quarters, Dates)
- Stacked multi-entity tables inside a single sheet (e.g., Anglo American + Glencore)
- Non-fabricating extraction of auxiliary workbook context:
  budget FX rates, macro/commodity assumptions, FX scenarios, EBITDA,
  Opening/Closing Cash, Undrawn RCF, RMI, Total Available Liquidity,
  Debt Maturity Profiles, Market Benchmarks, and Stress Commentary.
  Missing fields stay None so the UI displays N/A instead of fabricating data.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

WEEK_RE = re.compile(r"^(?:week|wk|w)\s*#?\s*(\d{1,2})$", re.IGNORECASE)
MONTH_NUM_RE = re.compile(r"^(?:month|mth|m)\s*#?\s*(\d{1,2})$", re.IGNORECASE)
QUARTER_RE = re.compile(r"^q([1-4])(?:\s*[-/']?\s*(\d{2,4}))?$", re.IGNORECASE)

MONTH_NAMES = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
MONTH_NAME_RE = re.compile(
    r"^(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:[\s\-/'_]+(\d{2,4}))?$",
    re.IGNORECASE,
)

NON_CASHFLOW_KEYWORDS = [
    "opening", "closing", "ending", "beginning", "net cash", "net flow",
    "total available", "available liquidity", "total liquidity", "subtotal",
    "undrawn", "rcf", "revolving credit", "marketable inventor", "rmi",
    "cash balance", "ending cash", "starting cash", "liquidity buffer",
]

COLUMN_ALIASES = {
    "value_date": [
        "value_date", "settlement_date", "settlement date", "date", "maturity",
        "maturity_date", "maturity date", "payment_date", "payment date",
        "due_date", "due date", "cashflow_date", "cash flow date", "period", "month",
    ],
    "currency": [
        "currency", "ccy", "curr", "fx", "currency_code", "currency code", "iso",
    ],
    "amount_fcy": [
        "amount_fcy", "amount", "amount (+inflow / -outflow)", "fcy_amount",
        "notional", "value", "cash_flow", "cash flow", "cashflow", "net_amount",
        "net amount", "exposure", "usd_amount", "fcy",
    ],
    "entity": [
        "entity", "entity / unit", "unit", "business_unit", "business unit",
        "company", "subsidiary", "division", "desk", "counterparty",
    ],
    "description": [
        "description", "desc", "item", "line_item", "line item", "category",
        "type", "narration", "memo", "flow_type", "details",
    ],
    "certainty": [
        "certainty", "status", "commitment", "confidence", "classification", "firm_forecast",
    ],
}

SCALE_OPTIONS = {
    "Exact Units (x 1)": 1.0,
    "Thousands (x 1,000)": 1_000.0,
    "Millions (x 1,000,000)": 1_000_000.0,
}


def empty_workbook_context() -> Dict[str, Any]:
    """Default context when running the pre-loaded Highveld demo."""
    return {
        "is_uploaded": False,
        "source_name": "Highveld Bulk Resources (Demo)",
        "sheets_imported": [],
        "entities": ["Highveld Bulk Resources"],
        "currency": "MULTI",
        "uniform_currency": False,
        "scale_mult": 1.0,
        "budget_fx_rates": {},
        "fx_scenarios_df": None,
        "macro_assumptions_df": None,
        "debt_profile_df": None,
        "market_benchmarks_df": None,
        "projected_ebitda_zar": None,
        "projected_ebitda_fcy": None,
        "liquidity_timeline": None,
        "opening_cash_fcy": None,
        "closing_cash_fcy": None,
        "undrawn_rcf_fcy": None,
        "rmi_fcy": None,
        "total_available_liquidity_fcy": None,
        "commentary_notes": [],
    }


def _parse_time_header(val, anchor_date: date) -> Optional[date]:
    if pd.isna(val):
        return None
    if isinstance(val, (pd.Timestamp, date)):
        return pd.to_datetime(val).date()

    s = str(val).strip()
    if not s or len(s) > 30:
        return None

    m = WEEK_RE.match(s)
    if m:
        return anchor_date + timedelta(days=7 * max(int(m.group(1)) - 1, 0))

    m = MONTH_NUM_RE.match(s)
    if m:
        return (pd.Timestamp(anchor_date) + pd.DateOffset(months=max(int(m.group(1)) - 1, 0))).date()

    m = QUARTER_RE.match(s)
    if m:
        q = int(m.group(1))
        yr_str = m.group(2)
        yr = int(yr_str) + (2000 if len(yr_str) == 2 else 0) if yr_str else anchor_date.year
        return date(yr, q * 3, 28)

    m = MONTH_NAME_RE.match(s)
    if m:
        month_idx = MONTH_NAMES.get(m.group(1).lower()[:3], 1)
        yr_str = m.group(2)
        if yr_str:
            yr = int(yr_str) + (2000 if len(yr_str) == 2 else 0)
        else:
            yr = anchor_date.year if month_idx >= anchor_date.month else anchor_date.year + 1
        return date(yr, month_idx, 28)

    if re.search(r"[-/]", s):
        parsed = pd.to_datetime(s, errors="coerce")
        if pd.notna(parsed):
            return parsed.date()
    return None


def _clean_numeric(val) -> Optional[float]:
    if pd.isna(val):
        return None
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if not s or s in {"-", "—", "N/A", "nan"}:
        return None
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    s = re.sub(r"[,$\s€£R]", "", s)
    try:
        num = float(s)
        return -abs(num) if neg else num
    except ValueError:
        return None


def _is_excluded_line_item(label: str) -> bool:
    low = label.lower().strip()
    return any(kw in low for kw in NON_CASHFLOW_KEYWORDS)


def _classify_liquidity_row(label: str) -> Optional[str]:
    low = label.lower().strip()
    if "opening" in low or "starting cash" in low or "beginning cash" in low:
        return "opening_cash"
    if "closing" in low or "ending cash" in low:
        return "closing_cash"
    if "undrawn" in low or "revolving credit" in low or re.search(r"\brcf\b", low):
        return "undrawn_rcf"
    if "marketable inventor" in low or re.search(r"\brmi\b", low):
        return "rmi"
    if "total available" in low or "available liquidity" in low or "total liquidity" in low:
        return "total_available_liquidity"
    if "net cash" in low or "net flow" in low:
        return "net_cash_flow"
    return None


def _infer_pair_from_text(text: str) -> Optional[str]:
    low = text.lower()
    if "usd/zar" in low or "zar/usd" in low:
        return "USD/ZAR"
    if "eur/zar" in low or "zar/eur" in low:
        return "EUR/ZAR"
    if "gbp/zar" in low or "zar/gbp" in low:
        return "GBP/ZAR"
    return None


def _detect_sheet_scale(df_raw: pd.DataFrame) -> float:
    top_text = " ".join(
        str(v) for v in df_raw.iloc[:5, :4].values.flatten() if pd.notna(v)
    ).lower()
    if any(tok in top_text for tok in ["millions", "($m)", "$m", "usd m", "r millions", "rm)"]):
        return 1_000_000.0
    if any(tok in top_text for tok in ["thousands", "($k)", "'000"]):
        return 1_000.0
    return 1.0


def _clean_entity_name(raw_header: str, fallback: str) -> str:
    s = str(raw_header).strip()
    if not s or s.lower() in {"cash flow", "cashflow", "metric", "item", "line item", "description", "nan"}:
        return fallback
    s = re.sub(r"\bcash\s*flows?\b", "", s, flags=re.IGNORECASE).strip(" -:|")
    return s if s else fallback


def inspect_workbook(file_bytes: bytes, filename: str) -> Dict[str, pd.DataFrame]:
    """Read CSV (handling ragged title rows & SA semicolon delimiters) or all Excel sheets."""
    if filename.lower().endswith(".csv"):
        text = file_bytes.decode("utf-8-sig", errors="replace")
        sample = text[:4096]
        try:
            delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delim = ";" if sample.count(";") > sample.count(",") else ","
        rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        if not rows:
            return {"CSV": pd.DataFrame()}
        max_cols = max(len(r) for r in rows)
        padded = [r + [np.nan] * (max_cols - len(r)) for r in rows]
        return {"CSV": pd.DataFrame(padded).replace("", np.nan)}

    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    return {name: pd.read_excel(xls, sheet_name=name, header=None) for name in xls.sheet_names}


def score_sheet_for_cashflows(df_raw: pd.DataFrame, sheet_name: str, anchor_date: date) -> Tuple[int, str]:
    if df_raw.empty or df_raw.shape[1] < 2:
        return (0, "unknown")

    horiz_rows = 0
    for r_idx in range(min(len(df_raw), 40)):
        row_vals = df_raw.iloc[r_idx].tolist()
        if sum(1 for v in row_vals[1:] if _parse_time_header(v, anchor_date) is not None) >= 3:
            horiz_rows += 1
    if horiz_rows >= 1:
        bonus = 10 if any(k in sheet_name.lower() for k in ["forecast", "week", "cash", "q1", "q2", "q3", "q4", "flow"]) else 0
        return (80 + horiz_rows * 5 + bonus, "horizontal_matrix")

    best_v_hits = 0
    for r_idx in range(min(len(df_raw), 10)):
        cols = [str(v).strip().lower() for v in df_raw.iloc[r_idx].tolist() if pd.notna(v)]
        hits = sum(
            1 for canonical in ["value_date", "currency", "amount_fcy"]
            if any(c in COLUMN_ALIASES[canonical] for c in cols)
        )
        best_v_hits = max(best_v_hits, hits)

    if best_v_hits >= 2:
        return (95 if best_v_hits == 3 else 60, "vertical")
    return (10, "unknown")


def extract_horizontal_matrix(
    sheets_dict: Dict[str, pd.DataFrame],
    selected_sheets: List[str],
    anchor_date: date,
    include_zeros_for_liquidity: bool = False,
) -> pd.DataFrame:
    records = []
    for sheet_name in selected_sheets:
        df_raw = sheets_dict[sheet_name]
        if df_raw.empty:
            continue

        header_rows = []
        for r_idx in range(len(df_raw)):
            row_vals = df_raw.iloc[r_idx].tolist()
            time_cols = {}
            for c_idx in range(1, len(row_vals)):
                dt = _parse_time_header(row_vals[c_idx], anchor_date)
                if dt is not None:
                    time_cols[c_idx] = (dt, str(row_vals[c_idx]).strip())
            if len(time_cols) >= 3:
                header_rows.append((r_idx, time_cols))

        for b_idx, (start_row, time_cols) in enumerate(header_rows):
            end_row = header_rows[b_idx + 1][0] if b_idx + 1 < len(header_rows) else len(df_raw)
            entity_name = _clean_entity_name(df_raw.iloc[start_row, 0], fallback=sheet_name.strip())

            for r_idx in range(start_row + 1, end_row):
                label_val = df_raw.iloc[r_idx, 0]
                if pd.isna(label_val):
                    continue
                label = str(label_val).strip()
                if not label or len(label) > 90:
                    continue

                is_cf = not _is_excluded_line_item(label)
                is_liq = _classify_liquidity_row(label) is not None
                for c_idx, (dt, p_label) in time_cols.items():
                    num = _clean_numeric(df_raw.iloc[r_idx, c_idx])
                    if num is None:
                        continue
                    if num != 0.0 or (include_zeros_for_liquidity and is_liq):
                        records.append({
                            "sheet": sheet_name.strip(),
                            "entity": entity_name,
                            "description": label,
                            "value_date": dt,
                            "period_label": p_label,
                            "raw_amount": num,
                            "is_default_cashflow": is_cf,
                        })
    return pd.DataFrame(records)


def suggest_scale_label(extracted_df: pd.DataFrame, sheets_dict: Dict[str, pd.DataFrame]) -> str:
    all_text = " ".join(
        str(v)
        for df in sheets_dict.values()
        for v in df.iloc[:15, :5].values.flatten()
        if pd.notna(v)
    ).lower()

    if extracted_df.empty:
        return "Exact Units (x 1)"
    cf_only = extracted_df[extracted_df["is_default_cashflow"]] if "is_default_cashflow" in extracted_df else extracted_df
    nonzero = cf_only[cf_only["raw_amount"] != 0.0]
    median_abs = float(nonzero["raw_amount"].abs().median()) if not nonzero.empty else 0.0

    if median_abs >= 500_000:
        return "Exact Units (x 1)"
    if 0 < median_abs < 50_000:
        if any(tok in all_text for tok in ["($k)", "thousands", "'000"]):
            return "Thousands (x 1,000)"
        return "Millions (x 1,000,000)"
    return "Exact Units (x 1)"


def extract_vertical_table(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    best_row, best_score = 0, -1
    for r_idx in range(min(len(df_raw), 10)):
        row_strs = [str(v).strip().lower() for v in df_raw.iloc[r_idx].tolist() if pd.notna(v)]
        if len(row_strs) < 2:
            continue
        score = sum(2 for aliases in COLUMN_ALIASES.values() if any(s in aliases for s in row_strs))
        if score > best_score:
            best_score, best_row = score, r_idx

    headers = [
        str(v).strip() if pd.notna(v) and str(v).strip() else f"Column_{i + 1}"
        for i, v in enumerate(df_raw.iloc[best_row].tolist())
    ]
    df_clean = df_raw.iloc[best_row + 1 :].copy().reset_index(drop=True)
    df_clean.columns = headers
    df_clean = df_clean.dropna(how="all")

    mapping: Dict[str, Optional[str]] = {k: None for k in COLUMN_ALIASES}
    for col in headers:
        col_low = col.strip().lower()
        for canonical, aliases in COLUMN_ALIASES.items():
            if mapping[canonical] is None and (col_low in aliases or any(a in col_low for a in aliases if len(a) >= 4)):
                mapping[canonical] = col
    return df_clean, mapping


def extract_workbook_context(
    sheets_dict: Dict[str, pd.DataFrame],
    source_name: str,
    selected_sheets: List[str],
    selected_entities: List[str],
    extracted_all: Optional[pd.DataFrame],
    currency: str,
    uniform_currency: bool,
    scale_mult: float,
) -> Dict[str, Any]:
    """
    Scan the entire uploaded workbook for relevant corporate treasury context
    (budget FX rates, scenarios, macro assumptions, EBITDA, liquidity balances,
    debt maturity profile, market benchmarks, and commentary).
    Never fabricates missing values—missing items remain None.
    """
    budget_fx_rates: Dict[str, float] = {}
    fx_scenarios_df: Optional[pd.DataFrame] = None
    debt_profile_df: Optional[pd.DataFrame] = None
    market_benchmarks_df: Optional[pd.DataFrame] = None
    macro_assumptions_rows: List[Dict[str, Any]] = []
    projected_ebitda_zar: Optional[float] = None
    projected_ebitda_fcy: Optional[float] = None

    for sh_name, df_raw in sheets_dict.items():
        if df_raw.empty:
            continue
        sh_scale = _detect_sheet_scale(df_raw)
        n_rows, n_cols = df_raw.shape

        r = 0
        while r < n_rows:
            row_vals = df_raw.iloc[r].tolist()
            first_cell = str(row_vals[0]).strip() if pd.notna(row_vals[0]) else ""
            first_low = first_cell.lower()

            # Scenario sensitivity table
            if first_low == "scenario" and n_cols >= 2:
                headers = [str(v).strip() if pd.notna(v) else f"Col_{i}" for i, v in enumerate(row_vals)]
                scen_rows = []
                r2 = r + 1
                while r2 < n_rows:
                    rv = df_raw.iloc[r2].tolist()
                    if pd.isna(rv[0]) or not str(rv[0]).strip():
                        break
                    scen_rows.append(rv[:len(headers)])
                    r2 += 1
                if scen_rows:
                    fx_scenarios_df = pd.DataFrame(scen_rows, columns=headers).dropna(axis=1, how="all")
                    r = r2
                    continue

            # Debt maturity profile block
            if "debt maturity profile" in first_low:
                debt_rows = []
                r2 = r + 1
                while r2 < n_rows:
                    label = str(df_raw.iloc[r2, 0]).strip() if pd.notna(df_raw.iloc[r2, 0]) else ""
                    val = _clean_numeric(df_raw.iloc[r2, 1]) if n_cols > 1 else None
                    if not label or val is None:
                        break
                    debt_rows.append({"Maturity Bucket": label, "Amount (FCY)": val * sh_scale})
                    r2 += 1
                if debt_rows:
                    debt_profile_df = pd.DataFrame(debt_rows)
                    r = r2
                    continue

            # Commodity / Market Benchmarks table
            if (
                sh_name.lower() in {"market analysis", "benchmarks", "market benchmarks", "commodities"}
                or first_low in {"resource", "commodity", "benchmark", "metal", "product"}
            ) and first_low in {"resource", "commodity", "benchmark", "metal", "product"} and n_cols >= 3:
                headers = [str(v).strip() if pd.notna(v) else f"Col_{i}" for i, v in enumerate(row_vals)]
                bm_rows = []
                r2 = r + 1
                while r2 < n_rows:
                    rv = df_raw.iloc[r2].tolist()
                    if pd.isna(rv[0]) or not str(rv[0]).strip():
                        break
                    bm_rows.append(rv[:len(headers)])
                    r2 += 1
                if bm_rows:
                    market_benchmarks_df = pd.DataFrame(bm_rows, columns=headers).dropna(axis=1, how="all")
                    r = r2
                    continue

            # Key-value assumptions (FX spot/budget, EBITDA, commodity spot, cash budget)
            col1_num = _clean_numeric(row_vals[1]) if n_cols > 1 else None
            col2_empty = (n_cols <= 2) or pd.isna(row_vals[2])
            if first_cell and col1_num is not None and col2_empty and len(first_cell) <= 70:
                pair_name = _infer_pair_from_text(first_cell)
                if pair_name and 1.0 <= col1_num <= 100.0:
                    if pair_name not in budget_fx_rates:
                        budget_fx_rates[pair_name] = round(col1_num, 4)
                    macro_assumptions_rows.append({"Assumption": first_cell, "Value": f"R{col1_num:.4f}"})
                elif "ebitda" in first_low:
                    row_mult = 1_000_000.0 if any(t in first_low for t in ["($m)", "$m", "rm", "millions"]) else sh_scale
                    if "(r" in first_low or "zar" in first_low or "rm" in first_low:
                        projected_ebitda_zar = col1_num * row_mult
                    else:
                        projected_ebitda_fcy = col1_num * row_mult
                elif any(k in first_low for k in ["spot", "price", "outflow", "debt maturity", "starting cash", "operating cash flow"]):
                    if any(t in first_low for t in ["($m)", "$m", "millions"]) or ("cash" in first_low and sh_scale > 1):
                        val_fmt = f"{col1_num:,.1f}M" if sh_scale == 1_000_000.0 and abs(col1_num) < 100_000 else f"{col1_num:,.1f}"
                    else:
                        val_fmt = f"{col1_num:,.2f}" if col1_num % 1 else f"{col1_num:,.0f}"
                    macro_assumptions_rows.append({"Assumption": first_cell, "Value": val_fmt})

            r += 1

    # Fallback budget FX from Base Case scenario row if not in key-value block
    if fx_scenarios_df is not None:
        fx_col = next((c for c in fx_scenarios_df.columns if _infer_pair_from_text(c)), None)
        if fx_col:
            pair_name = _infer_pair_from_text(fx_col)
            if pair_name and pair_name not in budget_fx_rates:
                base_val = _clean_numeric(fx_scenarios_df.iloc[0][fx_col])
                if base_val and 1.0 <= base_val <= 100.0:
                    budget_fx_rates[pair_name] = round(base_val, 4)

    # Extract liquidity balances from selected horizontal sheets/entities
    liq_timeline: Optional[pd.DataFrame] = None
    summary_metrics: Dict[str, Optional[float]] = {
        "opening_cash_fcy": None,
        "closing_cash_fcy": None,
        "undrawn_rcf_fcy": None,
        "rmi_fcy": None,
        "total_available_liquidity_fcy": None,
    }
    if extracted_all is not None and not extracted_all.empty:
        sub = extracted_all.copy()
        if selected_entities:
            sub = sub[sub["entity"].isin(selected_entities)]
        sub["liq_kind"] = sub["description"].apply(_classify_liquidity_row)
        liq_rows = sub[sub["liq_kind"].notna()].copy()
        if not liq_rows.empty:
            liq_rows["amount_fcy"] = liq_rows["raw_amount"] * scale_mult
            piv = (
                liq_rows.pivot_table(
                    index=["entity", "value_date", "period_label"],
                    columns="liq_kind",
                    values="amount_fcy",
                    aggfunc="sum",
                )
                .reset_index()
                .sort_values(["entity", "value_date"])
                .reset_index(drop=True)
            )
            liq_timeline = piv
            first_dt = piv["value_date"].min()
            last_dt = piv["value_date"].max()
            if "opening_cash" in piv.columns:
                summary_metrics["opening_cash_fcy"] = float(piv.loc[piv["value_date"] == first_dt, "opening_cash"].sum())
            if "closing_cash" in piv.columns:
                summary_metrics["closing_cash_fcy"] = float(piv.loc[piv["value_date"] == last_dt, "closing_cash"].sum())
            if "undrawn_rcf" in piv.columns:
                summary_metrics["undrawn_rcf_fcy"] = float(piv.loc[piv["value_date"] == last_dt, "undrawn_rcf"].sum())
            if "rmi" in piv.columns:
                summary_metrics["rmi_fcy"] = float(piv.loc[piv["value_date"] == last_dt, "rmi"].sum())
            if "total_available_liquidity" in piv.columns:
                summary_metrics["total_available_liquidity_fcy"] = float(piv.loc[piv["value_date"] == last_dt, "total_available_liquidity"].sum())

    # Capture long narrative notes present on imported sheets
    commentary_notes: List[str] = []
    for sh_name in selected_sheets:
        df_raw = sheets_dict.get(sh_name)
        if df_raw is None or df_raw.empty:
            continue
        for r_idx in range(len(df_raw)):
            v = df_raw.iloc[r_idx, 0]
            if pd.notna(v):
                s = str(v).strip()
                if len(s) > 90:
                    commentary_notes.append(s)

    return {
        "is_uploaded": True,
        "source_name": source_name,
        "sheets_imported": list(selected_sheets),
        "entities": list(selected_entities),
        "currency": currency,
        "uniform_currency": uniform_currency,
        "scale_mult": scale_mult,
        "budget_fx_rates": budget_fx_rates,
        "fx_scenarios_df": fx_scenarios_df,
        "macro_assumptions_df": pd.DataFrame(macro_assumptions_rows) if macro_assumptions_rows else None,
        "debt_profile_df": debt_profile_df,
        "market_benchmarks_df": market_benchmarks_df,
        "projected_ebitda_zar": projected_ebitda_zar,
        "projected_ebitda_fcy": projected_ebitda_fcy,
        "liquidity_timeline": liq_timeline,
        "opening_cash_fcy": summary_metrics["opening_cash_fcy"],
        "closing_cash_fcy": summary_metrics["closing_cash_fcy"],
        "undrawn_rcf_fcy": summary_metrics["undrawn_rcf_fcy"],
        "rmi_fcy": summary_metrics["rmi_fcy"],
        "total_available_liquidity_fcy": summary_metrics["total_available_liquidity_fcy"],
        "commentary_notes": commentary_notes,
    }


def render_smart_ingestion_panel(
    uploaded_file,
    normalize_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> Tuple[Optional[pd.DataFrame], Optional[str], Optional[Dict[str, Any]]]:
    """
    Smart CSV/Excel ingestion UI.
    Returns (normalized_df, label, workbook_context) when ready to load into session state.
    """
    file_bytes = uploaded_file.getvalue()
    file_sig = f"{uploaded_file.name}_{len(file_bytes)}"

    try:
        sheets = inspect_workbook(file_bytes, uploaded_file.name)
    except Exception as exc:
        st.error(f"Could not open file `{uploaded_file.name}`: {exc}")
        return None, None, None

    if not sheets:
        st.error("The uploaded file appears to be empty.")
        return None, None, None

    default_anchor = (date.today().replace(day=1) + timedelta(days=32)).replace(day=1)
    sheet_scores = {
        name: score_sheet_for_cashflows(df, name, default_anchor)
        for name, df in sheets.items()
    }
    ranked_sheets = sorted(sheet_scores.keys(), key=lambda s: sheet_scores[s][0], reverse=True)
    best_sheet = ranked_sheets[0]
    best_score, best_mode = sheet_scores[best_sheet]

    # Fast-path: single clean vertical table matching standard schema
    if len(sheets) == 1 and best_mode == "vertical" and best_score >= 95:
        df_v, mapping = extract_vertical_table(sheets[best_sheet])
        if mapping["value_date"] and mapping["currency"] and mapping["amount_fcy"]:
            if st.session_state.get("_smart_auto_loaded_sig") != file_sig:
                out = pd.DataFrame({
                    "value_date": pd.to_datetime(df_v[mapping["value_date"]], errors="coerce").dt.date,
                    "currency": df_v[mapping["currency"]].astype(str).str.strip().str.upper(),
                    "amount_fcy": df_v[mapping["amount_fcy"]].apply(_clean_numeric),
                    "entity": df_v[mapping["entity"]].astype(str).str.strip() if mapping["entity"] else uploaded_file.name,
                    "description": df_v[mapping["description"]].astype(str).str.strip() if mapping["description"] else "Uploaded Cash Flow",
                    "certainty": df_v[mapping["certainty"]].astype(str).str.strip() if mapping["certainty"] else "Firm Commitment",
                }).dropna(subset=["value_date", "amount_fcy"])
                try:
                    normalized = normalize_fn(out)
                    unique_ents = sorted(normalized["entity"].dropna().unique().tolist()) or [uploaded_file.name]
                    unique_ccys = sorted(normalized["currency"].dropna().unique().tolist())
                    ctx = extract_workbook_context(
                        sheets_dict=sheets,
                        source_name=uploaded_file.name,
                        selected_sheets=[best_sheet],
                        selected_entities=unique_ents,
                        extracted_all=None,
                        currency=unique_ccys[0] if len(unique_ccys) == 1 else "MULTI",
                        uniform_currency=(len(unique_ccys) == 1),
                        scale_mult=1.0,
                    )
                    st.session_state["_smart_auto_loaded_sig"] = file_sig
                    return normalized, f"Uploaded: {uploaded_file.name}", ctx
                except Exception:
                    pass

    with st.container(border=True):
        st.markdown(f"#### Smart Spreadsheet Ingestion — `{uploaded_file.name}`")
        st.caption(
            "Configure the sheet, entity, currency, and scale below, then click **Apply Extracted Cash Flows to Workbench** "
            "to replace the demo data across all relevant sections. Missing workbook fields display `N/A` (not fabricated)."
        )

        col_mode, col_ccy, col_scale = st.columns([1.4, 0.9, 1.1])
        mode_labels = ["Horizontal Forecast (Weeks / Months / Quarters)", "Vertical Table (Rows of Transactions)"]
        chosen_mode = col_mode.radio(
            "Detected Layout",
            mode_labels,
            index=0 if best_mode == "horizontal_matrix" else 1,
            horizontal=True,
            key=f"ing_mode_{file_sig}",
        )
        default_ccy = col_ccy.selectbox(
            "Exposure Currency",
            ["USD", "EUR", "GBP"],
            index=0,
            key=f"ing_ccy_{file_sig}",
        )

        # --- HORIZONTAL MATRIX MODE ---
        if chosen_mode.startswith("Horizontal"):
            c_sh, c_dt, c_cert = st.columns([1.8, 0.9, 0.9])
            selected_sheets = c_sh.multiselect(
                "Sheet(s) to Import (stack sequential tabs e.g. Q1 + Q2; avoid double-counting stress tabs)",
                options=list(sheets.keys()),
                default=[best_sheet],
                key=f"ing_sheets_{file_sig}",
            )
            anchor_dt = c_dt.date_input(
                "Week 1 / Period 1 Start Date",
                value=default_anchor,
                key=f"ing_anchor_{file_sig}",
            )
            is_forecast_sheet = any(
                k in " ".join(selected_sheets).lower()
                for k in ["forecast", "week", "budget", "projection", "q1", "q2", "q3", "q4"]
            )
            default_certainty = c_cert.selectbox(
                "Default Certainty",
                ["Forecast", "Firm Commitment"],
                index=0 if is_forecast_sheet else 1,
                help="Horizontal liquidity forecasts are usually Forecast unless backed by signed invoices.",
                key=f"ing_cert_{file_sig}",
            )

            if not selected_sheets:
                st.warning("Select at least one sheet to preview cash flows.")
                return None, None, None

            extracted_all = extract_horizontal_matrix(
                sheets, selected_sheets, anchor_dt, include_zeros_for_liquidity=True
            )
            if extracted_all.empty:
                st.warning(
                    "No horizontal time columns (Week 1, Jan, Q1, or dates) were found on the selected sheet(s). "
                    "Try choosing another sheet or switching to Vertical Table mode."
                )
                return None, None, None

            suggested_scale = suggest_scale_label(extracted_all, sheets)
            scale_label = col_scale.selectbox(
                "Number Scale in Sheet",
                list(SCALE_OPTIONS.keys()),
                index=list(SCALE_OPTIONS.keys()).index(suggested_scale),
                key=f"ing_scale_{file_sig}",
            )
            scale_mult = SCALE_OPTIONS[scale_label]

            all_entities = sorted(extracted_all["entity"].unique().tolist())
            c_ent, c_items = st.columns([1.0, 2.0])
            selected_entities = c_ent.multiselect(
                "Entity / Block(s) Detected",
                options=all_entities,
                default=[all_entities[0]] if len(all_entities) > 1 else all_entities,
                help="Stacked tables inside the same sheet are separated automatically.",
                key=f"ing_ent_{file_sig}",
            )

            # Filter line item options strictly to the selected entities
            ent_filtered = extracted_all[extracted_all["entity"].isin(selected_entities)]
            ent_nonzero = ent_filtered[ent_filtered["raw_amount"] != 0.0]
            all_items = ent_nonzero["description"].unique().tolist()
            default_items = ent_nonzero[ent_nonzero["is_default_cashflow"]]["description"].unique().tolist() or all_items

            selected_items = c_items.multiselect(
                "Cash Flow Line Items (Balances & RCF/RMI auto-excluded from hedging)",
                options=all_items,
                default=default_items,
                help="Opening/Closing Cash, Net Cash Flow, RCF, and RMI are excluded from FX hedging to prevent double-counting—but still extracted into Section 3 Liquidity Buffers!",
                key=f"ing_items_{file_sig}",
            )

            filtered = ent_nonzero[ent_nonzero["description"].isin(selected_items)].copy()
            if filtered.empty:
                st.warning("Select at least one entity and one cash flow line item.")
                return None, None, None

            preview_df = pd.DataFrame({
                "value_date": filtered["value_date"],
                "entity": filtered["entity"],
                "description": filtered["description"],
                "currency": default_ccy,
                "certainty": default_certainty,
                "amount_fcy": (filtered["raw_amount"] * scale_mult).round(2),
            }).reset_index(drop=True)

            ctx_preview = extract_workbook_context(
                sheets_dict=sheets,
                source_name=uploaded_file.name,
                selected_sheets=selected_sheets,
                selected_entities=selected_entities,
                extracted_all=extracted_all,
                currency=default_ccy,
                uniform_currency=True,
                scale_mult=scale_mult,
            )

            detected_extras = []
            if ctx_preview["budget_fx_rates"]:
                detected_extras.append(f"Budget FX: {', '.join(f'{k} R{v:.2f}' for k, v in ctx_preview['budget_fx_rates'].items())}")
            if ctx_preview["opening_cash_fcy"] is not None or ctx_preview["undrawn_rcf_fcy"] is not None:
                detected_extras.append("Liquidity Balances / RCF / RMI")
            if ctx_preview["debt_profile_df"] is not None:
                detected_extras.append("Debt Maturity Profile")
            if ctx_preview["fx_scenarios_df"] is not None:
                detected_extras.append("FX/Commodity Scenarios")
            if ctx_preview["market_benchmarks_df"] is not None:
                detected_extras.append("Market Benchmarks")
            if ctx_preview["projected_ebitda_zar"] is not None or ctx_preview["projected_ebitda_fcy"] is not None:
                detected_extras.append("EBITDA")
            extras_txt = " • ".join(detected_extras) if detected_extras else "None (supplementary fields will display N/A)"

            st.caption(
                f"Preview: **{len(preview_df)}** cash flows | "
                f"Net {default_ccy}: **{preview_df['amount_fcy'].sum():,.0f}** | "
                f"Extra Context Found: **{extras_txt}**"
            )
            st.dataframe(preview_df.head(8), width="stretch", hide_index=True)

            if st.button("Apply Extracted Cash Flows to Workbench", type="primary", key=f"ing_apply_h_{file_sig}"):
                try:
                    normalized = normalize_fn(preview_df)
                    label = f"{uploaded_file.name} ({', '.join(selected_sheets)} | {', '.join(selected_entities)})"
                    return normalized, label, ctx_preview
                except Exception as exc:
                    st.error(f"Normalization error: {exc}")
                    return None, None, None

        # --- VERTICAL TABLE MODE ---
        else:
            scale_label = col_scale.selectbox(
                "Number Scale in Sheet",
                list(SCALE_OPTIONS.keys()),
                index=0,
                key=f"ing_vscale_{file_sig}",
            )
            scale_mult = SCALE_OPTIONS[scale_label]

            selected_sheet = st.selectbox(
                "Sheet to Import",
                options=list(sheets.keys()),
                index=list(sheets.keys()).index(best_sheet),
                key=f"ing_vsheet_{file_sig}",
            )
            df_v, mapping = extract_vertical_table(sheets[selected_sheet])
            cols = list(df_v.columns)
            if not cols:
                st.warning("No table columns detected on this sheet.")
                return None, None, None

            def _idx(options: List[str], guess: Optional[str], default: int = 0) -> int:
                return options.index(guess) if guess in options else default

            m1, m2, m3 = st.columns(3)
            date_col = m1.selectbox("Date Column*", cols, index=_idx(cols, mapping["value_date"], 0), key=f"ing_vd_{file_sig}")
            amt_col = m2.selectbox("Amount Column*", cols, index=_idx(cols, mapping["amount_fcy"], min(1, len(cols) - 1)), key=f"ing_va_{file_sig}")
            ccy_opts = ["(Use Exposure Currency Above)"] + cols
            ccy_col = m3.selectbox("Currency Column", ccy_opts, index=_idx(ccy_opts, mapping["currency"], 0), key=f"ing_vc_{file_sig}")

            o1, o2, o3 = st.columns(3)
            opt_cols = ["(None)"] + cols
            ent_col = o1.selectbox("Entity Column (Optional)", opt_cols, index=_idx(opt_cols, mapping["entity"], 0), key=f"ing_ve_{file_sig}")
            desc_col = o2.selectbox("Description Column (Optional)", opt_cols, index=_idx(opt_cols, mapping["description"], 0), key=f"ing_vdesc_{file_sig}")
            cert_col = o3.selectbox("Certainty Column (Optional)", opt_cols, index=_idx(opt_cols, mapping["certainty"], 0), key=f"ing_vcert_{file_sig}")

            preview_df = pd.DataFrame({
                "value_date": pd.to_datetime(df_v[date_col], errors="coerce").dt.date,
                "entity": df_v[ent_col].astype(str).str.strip() if ent_col != "(None)" else selected_sheet,
                "description": df_v[desc_col].astype(str).str.strip() if desc_col != "(None)" else "Uploaded Cash Flow",
                "currency": df_v[ccy_col].astype(str).str.strip().str.upper() if ccy_col != "(Use Exposure Currency Above)" else default_ccy,
                "certainty": df_v[cert_col].astype(str).str.strip() if cert_col != "(None)" else "Forecast",
                "amount_fcy": df_v[amt_col].apply(_clean_numeric),
            }).dropna(subset=["value_date", "amount_fcy"])
            preview_df["amount_fcy"] = (preview_df["amount_fcy"] * scale_mult).round(2)
            preview_df = preview_df[preview_df["amount_fcy"] != 0.0].reset_index(drop=True)

            if preview_df.empty:
                st.warning("No valid date + numeric rows matched with those columns. Adjust the column dropdowns above.")
                return None, None, None

            st.caption(f"Preview: **{len(preview_df)}** valid cash flow rows mapped.")
            st.dataframe(preview_df.head(8), width="stretch", hide_index=True)

            if st.button("Apply Mapped Cash Flows to Workbench", type="primary", key=f"ing_apply_v_{file_sig}"):
                try:
                    normalized = normalize_fn(preview_df)
                    unique_ents = sorted(normalized["entity"].dropna().unique().tolist()) or [selected_sheet]
                    unique_ccys = sorted(normalized["currency"].dropna().unique().tolist())
                    ctx_v = extract_workbook_context(
                        sheets_dict=sheets,
                        source_name=uploaded_file.name,
                        selected_sheets=[selected_sheet],
                        selected_entities=unique_ents,
                        extracted_all=None,
                        currency=unique_ccys[0] if len(unique_ccys) == 1 else "MULTI",
                        uniform_currency=(ccy_col == "(Use Exposure Currency Above)"),
                        scale_mult=scale_mult,
                    )
                    return normalized, f"{uploaded_file.name} ({selected_sheet})", ctx_v
                except Exception as exc:
                    st.error(f"Normalization error: {exc}")
                    return None, None, None

    return None, None, None
