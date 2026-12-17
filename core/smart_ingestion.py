import csv
import io
import re
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional, Tuple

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
                for c_idx, (dt, p_label) in time_cols.items():
                    num = _clean_numeric(df_raw.iloc[r_idx, c_idx])
                    if num is not None and num != 0.0:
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

    cf_only = extracted_df[extracted_df["is_default_cashflow"]] if "is_default_cashflow" in extracted_df else extracted_df
    median_abs = float(cf_only["raw_amount"].abs().median()) if not cf_only.empty else 0.0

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


def render_smart_ingestion_panel(
    uploaded_file,
    normalize_fn: Callable[[pd.DataFrame], pd.DataFrame],
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Smart CSV/Excel ingestion UI.
    - Immediately returns normalized DataFrame if the file already matches standard vertical schema.
    - Otherwise renders an interactive sheet/entity/line-item/column mapper and returns
      (normalized_df, label) when the user clicks 'Apply to Workbench'.
    """
    file_bytes = uploaded_file.getvalue()
    file_sig = f"{uploaded_file.name}_{len(file_bytes)}"

    try:
        sheets = inspect_workbook(file_bytes, uploaded_file.name)
    except Exception as exc:
        st.error(f"Could not open file `{uploaded_file.name}`: {exc}")
        return None, None

    if not sheets:
        st.error("The uploaded file appears to be empty.")
        return None, None

    default_anchor = date.today().replace(day=1) + timedelta(days=32)
    default_anchor = default_anchor.replace(day=1)

    sheet_scores = {
        name: score_sheet_for_cashflows(df, name, default_anchor)
        for name, df in sheets.items()
    }
    ranked_sheets = sorted(sheet_scores.keys(), key=lambda s: sheet_scores[s][0], reverse=True)
    best_sheet = ranked_sheets[0]
    best_score, best_mode = sheet_scores[best_sheet]

    # Fast-path: single clean vertical table with all 3 required columns already matched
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
                    st.session_state["_smart_auto_loaded_sig"] = file_sig
                    return normalized, f"Uploaded: {uploaded_file.name}"
                except Exception:
                    pass  # Fall through to interactive mapper if normalization rejects values

    # Interactive Smart Ingestion Mapper
    with st.container(border=True):
        st.markdown(f"#### Smart Spreadsheet Ingestion — `{uploaded_file.name}`")
        st.caption(
            "Non-standard layout detected. Confirm the sheet, layout, currency, and scale below "
            "to convert this workbook cleanly into the FX workbench."
        )

        col_mode, col_ccy, col_scale = st.columns([1.4, 1.0, 1.2])
        mode_labels = ["Horizontal Forecast (Weeks / Months / Quarters)", "Vertical Table (Rows of Transactions)"]
        default_mode_idx = 0 if best_mode == "horizontal_matrix" else 1
        chosen_mode = col_mode.radio(
            "Detected Layout",
            mode_labels,
            index=default_mode_idx,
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
            c_sh, c_dt = st.columns([2.2, 1.0])
            selected_sheets = c_sh.multiselect(
                "Sheet(s) to Import (select multiple to stack e.g. Q1 + Q2)",
                options=list(sheets.keys()),
                default=[best_sheet],
                key=f"ing_sheets_{file_sig}",
            )
            anchor_dt = c_dt.date_input(
                "Week 1 / Period 1 Start Date",
                value=default_anchor,
                key=f"ing_anchor_{file_sig}",
            )

            if not selected_sheets:
                st.warning("Select at least one sheet to preview cash flows.")
                return None, None

            extracted = extract_horizontal_matrix(sheets, selected_sheets, anchor_dt)
            if extracted.empty:
                st.warning(
                    "No horizontal time columns (Week 1, Jan, Q1, or dates) were found on the selected sheet(s). "
                    "Try choosing another sheet or switching to Vertical Table mode."
                )
                return None, None

            suggested_scale = suggest_scale_label(extracted, sheets)
            scale_label = col_scale.selectbox(
                "Number Scale in Sheet",
                list(SCALE_OPTIONS.keys()),
                index=list(SCALE_OPTIONS.keys()).index(suggested_scale),
                key=f"ing_scale_{file_sig}",
            )
            scale_mult = SCALE_OPTIONS[scale_label]

            all_entities = sorted(extracted["entity"].unique().tolist())
            all_items = extracted["description"].unique().tolist()
            default_items = extracted[extracted["is_default_cashflow"]]["description"].unique().tolist() or all_items

            c_ent, c_items = st.columns([1.1, 2.0])
            selected_entities = c_ent.multiselect(
                "Entity / Block(s) Detected",
                options=all_entities,
                default=[all_entities[0]] if len(all_entities) > 1 else all_entities,
                help="Stacked tables inside the same sheet are separated automatically.",
                key=f"ing_ent_{file_sig}",
            )
            selected_items = c_items.multiselect(
                "Cash Flow Line Items (Balances & RCF/RMI auto-excluded)",
                options=all_items,
                default=default_items,
                help="Opening/Closing Cash, Net Cash Flow, RCF, and RMI are excluded by default to avoid double-counting.",
                key=f"ing_items_{file_sig}",
            )

            filtered = extracted[
                extracted["entity"].isin(selected_entities)
                & extracted["description"].isin(selected_items)
            ].copy()

            if filtered.empty:
                st.warning("Select at least one entity and one cash flow line item.")
                return None, None

            preview_df = pd.DataFrame({
                "value_date": filtered["value_date"],
                "entity": filtered["entity"],
                "description": filtered["description"],
                "currency": default_ccy,
                "certainty": "Firm Commitment",
                "amount_fcy": (filtered["raw_amount"] * scale_mult).round(2),
            }).reset_index(drop=True)

            st.caption(
                f"Preview: **{len(preview_df)}** cash flows extracted | "
                f"Net {default_ccy}: **{preview_df['amount_fcy'].sum():,.0f}** "
                f"(Inflows: {preview_df.loc[preview_df['amount_fcy'] > 0, 'amount_fcy'].sum():,.0f} | "
                f"Outflows: {preview_df.loc[preview_df['amount_fcy'] < 0, 'amount_fcy'].sum():,.0f})"
            )
            st.dataframe(preview_df.head(8), use_container_width=True, hide_index=True)

            if st.button("Apply Extracted Cash Flows to Workbench", type="primary", key=f"ing_apply_h_{file_sig}"):
                try:
                    normalized = normalize_fn(preview_df)
                    label = f"{uploaded_file.name} ({', '.join(selected_sheets)} | {', '.join(selected_entities)})"
                    return normalized, label
                except Exception as exc:
                    st.error(f"Normalization error: {exc}")
                    return None, None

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
                return None, None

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
                "certainty": df_v[cert_col].astype(str).str.strip() if cert_col != "(None)" else "Firm Commitment",
                "amount_fcy": df_v[amt_col].apply(_clean_numeric),
            }).dropna(subset=["value_date", "amount_fcy"])
            preview_df["amount_fcy"] = (preview_df["amount_fcy"] * scale_mult).round(2)
            preview_df = preview_df[preview_df["amount_fcy"] != 0.0].reset_index(drop=True)

            if preview_df.empty:
                st.warning("No valid date + numeric rows matched with those columns. Adjust the column dropdowns above.")
                return None, None

            st.caption(f"Preview: **{len(preview_df)}** valid cash flow rows mapped.")
            st.dataframe(preview_df.head(8), use_container_width=True, hide_index=True)

            if st.button("Apply Mapped Cash Flows to Workbench", type="primary", key=f"ing_apply_v_{file_sig}"):
                try:
                    normalized = normalize_fn(preview_df)
                    return normalized, f"{uploaded_file.name} ({selected_sheet})"
                except Exception as exc:
                    st.error(f"Normalization error: {exc}")
                    return None, None

    return None, None
