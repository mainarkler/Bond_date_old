"""REPO pre-trade bond screening and cutoff-window report generation."""
from __future__ import annotations

from datetime import date, timedelta
from io import BytesIO

import pandas as pd
from openpyxl.styles import PatternFill

from services.bond_analytics import (
    fetch_isins,
    fetch_portfolio_p_issuer_map,
    isin_checksum_valid,
    isin_format_valid,
)


KEY_DATES = ["Дата погашения", "Дата оферты Put", "Дата оферты Call", "Дата фиксации купона", "Дата купона"]


def build_repo_report(
    isins: list[str],
    *,
    overnight: bool = False,
    extra_days: int = 2,
    only_orange: bool = False,
) -> dict:
    normalized = list(dict.fromkeys(str(value).strip().upper() for value in isins if str(value).strip()))
    invalid_format = [value for value in normalized if not isin_format_valid(value)]
    invalid_checksum = [value for value in normalized if isin_format_valid(value) and not isin_checksum_valid(value)]
    valid = [value for value in normalized if value not in invalid_format and value not in invalid_checksum]
    if not valid:
        raise ValueError("Нет валидных ISIN для обработки.")

    rows = fetch_isins(valid, show_progress=False)
    frame = pd.DataFrame(rows)
    issuer_map = fetch_portfolio_p_issuer_map()
    if "Код эмитента" in frame.columns and issuer_map:
        frame["Эмитент"] = frame["Код эмитента"].astype(str).map(issuer_map).fillna("")
        cols = frame.columns.tolist()
        if "Эмитент" in cols:
            cols.remove("Эмитент")
            idx = cols.index("Код эмитента") if "Код эмитента" in cols else len(cols)-1
            cols.insert(idx+1, "Эмитент")
            frame = frame[cols]

    days_threshold = 2 if overnight else 1 + max(2, min(int(extra_days), 366))
    threshold_date = date.today() + timedelta(days=days_threshold)
    mask = pd.Series(False, index=frame.index)
    for column in KEY_DATES:
        if column in frame.columns:
            values = pd.to_datetime(frame[column], errors="coerce").dt.date
            mask = mask | values.le(threshold_date)
    danger_count = int(mask.sum())
    display = frame[mask].copy() if only_orange else frame.copy()

    excel = BytesIO()
    with pd.ExcelWriter(excel, engine="openpyxl") as writer:
        display.to_excel(writer, index=False, sheet_name="Данные")
        sheet = writer.sheets["Данные"]
        orange_fill = PatternFill(fill_type="solid", fgColor="FFFFC000")
        date_columns = {column: index + 1 for index, column in enumerate(display.columns) if column in KEY_DATES}
        for row_number in range(2, sheet.max_row + 1):
            for column_name, column_number in date_columns.items():
                cell = sheet.cell(row=row_number, column=column_number)
                parsed = pd.to_datetime(cell.value, errors="coerce")
                if pd.notna(parsed) and parsed.date() <= threshold_date:
                    cell.fill = orange_fill
    safe = display.astype(object).where(pd.notna(display), None) if not display.empty else display
    return {
        "items": safe.to_dict("records"),
        "count": len(display),
        "all_count": len(frame),
        "danger_count": danger_count,
        "threshold_date": threshold_date.isoformat(),
        "days_threshold": days_threshold,
        "overnight": bool(overnight),
        "only_orange": bool(only_orange),
        "invalid_format": invalid_format,
        "invalid_checksum": invalid_checksum,
        "excel_base64": __import__("base64").b64encode(excel.getvalue()).decode("ascii"),
        "csv_base64": __import__("base64").b64encode(display.to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
    }


def read_repo_upload(data: bytes, filename: str) -> list[str]:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "csv":
        frame = pd.read_csv(BytesIO(data), dtype=str, sep=None, engine="python")
    elif suffix in {"xlsx", "xls"}:
        frame = pd.read_excel(BytesIO(data), dtype=str)
    else:
        raise ValueError("Поддерживаются только файлы CSV, XLSX и XLS.")
    frame.columns = [str(column).strip().upper() for column in frame.columns]
    if "ISIN" not in frame.columns:
        candidates = []
        for column in frame.columns:
            try:
                if frame[column].dropna().astype(str).str.match(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$").any():
                    candidates.append(column)
            except Exception:
                continue
        if len(candidates) != 1:
            raise ValueError("В файле должна быть колонка ISIN или одна однозначно определяемая колонка с ISIN.")
        frame = frame.rename(columns={candidates[0]: "ISIN"})
    return [str(value).strip().upper() for value in frame["ISIN"].dropna().unique().tolist() if str(value).strip()]
