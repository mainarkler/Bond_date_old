"""Streamlit-independent VM, gold VaR, XAUUSD news and report generation."""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.stats import norm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from xml.sax.saxutils import escape
from reportlab.platypus import Image as PdfImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path

from news.fetcher import fetch_tradingview_news
from services.vm_api_service import get_vm_quote


def get_usd_rub_cb_today() -> dict:
    response = requests.get("https://www.cbr.ru/scripts/XML_daily.asp", timeout=15)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    for valute in root.findall("Valute"):
        if valute.findtext("CharCode") == "USD":
            value = Decimal(valute.findtext("Value", "0").replace(",", "."))
            nominal = Decimal(valute.findtext("Nominal", "1"))
            rate = (value / nominal).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return {"date": root.attrib.get("Date"), "usd_rub": float(rate)}
    raise RuntimeError("Не удалось получить курс USD/RUB с ЦБ.")


def _close_series(frame: pd.DataFrame) -> pd.Series:
    if frame is None or frame.empty or "Close" not in frame.columns:
        return pd.Series(dtype=float)
    values = frame["Close"]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    return pd.to_numeric(values, errors="coerce").dropna()


def fetch_gold_series() -> tuple[pd.Series, pd.Series]:
    daily = pd.DataFrame()
    intraday = pd.DataFrame()
    for symbol in ("GC=F", "XAUUSD=X"):
        try:
            daily = yf.download(symbol, period="6mo", interval="1d", progress=False, auto_adjust=False)
            if daily is not None and not daily.empty:
                break
        except Exception:
            pass
    for symbol in ("GC=F", "XAUUSD=X"):
        try:
            intraday = yf.download(symbol, period="1d", interval="5m", progress=False, auto_adjust=False)
            if intraday is not None and not intraday.empty:
                break
        except Exception:
            pass
    daily_close = _close_series(daily) / 31.1034768
    intraday_close = _close_series(intraday) / 31.1034768
    if not intraday_close.empty:
        idx = pd.DatetimeIndex(pd.to_datetime(intraday_close.index))
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        intraday_close.index = idx.tz_convert("America/New_York")
        intraday_close = intraday_close[~intraday_close.index.duplicated(keep="last")].sort_index()
        last_date = intraday_close.index.max().date()
        intraday_close = intraday_close[intraday_close.index.date == last_date].resample("15min").mean().interpolate(limit=2).dropna()
    return daily_close, intraday_close


def calculate_var_results(returns, confidence: float = 0.95, horizons=(1, 5, 10)) -> dict:
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    z_score = float(norm.ppf(confidence))
    if values.size == 0:
        return {"confidence_level": confidence, "T": z_score, "Q": None, "K_values": list(horizons), "VAR_results": {}, "observations": 0}
    sigma = float(np.std(values))
    mean = float(np.mean(values))
    results = {int(k): float((-sigma * np.sqrt(k) * z_score + mean * k) * 100) for k in horizons}
    return {"confidence_level": confidence, "T": z_score, "Q": sigma, "K_values": list(horizons), "VAR_results": results, "observations": int(values.size)}


def _news_items() -> tuple[list[dict], str | None]:
    try:
        items = asyncio.run(fetch_tradingview_news("OANDA:XAUUSD", limit=50))
        prepared = []
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)
        for item in items:
            published = item.published_at
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            if published < cutoff.to_pydatetime():
                continue
            prepared.append({"title": item.title, "url": item.url, "published_at": published.isoformat(), "source": item.source or "TradingView"})
        if prepared:
            return prepared, None
    except Exception as exc:
        tradingview_error = str(exc)
    else:
        tradingview_error = "TradingView не вернул свежие новости."
    try:
        response = requests.get("https://news.google.com/rss/search", params={"q":"XAUUSD OR Gold spot OR Gold price","hl":"en-US","gl":"US","ceid":"US:en"}, headers={"User-Agent":"Mozilla/5.0"}, timeout=15)
        response.raise_for_status()
        root = ET.fromstring(response.text)
        cutoff = datetime.now(timezone.utc) - pd.Timedelta(days=1)
        fallback = []
        for node in root.findall(".//item"):
            title = (node.findtext("title") or "").strip()
            url = (node.findtext("link") or "").strip()
            published_raw = (node.findtext("pubDate") or "").strip()
            if not title or not url: continue
            try:
                published = parsedate_to_datetime(published_raw)
                if published.tzinfo is None: published = published.replace(tzinfo=timezone.utc)
                published = published.astimezone(timezone.utc)
            except Exception:
                continue
            if published >= cutoff: fallback.append({"title":title,"url":url,"published_at":published.isoformat(),"source":"Google News"})
        return fallback, tradingview_error if not fallback else None
    except Exception as exc:
        return [], f"{tradingview_error}; Google News: {exc}"


def _translate_ru(value: str) -> str:
    try:
        response = requests.get("https://translate.googleapis.com/translate_a/single", params={"client":"gtx","sl":"auto","tl":"ru","dt":"t","q":value}, timeout=4)
        response.raise_for_status()
        payload = response.json()
        translated = "".join(str(part[0]) for part in (payload[0] or []) if part and part[0]).strip()
        return translated or value
    except Exception:
        return value


def _important_news(items: list[dict], limit: int = 8) -> list[dict]:
    terms = {"fed":7,"fomc":7,"rate":6,"powell":6,"cpi":7,"inflation":6,"pce":7,"nfp":7,"payroll":6,"treasury":5,"yield":6,"dollar":5,"dxy":5,"geopolit":7,"war":6,"sanction":5,"tariff":5,"gold":3,"xauusd":4}
    ranked = []
    for item in items:
        title = str(item.get("title","")).strip()
        score = sum(weight for term,weight in terms.items() if term in title.lower())
        if score >= 4: ranked.append({**item,"importance":score})
    ranked.sort(key=lambda row:(row["importance"],row.get("published_at","")),reverse=True)
    selected, seen = [], []
    for item in ranked:
        tokens=set(re.findall(r"[a-z0-9]{4,}",item["title"].lower()))
        if any(len(tokens & prev)>=3 for prev in seen): continue
        selected.append(item); seen.append(tokens)
        if len(selected)>=limit: break
    with ThreadPoolExecutor(max_workers=5) as pool:
        translations = list(pool.map(_translate_ru, [item["title"] for item in selected]))
    for item, translated in zip(selected, translations): item["title_ru"] = translated
    return selected

def _chart_png(series: pd.Series, title: str, intraday: bool = False) -> bytes | None:
    if series.empty:
        return None
    fig, ax = plt.subplots(figsize=(9,3.8))
    ax.plot(series.index, series.values, linewidth=1.8)
    ax.set_title(title)
    ax.set_ylabel("USD per gram")
    ax.grid(alpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if intraday else "%d.%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    output=BytesIO(); fig.savefig(output,format="png",dpi=140,bbox_inches="tight"); plt.close(fig)
    return output.getvalue()


def _build_pdf(report: dict, var_table: pd.DataFrame, news: list[dict], daily_png: bytes | None, intraday_png: bytes | None) -> bytes:
    output=BytesIO()
    doc=SimpleDocTemplate(output,pagesize=A4,rightMargin=14*mm,leftMargin=14*mm,topMargin=14*mm,bottomMargin=14*mm)
    styles=getSampleStyleSheet()
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font_name = "Helvetica"
    if font_path.exists():
        if "BondDateDejaVu" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("BondDateDejaVu", str(font_path)))
        font_name = "BondDateDejaVu"
    for style in styles.byName.values():
        style.fontName = font_name
    story=[Paragraph("Отчёт по вариационной марже (VM)",styles["Title"]),Spacer(1,6*mm)]
    fields=[
        ["Показатель","Значение"],
        ["Инструмент",f"{report['trade_name']} / {report['secid']}"],
        ["Дата котировки",str(report.get("trade_date") or "н/д")],
        ["BID",f"{report['bid']:,.2f}"],["PREVPRICE",f"{report['previous_price']:,.2f}"],
        ["VM на контракт, ₽",f"{report['variation_margin_per_contract_rub']:,.2f}"],
        ["Количество",str(report["quantity"])],
        ["VM позиции, ₽",f"{report['position_variation_margin_rub']:,.2f}"],
        ["USD/RUB",f"{report['usd_rub']:,.2f} ({report['usd_rub_date']})"],
        ["Сумма ограничения, ₽",f"{report['limit_sum']:,.2f}"],
    ]
    table=Table(fields,colWidths=[65*mm,105*mm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#223344")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#c8d0d8")),("PADDING",(0,0),(-1,-1),6),("FONTNAME",(0,0),(-1,-1),font_name)]))
    story.extend([table,Spacer(1,5*mm),Paragraph("Value at Risk (VaR)",styles["Heading2"])])
    if not var_table.empty:
        story.append(Table([list(var_table.columns)]+var_table.values.tolist(),colWidths=[45*mm,45*mm],style=TableStyle([("FONTNAME",(0,0),(-1,-1),font_name)])))
    else:
        story.append(Paragraph("Недостаточно дневной истории золота для расчёта VaR.",styles["BodyText"]))
    for label,png in [("Gold Daily Close (6M)",daily_png),("Gold Intraday (1D)",intraday_png)]:
        if png:
            story.extend([Spacer(1,4*mm),Paragraph(label,styles["Heading2"]),PdfImage(BytesIO(png),width=165*mm,height=65*mm)])
    story.extend([Spacer(1,4*mm),Paragraph("Важные новости XAUUSD",styles["Heading2"])])
    for item in news:
        published = escape(str(item.get("published_at", "")))
        source = escape(str(item.get("source", "")))
        title = escape(str(item.get("title_ru") or item.get("title", "")))
        url = escape(str(item.get("url", "")))
        story.append(Paragraph(f"<b>{published} · {source}</b><br/>{title}<br/><link href='{url}'>Оригинал</link>",styles["BodyText"]))
        story.append(Spacer(1,2*mm))
    doc.build(story)
    return output.getvalue()


def build_vm_report(trade_name: str, quantity: int) -> dict:
    quote=get_vm_quote(trade_name,quantity)
    fx=get_usd_rub_cb_today()
    limit_sum=(0.05*quote["bid"]*quantity*fx["usd_rub"])+max(0,quote["position_variation_margin_rub"])
    daily,intraday=fetch_gold_series()
    returns=daily.pct_change().dropna().to_numpy() if not daily.empty else []
    var=calculate_var_results(returns)
    raw_news,news_error=_news_items()
    news=_important_news(raw_news)
    report={
        **quote,"usd_rub":fx["usd_rub"],"usd_rub_date":fx["date"],"limit_sum":limit_sum,
        "var":var,"xauusd_news":news,"xauusd_news_error":news_error,
        "vm_source":"MOEX ISS","var_source":"Yahoo Finance",
    }
    daily_png=_chart_png(daily,"Gold Daily Close (6M) - per gram") 
    intraday_png=_chart_png(intraday,"Gold Intraday (1D) - per gram",True)
    var_table=pd.DataFrame([{"Дни":k,"VaR, %":v} for k,v in var["VAR_results"].items()])
    pdf=_build_pdf(report,var_table,news,daily_png,intraday_png)
    row={key:value for key,value in report.items() if key not in {"var","xauusd_news"}}
    excel=BytesIO()
    with pd.ExcelWriter(excel,engine="openpyxl") as writer:
        pd.DataFrame([row]).to_excel(writer,index=False,sheet_name="VM")
        var_table.to_excel(writer,index=False,sheet_name="VaR")
        pd.DataFrame(news).to_excel(writer,index=False,sheet_name="XAUUSD news")
    report.update({
        "items":[row],"count":1,"var_table":var_table.to_dict("records"),
        "report_pdf_base64":base64.b64encode(pdf).decode("ascii"),
        "excel_base64":base64.b64encode(excel.getvalue()).decode("ascii"),
        "csv_base64":base64.b64encode(pd.DataFrame([row]).to_csv(index=False).encode("utf-8-sig")).decode("ascii"),
        "daily_chart_base64":base64.b64encode(daily_png).decode("ascii") if daily_png else None,
        "intraday_chart_base64":base64.b64encode(intraday_png).decode("ascii") if intraday_png else None,
    })
    return report
