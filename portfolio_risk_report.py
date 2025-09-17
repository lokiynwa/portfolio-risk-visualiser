# portfolio_risk_report.py
# Single-file Portfolio Risk Visualiser -> PDF
# Dependencies: requests, yfinance, numpy, fpdf

import math
import json
import datetime as dt
from typing import List, Dict, Tuple
import requests
import numpy as np
import yfinance as yf
from fpdf import FPDF

# ========= USER CONFIG (edit this) =========
ASSETS = [
    {"symbol": "BTC",  "type": "crypto", "weight": 0.50},
    {"symbol": "AAPL", "type": "stock",  "weight": 0.50},
]
DAYS = 180            # lookback window (calendar days)
RF_ANNUAL = 0.02      # risk-free annual rate (e.g., 0.02 = 2%)
PDF_NAME = "Portfolio_Risk_Report.pdf"
TITLE = "Portfolio Risk Report"
# ==========================================

# Minimal symbol->CoinGecko id map; we'll auto-resolve if missing
COINGECKO_IDS = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "ADA": "cardano",
}

def assert_inputs(assets: List[Dict]):
    if not assets:
        raise ValueError("ASSETS cannot be empty.")
    wsum = sum(float(a.get("weight", 0)) for a in assets)
    if abs(wsum - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0 (got {wsum:.4f}).")
    for a in assets:
        if a.get("type") not in ("crypto", "stock"):
            raise ValueError(f"Unknown asset type: {a.get('type')}")
        if not a.get("symbol"):
            raise ValueError("Each asset needs a 'symbol'.")

def to_iso(d: dt.date) -> str:
    return d.strftime("%Y-%m-%d")

def coingecko_lookup_id(symbol: str) -> str:
    sym = symbol.upper()
    if sym in COINGECKO_IDS:
        return COINGECKO_IDS[sym]
    # fallback: try CoinGecko search
    r = requests.get("https://api.coingecko.com/api/v3/search", params={"query": sym}, timeout=20)
    r.raise_for_status()
    data = r.json()
    # choose the first exact symbol match (case-insensitive), else first coin hit
    for c in data.get("coins", []):
        if c.get("symbol", "").upper() == sym:
            return c.get("id")
    if data.get("coins"):
        return data["coins"][0]["id"]
    raise ValueError(f"Could not resolve CoinGecko id for symbol {symbol}")

def fetch_crypto_daily_usd(symbol: str, days: int) -> List[Dict]:
    cid = coingecko_lookup_id(symbol)
    url = f"https://api.coingecko.com/api/v3/coins/{cid}/market_chart"
    r = requests.get(url, params={"vs_currency": "usd", "days": days, "interval": "daily"}, timeout=30)
    r.raise_for_status()
    data = r.json()
    # data["prices"] = [[ms, price], ...]
    out = []
    for ms, price in data.get("prices", []):
        date = dt.datetime.utcfromtimestamp(ms / 1000).date()
        out.append({"date": to_iso(date), "close": float(price)})
    return out

def fetch_stock_daily_usd(symbol: str, days: int) -> List[Dict]:
    end = dt.datetime.utcnow().date()
    start = end - dt.timedelta(days=days + 10)  # pad for holidays
    hist = yf.download(symbol, start=to_iso(start), end=to_iso(end), interval="1d", progress=False, auto_adjust=True)
    if hist is None or hist.empty:
        raise ValueError(f"No data returned for stock {symbol}")
    out = []
    for idx, row in hist.iterrows():
        # idx might be Timestamp with tz; convert to date
        date = idx.date() if hasattr(idx, "date") else dt.datetime.strptime(str(idx), "%Y-%m-%d").date()
        if "Close" in row:
            price = float(row["Close"])
        else:
            # yfinance sometimes uses 'Adj Close' with auto_adjust
            price = float(row.get("Adj Close", np.nan))
        if np.isfinite(price):
            out.append({"date": to_iso(date), "close": price})
    # sort & dedup by date
    out.sort(key=lambda x: x["date"])
    # thin to last N days if needed (yfinance only returns trading days)
    return out[-min(len(out), days):]

def align_series(series_map: Dict[str, List[Dict]]) -> Tuple[List[str], Dict[str, List[float]]]:
    # series_map: key -> [{"date": "YYYY-MM-DD", "close": float}, ...]
    date_sets = [set(p["date"] for p in arr) for arr in series_map.values()]
    common = sorted(list(set.intersection(*date_sets)))
    if len(common) < 5:
        raise ValueError("Insufficient overlapping days across assets.")
    aligned = {}
    for key, arr in series_map.items():
        close_by_date = {p["date"]: p["close"] for p in arr}
        aligned[key] = [float(close_by_date[d]) for d in common]
    return common, aligned

def normalise_to_base(series: List[float], base: float = 100.0) -> List[float]:
    first = series[0]
    return [base * (v / first) for v in series]

def equity_curve(aligned: Dict[str, List[float]], assets: List[Dict]) -> List[float]:
    keys = list(aligned.keys())
    # map asset order to keys: type:symbol
    key_for = lambda a: f"{a['type']}:{a['symbol'].upper()}"
    base = {k: normalise_to_base(aligned[k]) for k in keys}
    length = len(next(iter(base.values())))
    equity = []
    for i in range(length):
        v = 0.0
        for a in assets:
            k = key_for(a)
            v += float(a["weight"]) * base[k][i]
        equity.append(v)
    return equity

def pct_returns(series: List[float]) -> List[float]:
    rets = [None]
    for i in range(1, len(series)):
        prev, cur = series[i-1], series[i]
        rets.append((cur / prev) - 1.0)
    return rets

def stats_from_equity(equity: List[float], rf_annual: float = 0.0) -> Dict:
    rets = [r for r in pct_returns(equity)[1:] if r is not None and np.isfinite(r)]
    if len(rets) < 2:
        return {"cagr": None, "ann_vol": None, "sharpe": None, "max_drawdown": None}
    # annualisation (use 252 trading days since intersection with stocks excludes weekends)
    N = len(rets)
    avg = float(np.mean(rets))
    sd = float(np.std(rets, ddof=1)) if N > 1 else 0.0
    rf_daily = rf_annual / 252.0
    sharpe = None if sd == 0 else ((avg - rf_daily) / sd) * math.sqrt(252.0)
    ann_vol = sd * math.sqrt(252.0)
    # CAGR from equity (using trading-day approximation)
    years = N / 252.0
    cagr = (equity[-1] / equity[0]) ** (1.0 / years) - 1.0 if years > 0 else None
    # Max drawdown
    peak = equity[0]
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (v - peak) / peak
        if dd < max_dd:
            max_dd = dd
    return {
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": abs(max_dd)
    }

def generate_pdf(dates: List[str],
                 equity: List[float],
                 metrics: Dict,
                 assets: List[Dict],
                 pdf_name: str = PDF_NAME,
                 title: str = TITLE):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    # Header
    pdf.set_font("Times", "B", 18)
    pdf.cell(0, 10, title, ln=True, align="C")

    # Subheader
    pdf.set_font("Times", "", 12)
    span = f"{dates[0]} to {dates[-1]}  |  RF={RF_ANNUAL:.2%}"
    pdf.cell(0, 8, span, ln=True, align="C")
    pdf.ln(2)

    # Metrics block
    def fmt_pct(x): return "—" if x is None or not np.isfinite(x) else f"{x*100:.2f}%"
    def fmt_num(x): return "—" if x is None or not np.isfinite(x) else f"{x:.2f}"

    pdf.set_font("Times", "B", 12)
    pdf.cell(0, 8, "Metrics", ln=True)
    pdf.set_font("Times", "", 12)
    lines = [
        f"CAGR: {fmt_pct(metrics.get('cagr'))}",
        f"Annualised Volatility: {fmt_pct(metrics.get('ann_vol'))}",
        f"Sharpe Ratio: {fmt_num(metrics.get('sharpe'))}",
        f"Max Drawdown: {fmt_pct(metrics.get('max_drawdown'))}",
    ]
    for ln in lines:
        pdf.cell(0, 6, ln, ln=True)

    pdf.ln(2)

    # Allocation table
    pdf.set_font("Times", "B", 12)
    pdf.cell(0, 8, "Allocation", ln=True)
    pdf.set_font("Times", "", 12)
    pdf.cell(80, 6, "Asset", border=1)
    pdf.cell(40, 6, "Type", border=1)
    pdf.cell(40, 6, "Weight", border=1, ln=True)
    for a in assets:
        pdf.cell(80, 6, f"{a['symbol'].upper()}", border=1)
        pdf.cell(40, 6, a['type'], border=1)
        pdf.cell(40, 6, f"{float(a['weight']):.2f}", border=1, ln=True)

    pdf.ln(6)

    # Mini equity chart (simple line within a frame)
    chart_x, chart_y, chart_w, chart_h = 20, pdf.get_y(), 170, 60
    pdf.rect(chart_x, chart_y, chart_w, chart_h)

    # Scale equity to chart coords
    vmin, vmax = min(equity), max(equity)
    vrange = (vmax - vmin) if vmax > vmin else 1.0
    def xy(i, v):
        x = chart_x + (i / (len(equity) - 1)) * chart_w
        y = chart_y + chart_h - ((v - vmin) / vrange) * chart_h
        return x, y

    # Draw equity polyline
    pdf.set_draw_color(0, 0, 120)
    step = max(1, len(equity) // 300)  # thin if many points
    x0, y0 = xy(0, equity[0])
    for i in range(step, len(equity), step):
        x1, y1 = xy(i, equity[i])
        pdf.line(x0, y0, x1, y1)
        x0, y0 = x1, y1

    # Axis labels
    pdf.set_draw_color(0, 0, 0)
    pdf.set_font("Times", "", 10)
    pdf.text(chart_x, chart_y - 2, f"Equity (base=100)  min={vmin:.1f}  max={vmax:.1f}")
    pdf.text(chart_x, chart_y + chart_h + 5, dates[0])
    pdf.text(chart_x + chart_w - 28, chart_y + chart_h + 5, dates[-1])

    pdf.ln(chart_h + 10)

    # Notes
    pdf.set_font("Times", "I", 9)
    pdf.multi_cell(
        0, 5,
        "Notes: Daily series aligned on overlapping dates. Stocks via Yahoo Finance "
        "(trading days); crypto via CoinGecko (daily). Annualisation uses 252 trading days. "
        "For demonstration purposes only; not financial advice."
    )

    pdf.output(pdf_name)

def main():
    assert_inputs(ASSETS)

    # Fetch series per asset
    series_map = {}
    for a in ASSETS:
        key = f"{a['type']}:{a['symbol'].upper()}"
        if a["type"] == "crypto":
            series_map[key] = fetch_crypto_daily_usd(a["symbol"], DAYS)
        else:
            series_map[key] = fetch_stock_daily_usd(a["symbol"], DAYS)

    dates, aligned = align_series(series_map)
    eq = equity_curve(aligned, ASSETS)
    metrics = stats_from_equity(eq, RF_ANNUAL)
    generate_pdf(dates, eq, metrics, ASSETS, PDF_NAME, TITLE)

    # Console echo (quick view)
    print(json.dumps({
        "start": dates[0],
        "end": dates[-1],
        "metrics": {
            "cagr": None if metrics["cagr"] is None else round(metrics["cagr"], 4),
            "ann_vol": None if metrics["ann_vol"] is None else round(metrics["ann_vol"], 4),
            "sharpe": None if metrics["sharpe"] is None else round(metrics["sharpe"], 3),
            "max_drawdown": None if metrics["max_drawdown"] is None else round(metrics["max_drawdown"], 4),
        }
    }, indent=2))

if __name__ == "__main__":
    main()
