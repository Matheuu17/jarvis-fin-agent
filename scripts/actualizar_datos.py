"""Download a frozen, attributed Yahoo Finance snapshot. Never invent missing data."""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
TICKERS = {
    "IXIC": "^IXIC",
    "GSPC": "^GSPC",
    "DJI": "^DJI",
    "EURUSD": "EURUSD=X",
    "USDPEN": "PEN=X",
}
cutoff = datetime.now(ZoneInfo("America/Lima")).date() - timedelta(days=1)
while cutoff.weekday() >= 5:
    cutoff -= timedelta(days=1)
manifest = {}
for key, ticker in TICKERS.items():
    df = yf.download(ticker, period="2y", auto_adjust=False, progress=False, timeout=20)
    close = df["Close"]
    if getattr(close, "ndim", 1) == 2:
        close = close.iloc[:, 0]
    close = close.dropna().sort_index()
    close = close[(close.index.date <= cutoff) & (close.index.day_of_week < 5)]
    if len(close) < 160:
        raise RuntimeError(
            f"{key}: historial insuficiente; no se sustituye por datos ficticios"
        )
    out = close.rename("close").rename_axis("date").reset_index()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    path = ROOT / "data" / f"{key}.csv"
    out.to_csv(path, index=False)
    manifest[key] = {
        "source": "Yahoo Finance, descarga con yfinance; Close sin ajuste",
        "ticker": ticker,
        "url": f"https://finance.yahoo.com/quote/{ticker}/history/",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "first_date": out.date.iloc[0],
        "last_date": out.date.iloc[-1],
        "cutoff_policy": "Solo lunes a viernes, anteriores al día de descarga en America/Lima; se excluyen sesiones parciales",
        "rows": len(out),
        "sha256": hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    }
    print(key, len(out), out.date.iloc[-1], flush=True)
(ROOT / "data/manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False)
)
