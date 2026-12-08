#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multi_asset_bot.py
==================
1-week swing-trading bot for Alpaca Paper Trading (crypto + US stocks/ETFs).

* Runs 24/7 as a Railway background worker:  python -u multi_asset_bot.py
* Trades a strictly capped $100.00 virtual wallet tracked in {DATA_DIR}/bot_state.json
* 4-gate pipeline:
    Gate 1  Multi-timeframe technicals + broad market regime (pandas/numpy)
    Gate 2  Earnings veto, analyst consensus, FRED macro, Crypto Fear & Greed (cached)
    Gate 3  Fresh news + Gemini analyst veto with strict JSON structured output
    Gate 4  Execution, ATR stops, take-profit, breakeven trail, 7-day hold review
* Fast monitoring loop every 5 minutes, entry scan every 4 hours.
"""

from __future__ import annotations

import csv
import html
import json
import math
import os
import re
import signal
import sys
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import requests
from pydantic import BaseModel, Field
from requests.adapters import HTTPAdapter

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import (
    CryptoBarsRequest,
    CryptoLatestQuoteRequest,
    NewsRequest,
    StockBarsRequest,
    StockLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from google import genai
from google.genai import types


# =============================================================================
# Configuration
# =============================================================================

def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name, default)
    return value.strip() if isinstance(value, str) else default


ALPACA_API_KEY = _env("ALPACA_API_KEY")
ALPACA_SECRET_KEY = _env("ALPACA_SECRET_KEY")
GEMINI_API_KEY = _env("GEMINI_API_KEY")
GEMINI_MODEL = _env("GEMINI_MODEL") or "gemini-3.8-flash"
GEMINI_FALLBACK_MODELS = [
    m.strip()
    for m in (_env("GEMINI_FALLBACK_MODELS") or "gemini-4-hydrogen,gemini-3.5-flash-lite").split(",")
    if m.strip()
]
FINNHUB_API_KEY = _env("FINNHUB_API_KEY")
FRED_API_KEY = _env("FRED_API_KEY")
DATA_DIR = _env("DATA_DIR") or "."
TELEGRAM_BOT_TOKEN = _env("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = _env("TELEGRAM_CHAT_ID")
TELEGRAM_TIMEOUT_SEC = 10
TELEGRAM_MAX_CHARS = 4000

STATE_FILE = os.path.join(DATA_DIR, "bot_state.json")
TRADES_CSV = os.path.join(DATA_DIR, "trades.csv")
AI_DECISIONS_CSV = os.path.join(DATA_DIR, "ai_decisions.csv")

# ---- Watchlist ---------------------------------------------------------------
CRYPTO_SYMBOLS = ["BTC/USD", "ETH/USD", "SOL/USD", "LINK/USD", "AVAX/USD", "LTC/USD", "DOGE/USD", "UNI/USD"]
STOCK_SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA"]
ETF_SYMBOLS = {"SPY", "QQQ"}
STOCK_REGIME_SYMBOL = "SPY"
CRYPTO_REGIME_SYMBOL = "BTC/USD"

# ---- Wallet & position limits -----------------------------------------------
VIRTUAL_WALLET_USD = 100.00
MAX_OPEN_POSITIONS = 3
MAX_PER_ASSET_CLASS = 2
MAX_POSITION_USD = 32.00
MIN_ORDER_USD = 12.00
CRYPTO_FEE_RATE = 0.0025   # per side (0.50% round trip)
STOCK_FEE_RATE = 0.0000

# ---- Cadence ------------------------------------------------------------------
MONITOR_INTERVAL_SEC = 5 * 60
ENTRY_SCAN_INTERVAL_SEC = 4 * 60 * 60

# ---- Gate 1 -------------------------------------------------------------------
DAILY_LOOKBACK_DAYS = 160          # >= 140 calendar days for daily bars
CRYPTO_H4_LOOKBACK_DAYS = 30       # >= 30 days of 4h bars
STOCK_H4_LOOKBACK_DAYS = 60        # stocks only print ~2 4h bars/day, so use more calendar days
MIN_DAILY_BARS = 55
MIN_H4_BARS = 30
RSI_MIN = 42.0
RSI_MAX = 68.0
MAX_EXTENSION_ABOVE_EMA20 = 0.10
MAX_DAILY_ATR_PCT = 0.12
TOP_TECH_CANDIDATES = 3
SPY_OVERSOLD_RSI = 35.0
FNG_EXTREME_FEAR = 25

# ---- Gate 3 -------------------------------------------------------------------
AI_MIN_CONFIDENCE = 65
AI_MIN_SENTIMENT = 0.10
AI_REVIEW_MIN_CONFIDENCE = 70
NEWS_LOOKBACK_HOURS = 72
MAX_HEADLINES = 10
SEVERE_RISK_KEYWORDS = (
    "lawsuit", "sec_", "sec ", "fraud", "hack", "exploit", "breach", "bankrupt", "insolv",
    "delist", "guidance_cut", "guidance cut", "investigation", "subpoena", "default",
    "halt", "overextension", "overextended", "restatement", "accounting", "depeg", "rug_pull",
    "rugpull", "regulatory_ban", "regulatory_action", "earnings_imminent", "liquidity_crisis",
    "criminal", "indictment", "sanction", "withdrawal_freeze", "chapter_11",
)

# ---- Gate 4 -------------------------------------------------------------------
STOP_MIN_PCT = 0.04
STOP_MAX_PCT = 0.065
ATR_STOP_MULT = 2.0
TP_MULT = 2.0
BREAKEVEN_TRIGGER_PCT = 0.04
BREAKEVEN_LOCK_PCT = 0.01
HOLD_REVIEW_HOURS = 168
REVIEW_EXTENSION_HOURS = 72
REVIEW_RETRY_MINUTES = 30
ORDER_FILL_TIMEOUT_SEC = 25
GHOST_GRACE_SECONDS = 180
DUST_USD = 1.00

# ---- Risk kill switches -------------------------------------------------------
DAILY_LOSS_PAUSE_PCT = 0.05
MAX_DRAWDOWN_PAUSE_PCT = 0.15
STOP_COOLDOWN_HOURS = 24
STOP_EXIT_REASONS = {"STOP_LOSS", "TRAILING_STOP"}

# ---- External API settings ----------------------------------------------------
ALPACA_HTTP_TIMEOUT_SEC = 20
HTTP_TIMEOUT_SEC = 15
GEMINI_TIMEOUT_MS = 90_000
FINNHUB_BASE = "https://finnhub.io/api/v1"
FINNHUB_MIN_INTERVAL_SEC = 1.1     # free tier: 60 calls/min
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
FNG_URL = "https://api.alternative.me/fng/?limit=2"
FRED_CACHE_SEC = 24 * 3600
FNG_CACHE_SEC = 3600
EARNINGS_CACHE_SEC = 12 * 3600
RECOMMENDATION_CACHE_SEC = 24 * 3600
BARS_CACHE_SEC = 15 * 60

TRADE_FIELDS = [
    "entry_time", "exit_time", "symbol", "asset_class", "qty", "entry_price", "exit_price",
    "cost_basis", "proceeds", "gross_pnl", "est_fees", "net_pnl", "return_pct", "hold_hours",
    "exit_reason", "wallet_cash_after",
]
AI_FIELDS = [
    "timestamp", "symbol", "asset_class", "context", "model", "decision", "confidence",
    "sentiment", "risk_flags", "reason", "tech_score", "action",
]


# =============================================================================
# Logging & small helpers
# =============================================================================

_SECRETS = [s for s in (ALPACA_API_KEY, ALPACA_SECRET_KEY, GEMINI_API_KEY, FINNHUB_API_KEY, FRED_API_KEY, TELEGRAM_BOT_TOKEN) if s and len(s) >= 6]


def _redact(text: str) -> str:
    for secret in _SECRETS:
        text = text.replace(secret, "***")
    return re.sub(r"(api_key|token)=([^&\s]+)", r"\1=***", text)


def log(msg: Any, level: str = "INFO") -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts}Z [{level}] {_redact(str(msg))}", flush=True)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.astimezone(timezone.utc).isoformat() if dt else None


def parse_iso(value: Any) -> Optional[datetime]:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def fnum(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None:
            return default
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def floor_dp(value: float, decimals: int) -> float:
    quant = Decimal(1).scaleb(-decimals)
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_DOWN))


def norm_symbol(symbol: str) -> str:
    return str(symbol).replace("/", "").upper().strip()


def fmt_px(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.2f}" if value >= 100 else f"{value:.6g}"


def asset_class_of(symbol: str) -> str:
    return "crypto" if "/" in symbol else "stock"


def fee_rate_for(asset_class: str) -> float:
    return CRYPTO_FEE_RATE if asset_class == "crypto" else STOCK_FEE_RATE


def _status_str(order: Any) -> str:
    status = getattr(order, "status", "")
    return str(getattr(status, "value", status)).lower()


def _error_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    return code if isinstance(code, int) else None


def retry_call(name: str, fn: Callable, *args: Any, attempts: int = 3, base_delay: float = 2.0,
               default: Any = None, quiet: bool = False, **kwargs: Any) -> Any:
    """Call fn with retries, exponential backoff and rate-limit awareness. Never raises."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - worker must never crash on API errors
            msg = str(exc)
            low = msg.lower()
            code = _error_code(exc)
            rate_limited = code == 429 or "429" in msg or "rate limit" in low or "too many requests" in low
            non_retryable = (code in (400, 401, 403, 404, 422) or "forbidden" in low
                             or "not found" in low or "insufficient" in low
                             or "unauthorized" in low) and not rate_limited
            if not quiet or attempt == attempts or non_retryable:
                log(f"{name} failed (attempt {attempt}/{attempts}): {type(exc).__name__}: {msg[:300]}", "WARN")
            if non_retryable or attempt == attempts:
                break
            delay = base_delay * (2 ** (attempt - 1)) * (4 if rate_limited else 1)
            time.sleep(min(delay, 60.0))
    return default


class TimeoutHTTPAdapter(HTTPAdapter):
    """requests adapter that enforces a default timeout on every request."""

    def __init__(self, *args: Any, timeout: float = 20.0, **kwargs: Any) -> None:
        self._timeout = timeout
        super().__init__(*args, **kwargs)

    def send(self, request: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self._timeout
        return super().send(request, **kwargs)


def mount_timeout(client: Any, timeout: float) -> None:
    session = getattr(client, "_session", None)
    if isinstance(session, requests.Session):
        adapter = TimeoutHTTPAdapter(timeout=timeout)
        session.mount("https://", adapter)
        session.mount("http://", adapter)


def append_csv(path: str, fields: list[str], row: dict[str, Any]) -> None:
    try:
        exists = os.path.isfile(path) and os.path.getsize(path) > 0
        with open(path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception as exc:  # noqa: BLE001
        log(f"CSV write failed for {path}: {exc}", "ERROR")


# =============================================================================
# State persistence (atomic)
# =============================================================================

def default_state() -> dict[str, Any]:
    now = now_utc()
    return {
        "version": 1,
        "created_at": iso(now),
        "wallet": {
            "starting_balance": VIRTUAL_WALLET_USD,
            "cash": VIRTUAL_WALLET_USD,
            "realized_gross_pnl": 0.0,
            "realized_net_pnl": 0.0,
            "total_est_fees": 0.0,
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
        },
        "positions": {},
        "cooldowns": {},
        "risk": {
            "peak_equity": VIRTUAL_WALLET_USD,
            "day_start_equity": VIRTUAL_WALLET_USD,
            "day_date": now.strftime("%Y-%m-%d"),
            "entries_paused": False,
            "pause_reason": "",
        },
        "scan": {"last_entry_scan": None, "last_stock_scan": None},
        "cache": {"fred": None, "fng": None, "earnings": {}, "recommendation": {}},
    }


def load_state() -> dict[str, Any]:
    base = default_state()
    if not os.path.isfile(STATE_FILE):
        log(f"No state file at {STATE_FILE}; starting fresh ${VIRTUAL_WALLET_USD:.2f} virtual wallet.")
        return base
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError("state root is not an object")
        for key, value in base.items():
            if key not in loaded:
                loaded[key] = value
            elif isinstance(value, dict) and isinstance(loaded[key], dict):
                for sub_key, sub_val in value.items():
                    loaded[key].setdefault(sub_key, sub_val)
        log(f"Loaded state: cash=${loaded['wallet']['cash']:.2f}, open positions={len(loaded['positions'])}")
        return loaded
    except Exception as exc:  # noqa: BLE001
        backup = f"{STATE_FILE}.corrupt-{int(time.time())}"
        try:
            os.replace(STATE_FILE, backup)
        except OSError:
            pass
        log(f"State file unreadable ({exc}); backed up to {backup} and starting fresh.", "ERROR")
        return base


def save_state(state: dict[str, Any]) -> None:
    tmp = STATE_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, STATE_FILE)
    except Exception as exc:  # noqa: BLE001
        log(f"Failed to save state: {exc}", "ERROR")


# =============================================================================
# Indicators
# =============================================================================

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    return out


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False).mean()


def macd_hist(series: pd.Series) -> pd.Series:
    macd_line = ema(series, 12) - ema(series, 26)
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal_line


def compute_technicals(daily: Optional[pd.DataFrame], h4: Optional[pd.DataFrame]) -> Optional[dict[str, float]]:
    if daily is None or h4 is None or len(daily) < MIN_DAILY_BARS or len(h4) < MIN_H4_BARS:
        return None
    try:
        now = now_utc()
        close = daily["close"]
        last = float(close.iloc[-1])
        if last <= 0:
            return None
        d_ema20 = float(ema(close, 20).iloc[-1])
        d_ema50 = float(ema(close, 50).iloc[-1])
        d_rsi = float(rsi(close, 14).iloc[-1])
        d_atr = float(atr(daily, 14).iloc[-1])

        completed = daily if daily.index[-1].date() < now.date() else daily.iloc[:-1]
        vol_ratio = 1.0
        if len(completed) >= 21:
            base_vol = float(completed["volume"].iloc[-21:-1].mean())
            if base_vol > 0:
                vol_ratio = float(completed["volume"].iloc[-1]) / base_vol

        window = daily[daily.index >= pd.Timestamp(now - timedelta(days=30))]
        if window.empty:
            window = daily.iloc[-30:]
        high30 = float(window["high"].max())
        low30 = float(window["low"].min())

        h_close = h4["close"]
        hist = macd_hist(h_close)
        slope = float(hist.diff().iloc[-3:].mean())
        out = {
            "close": last,
            "ema20": d_ema20,
            "ema50": d_ema50,
            "rsi": d_rsi,
            "atr_pct": d_atr / last,
            "vol_ratio": vol_ratio,
            "from_30d_high_pct": (last / high30 - 1.0) * 100.0 if high30 > 0 else 0.0,
            "from_30d_low_pct": (last / low30 - 1.0) * 100.0 if low30 > 0 else 0.0,
            "h4_close": float(h_close.iloc[-1]),
            "h4_ema20": float(ema(h_close, 20).iloc[-1]),
            "h4_ema50": float(ema(h_close, 50).iloc[-1]),
            "h4_rsi": float(rsi(h_close, 14).iloc[-1]),
            "h4_macd_hist": float(hist.iloc[-1]),
            "h4_macd_slope": slope,
            "daily_bars": float(len(daily)),
            "h4_bars": float(len(h4)),
        }
        if not all(math.isfinite(v) for v in out.values()):
            return None
        return out
    except Exception as exc:  # noqa: BLE001
        log(f"Indicator computation failed: {exc}", "WARN")
        return None


def technical_score(t: dict[str, float]) -> tuple[Optional[float], str]:
    """Return (score 0-100, note) or (None, rejection reason)."""
    if not (t["close"] > t["ema50"] and t["ema20"] > t["ema50"]):
        return None, "daily trend not up (close/EMA20 vs EMA50)"
    if not (RSI_MIN <= t["rsi"] <= RSI_MAX):
        return None, f"daily RSI {t['rsi']:.1f} outside {RSI_MIN:.0f}-{RSI_MAX:.0f}"
    if t["h4_ema20"] < t["h4_ema50"] and t["h4_macd_slope"] < 0:
        return None, "4h trend and MACD momentum both negative"
    extension = t["close"] / t["ema20"] - 1.0
    if extension > MAX_EXTENSION_ABOVE_EMA20:
        return None, f"overextended {extension * 100:.1f}% above EMA20"
    if t["atr_pct"] > MAX_DAILY_ATR_PCT:
        return None, f"too volatile (ATR {t['atr_pct'] * 100:.1f}%)"

    trend = min(max((t["ema20"] / t["ema50"] - 1.0) * 100.0, 0.0), 8.0) / 8.0 * 30.0
    dist_high = t["from_30d_high_pct"]
    if -10.0 <= dist_high <= -3.0:
        pullback = 20.0
    elif -3.0 < dist_high <= 0.0:
        pullback = 12.0
    elif -15.0 <= dist_high < -10.0:
        pullback = 8.0
    else:
        pullback = 0.0
    rsi_score = max(0.0, 1.0 - abs(t["rsi"] - 55.0) / 13.0) * 20.0
    h4_score = 0.0
    h4_score += 10.0 if t["h4_ema20"] > t["h4_ema50"] else 0.0
    h4_score += 10.0 if t["h4_macd_slope"] > 0 else 0.0
    h4_score += 5.0 if 45.0 <= t["h4_rsi"] <= 70.0 else 0.0
    volume = min(max(t["vol_ratio"] - 0.8, 0.0), 1.2) / 1.2 * 5.0
    score = trend + pullback + rsi_score + h4_score + volume
    note = (f"trend={trend:.1f} pullback={pullback:.0f} rsi={rsi_score:.1f} "
            f"h4={h4_score:.0f} vol={volume:.1f}")
    return round(score, 2), note


# =============================================================================
# Gemini structured output schema
# =============================================================================

class AIDecision(BaseModel):
    decision: str = Field(description='Exactly "APPROVE" or "VETO".')
    confidence: int = Field(description="Integer confidence from 0 to 100.")
    sentiment: float = Field(description="News/market sentiment for this asset from -1.0 (very negative) to 1.0 (very positive).")
    risk_flags: list[str] = Field(description='Short snake_case risk tags, e.g. "sec_lawsuit", "exchange_hack", "guidance_cut", "extreme_overextension". Empty list if none.')
    reason: str = Field(description="1-2 sentence explanation.")


SYSTEM_PROMPT = (
    "You are a disciplined, risk-first analyst vetting LONG-ONLY 1-week swing trades for a small "
    "automated portfolio. Technical filters have already passed. Your job is to VETO trades with "
    "event risk, negative news flow, hostile macro or regime conditions, or signs of exhaustion, "
    "and to APPROVE only when news, macro context and technicals jointly support a 5-7 day upside "
    "swing. Treat missing news as neutral, not positive. Use risk_flags for concrete, material risks "
    "only (snake_case, e.g. sec_lawsuit, exchange_hack, guidance_cut, extreme_overextension, "
    "earnings_imminent, regulatory_action, macro_shock). Be calibrated: confidence above 80 must be "
    "rare. Respond ONLY with the JSON object matching the schema."
)


def coerce_decision(raw: Any) -> Optional[AIDecision]:
    if isinstance(raw, AIDecision):
        data = raw.model_dump()
    elif isinstance(raw, dict):
        data = raw
    else:
        return None
    decision = str(data.get("decision", "VETO")).strip().upper()
    if decision not in ("APPROVE", "VETO"):
        decision = "VETO"
    confidence = int(round(min(max(fnum(data.get("confidence"), 0.0) or 0.0, 0.0), 100.0)))
    sentiment = float(min(max(fnum(data.get("sentiment"), 0.0) or 0.0, -1.0), 1.0))
    flags_raw = data.get("risk_flags") or []
    if isinstance(flags_raw, str):
        flags_raw = [flags_raw]
    flags = [str(f).strip().lower()[:60] for f in flags_raw if str(f).strip()][:10]
    reason = re.sub(r"\s+", " ", str(data.get("reason", ""))).strip()[:500]
    return AIDecision(decision=decision, confidence=confidence, sentiment=sentiment, risk_flags=flags, reason=reason)


def severe_flags(flags: list[str]) -> list[str]:
    return [f for f in flags if any(k in f.lower() for k in SEVERE_RISK_KEYWORDS)]


# =============================================================================
# The bot
# =============================================================================

STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    log(f"Received signal {signum}; shutting down after current step.", "WARN")


class SwingBot:
    def __init__(self) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        self.state = load_state()

        self.trading = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)
        self.crypto_data = CryptoHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
        self.stock_data = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
        self.news_client = NewsClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
        for client in (self.trading, self.crypto_data, self.stock_data, self.news_client):
            mount_timeout(client, ALPACA_HTTP_TIMEOUT_SEC)

        self.http = requests.Session()
        self.http.headers.update({"User-Agent": "multi-asset-swing-bot/1.0"})
        self._last_finnhub_call = 0.0

        self.gemini: Optional[genai.Client] = None
        self.gemini_vertex = False
        self.gemini_vertex_tried = False
        self.gemini_models: list[str] = []
        for model in [GEMINI_MODEL] + GEMINI_FALLBACK_MODELS:
            if model not in self.gemini_models:
                self.gemini_models.append(model)
        self.model_block_until: dict[str, float] = {}
        self._init_gemini(vertex=False)

        self.crypto_symbols = list(CRYPTO_SYMBOLS)
        self.stock_symbols = list(STOCK_SYMBOLS)
        self._bars_cache: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}

    # ------------------------------------------------------------------ Gemini
    def _init_gemini(self, vertex: bool) -> None:
        if not GEMINI_API_KEY:
            log("GEMINI_API_KEY not set: Gate 3 will VETO every trade (no new entries).", "ERROR")
            self.gemini = None
            return
        http_options = types.HttpOptions(timeout=GEMINI_TIMEOUT_MS)
        try:
            if vertex:
                self.gemini = genai.Client(vertexai=True, api_key=GEMINI_API_KEY, http_options=http_options)
                self.gemini_vertex = True
                log("Gemini client initialised in Vertex AI express-key mode.")
            else:
                self.gemini = genai.Client(api_key=GEMINI_API_KEY, http_options=http_options)
                self.gemini_vertex = False
                key_kind = "AQ. auth key" if GEMINI_API_KEY.startswith("AQ.") else "API key"
                log(f"Gemini client initialised (Google AI Studio, {key_kind}); models={self.gemini_models}")
        except Exception as exc:  # noqa: BLE001
            log(f"Gemini client init failed (vertex={vertex}): {exc}", "WARN")
            self.gemini = None
            if not vertex and not self.gemini_vertex_tried:
                self.gemini_vertex_tried = True
                self._init_gemini(vertex=True)

    @staticmethod
    def _classify_gemini_error(exc: Exception) -> str:
        code = _error_code(exc)
        msg = str(exc).lower()
        if code == 429 or "resource_exhausted" in msg or "quota" in msg or "rate limit" in msg:
            return "quota"
        if code == 401 or "api_key_invalid" in msg or "api key not valid" in msg or "unauthenticated" in msg \
                or "invalid authentication" in msg or "credentials" in msg or (code == 403 and "model" not in msg):
            return "auth"
        if code == 404 or "not_found" in msg or "not found" in msg or "is not supported" in msg \
                or "unsupported model" in msg or (code == 400 and "model" in msg):
            return "model"
        if code in (500, 502, 503, 504) or "unavailable" in msg or "deadline" in msg or "timeout" in msg \
                or "timed out" in msg or "overloaded" in msg or "internal" in msg or "connection" in msg:
            return "transient"
        return "other"

    @staticmethod
    def _parse_gemini_response(resp: Any) -> Optional[AIDecision]:
        parsed = getattr(resp, "parsed", None)
        decision = coerce_decision(parsed)
        if decision is not None:
            return decision
        text = ""
        try:
            text = resp.text or ""
        except Exception:  # noqa: BLE001
            text = ""
        if not text:
            return None
        text = text.strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            return coerce_decision(json.loads(text[start:end + 1]))
        except (json.JSONDecodeError, ValueError):
            return None

    def gemini_analyze(self, prompt: str) -> tuple[Optional[AIDecision], str]:
        if self.gemini is None:
            return None, "gemini_unavailable"
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=AIDecision,
            temperature=0.2,
        )
        for model in self.gemini_models:
            if self.model_block_until.get(model, 0.0) > time.time():
                continue
            attempt = 0
            while attempt < 3:
                attempt += 1
                try:
                    resp = self.gemini.models.generate_content(model=model, contents=prompt, config=config)
                    decision = self._parse_gemini_response(resp)
                    if decision is not None:
                        return decision, model
                    log(f"Gemini {model} returned unparseable output (attempt {attempt}).", "WARN")
                    continue
                except Exception as exc:  # noqa: BLE001
                    kind = self._classify_gemini_error(exc)
                    log(f"Gemini {model} error [{kind}] (attempt {attempt}): {str(exc)[:300]}", "WARN")
                    if kind == "auth":
                        if not self.gemini_vertex and not self.gemini_vertex_tried:
                            self.gemini_vertex_tried = True
                            log("Auth error with standard client; retrying with vertexai=True express key.", "WARN")
                            self._init_gemini(vertex=True)
                            if self.gemini is None:
                                return None, "gemini_auth_failed"
                            attempt -= 1
                            continue
                        return None, "gemini_auth_failed"
                    if kind == "model":
                        self.model_block_until[model] = time.time() + 6 * 3600
                        break
                    if kind == "quota":
                        self.model_block_until[model] = time.time() + 30 * 60
                        break
                    if kind == "transient":
                        time.sleep(min(4.0 * attempt, 15.0))
                        continue
                    break
        return None, "all_models_failed"

    # ------------------------------------------------------------ HTTP helpers
    def http_get_json(self, name: str, url: str, params: Optional[dict] = None,
                      headers: Optional[dict] = None, attempts: int = 3) -> Any:
        for attempt in range(1, attempts + 1):
            try:
                resp = self.http.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT_SEC)
                if resp.status_code == 429:
                    wait = fnum(resp.headers.get("Retry-After"), None) or (5.0 * attempt * 2)
                    log(f"{name}: rate limited (429); waiting {wait:.0f}s", "WARN")
                    time.sleep(min(wait, 60.0))
                    continue
                if resp.status_code >= 500:
                    log(f"{name}: server error {resp.status_code} (attempt {attempt})", "WARN")
                    time.sleep(2.0 * attempt)
                    continue
                if resp.status_code != 200:
                    log(f"{name}: HTTP {resp.status_code}: {resp.text[:200]}", "WARN")
                    return None
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                log(f"{name}: {type(exc).__name__}: {str(exc)[:200]} (attempt {attempt})", "WARN")
                time.sleep(2.0 * attempt)
        return None

    def finnhub_get(self, path: str, params: dict[str, Any]) -> Any:
        if not FINNHUB_API_KEY:
            return None
        wait = FINNHUB_MIN_INTERVAL_SEC - (time.time() - self._last_finnhub_call)
        if wait > 0:
            time.sleep(wait)
        self._last_finnhub_call = time.time()
        return self.http_get_json(f"Finnhub {path}", FINNHUB_BASE + path, params=params,
                                  headers={"X-Finnhub-Token": FINNHUB_API_KEY})

    def send_telegram(self, text: str, silent: bool = False) -> None:
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            return
        try:
            if len(text) > TELEGRAM_MAX_CHARS:
                text = text[:TELEGRAM_MAX_CHARS - 3] + "..."
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            payload = {
                "chat_id": TELEGRAM_CHAT_ID,
                "text": text,
                "parse_mode": "HTML",
                "disable_notification": bool(silent),
                "link_preview_options": {"is_disabled": True},
            }
            resp = self.http.post(url, json=payload, timeout=TELEGRAM_TIMEOUT_SEC)
            if resp.status_code != 200:
                log(f"Telegram alert HTTP {resp.status_code}: {resp.text[:200]}", "WARN")
        except Exception as exc:  # noqa: BLE001
            log(f"Telegram alert failed: {type(exc).__name__}: {str(exc)[:200]}", "WARN")

    # ------------------------------------------------------------ Market data
    def _bars_df(self, barset: Any, symbol: str) -> Optional[pd.DataFrame]:
        try:
            df = barset.df
        except Exception:  # noqa: BLE001
            return None
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            level0 = df.index.get_level_values(0)
            if symbol in level0:
                df = df.xs(symbol, level=0)
            elif norm_symbol(symbol) in level0:
                df = df.xs(norm_symbol(symbol), level=0)
            else:
                return None
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
        if len(cols) < 5:
            return None
        df = df[cols].astype(float).sort_index()
        df = df[~df.index.duplicated(keep="last")].dropna()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df

    def get_bars(self, symbol: str, asset_class: str, tf_name: str) -> Optional[pd.DataFrame]:
        key = (symbol, tf_name)
        cached = self._bars_cache.get(key)
        if cached and time.time() - cached[0] < BARS_CACHE_SEC:
            return cached[1]
        if tf_name == "1D":
            timeframe = TimeFrame.Day
            days = DAILY_LOOKBACK_DAYS
        else:
            timeframe = TimeFrame(4, TimeFrameUnit.Hour)
            days = CRYPTO_H4_LOOKBACK_DAYS if asset_class == "crypto" else STOCK_H4_LOOKBACK_DAYS
        start = now_utc() - timedelta(days=days)
        if asset_class == "crypto":
            request = CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=timeframe, start=start)
            barset = retry_call(f"crypto bars {symbol} {tf_name}", self.crypto_data.get_crypto_bars, request)
        else:
            request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=timeframe, start=start,
                                       feed=DataFeed.IEX, adjustment=Adjustment.ALL)
            barset = retry_call(f"stock bars {symbol} {tf_name}", self.stock_data.get_stock_bars, request)
        if barset is None:
            return None
        df = self._bars_df(barset, symbol)
        if df is not None:
            self._bars_cache[key] = (time.time(), df)
        return df

    def get_technicals(self, symbol: str, fresh: bool = False) -> Optional[dict[str, float]]:
        asset_class = asset_class_of(symbol)
        if fresh:
            self._bars_cache.pop((symbol, "1D"), None)
            self._bars_cache.pop((symbol, "4H"), None)
        daily = self.get_bars(symbol, asset_class, "1D")
        h4 = self.get_bars(symbol, asset_class, "4H")
        tech = compute_technicals(daily, h4)
        if tech is None:
            log(f"{symbol}: insufficient bar data (daily={0 if daily is None else len(daily)}, "
                f"4h={0 if h4 is None else len(h4)})", "WARN")
        return tech

    def latest_quote_price(self, symbol: str, asset_class: str) -> Optional[float]:
        if asset_class == "crypto":
            result = retry_call(f"crypto quote {symbol}", self.crypto_data.get_crypto_latest_quote,
                                CryptoLatestQuoteRequest(symbol_or_symbols=symbol), attempts=2)
        else:
            result = retry_call(f"stock quote {symbol}", self.stock_data.get_stock_latest_quote,
                                StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX), attempts=2)
        if not result:
            return None
        quote = result.get(symbol) if isinstance(result, dict) else result
        if quote is None:
            return None
        bid = fnum(getattr(quote, "bid_price", None), 0.0) or 0.0
        ask = fnum(getattr(quote, "ask_price", None), 0.0) or 0.0
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
        return ask if ask > 0 else (bid if bid > 0 else None)

    def mark_price(self, symbol: str, asset_class: str, alpaca_pos: Any) -> Optional[float]:
        price = fnum(getattr(alpaca_pos, "current_price", None)) if alpaca_pos is not None else None
        if price and price > 0:
            return price
        return self.latest_quote_price(symbol, asset_class)

    # --------------------------------------------------------------- Gate 2
    def get_fng(self) -> Optional[dict[str, Any]]:
        cache = self.state["cache"].get("fng")
        if cache and time.time() - cache.get("fetched", 0) < FNG_CACHE_SEC:
            return cache
        data = self.http_get_json("Alternative.me F&G", FNG_URL)
        try:
            rows = data["data"]
            current = rows[0]
            out = {
                "value": int(current["value"]),
                "classification": str(current.get("value_classification", "")),
                "previous": int(rows[1]["value"]) if len(rows) > 1 else None,
                "fetched": time.time(),
            }
            self.state["cache"]["fng"] = out
            return out
        except (TypeError, KeyError, IndexError, ValueError):
            if cache:
                log("Fear & Greed fetch failed; using stale cache.", "WARN")
                return cache
            return None

    def _fred_series(self, series_id: str) -> list[tuple[str, float]]:
        params = {
            "series_id": series_id,
            "api_key": FRED_API_KEY,
            "file_type": "json",
            "sort_order": "desc",
            "limit": 16,
            "observation_start": (now_utc() - timedelta(days=600)).strftime("%Y-%m-%d"),
        }
        data = self.http_get_json(f"FRED {series_id}", FRED_URL, params=params)
        out: list[tuple[str, float]] = []
        try:
            for obs in data.get("observations", []):
                val = fnum(obs.get("value"))
                if val is not None:
                    out.append((str(obs.get("date")), val))
        except AttributeError:
            return []
        return out

    @staticmethod
    def _direction(delta: float, threshold: float) -> str:
        if delta > threshold:
            return "rising"
        if delta < -threshold:
            return "falling"
        return "flat"

    def get_fred_macro(self) -> str:
        cache = self.state["cache"].get("fred")
        if cache and time.time() - cache.get("fetched", 0) < FRED_CACHE_SEC:
            return cache["summary"]
        if not FRED_API_KEY:
            return "Macro data unavailable (FRED_API_KEY not set)."
        parts: list[str] = []
        fed = self._fred_series("FEDFUNDS")
        if len(fed) >= 4:
            parts.append(f"Fed funds {fed[0][1]:.2f}% ({fed[0][0]}), 3m {self._direction(fed[0][1] - fed[3][1], 0.05)}")
        elif fed:
            parts.append(f"Fed funds {fed[0][1]:.2f}% ({fed[0][0]})")
        cpi = self._fred_series("CPIAUCSL")
        if len(cpi) >= 16:
            yoy_now = (cpi[0][1] / cpi[12][1] - 1.0) * 100.0
            yoy_3m = (cpi[3][1] / cpi[15][1] - 1.0) * 100.0
            parts.append(f"CPI YoY {yoy_now:.2f}% ({cpi[0][0]}), 3m {self._direction(yoy_now - yoy_3m, 0.1)} from {yoy_3m:.2f}%")
        elif len(cpi) >= 13:
            parts.append(f"CPI YoY {(cpi[0][1] / cpi[12][1] - 1.0) * 100.0:.2f}% ({cpi[0][0]})")
        unrate = self._fred_series("UNRATE")
        if len(unrate) >= 4:
            parts.append(f"Unemployment {unrate[0][1]:.1f}% ({unrate[0][0]}), 3m {self._direction(unrate[0][1] - unrate[3][1], 0.1)}")
        elif unrate:
            parts.append(f"Unemployment {unrate[0][1]:.1f}% ({unrate[0][0]})")
        if not parts:
            if cache:
                log("FRED fetch failed; using stale macro cache.", "WARN")
                return cache["summary"]
            return "Macro data temporarily unavailable."
        summary = "; ".join(parts)
        self.state["cache"]["fred"] = {"summary": summary, "fetched": time.time()}
        log(f"Macro refreshed: {summary}")
        return summary

    def earnings_within_7d(self, symbol: str) -> Optional[bool]:
        if symbol in ETF_SYMBOLS:
            return False
        cache = self.state["cache"]["earnings"].get(symbol)
        if cache and time.time() - cache.get("fetched", 0) < EARNINGS_CACHE_SEC:
            return bool(cache["has"])
        today = now_utc().date()
        date_from, date_to = today.isoformat(), (today + timedelta(days=7)).isoformat()
        data = self.finnhub_get("/calendar/earnings", {"from": date_from, "to": date_to, "symbol": symbol})
        if not isinstance(data, dict):
            return None
        rows = data.get("earningsCalendar") or []
        dates = [str(r.get("date", "")) for r in rows
                 if str(r.get("symbol", "")).upper() == symbol and date_from <= str(r.get("date", "")) <= date_to]
        has = bool(dates)
        self.state["cache"]["earnings"][symbol] = {"has": has, "dates": dates, "fetched": time.time()}
        return has

    def analyst_consensus(self, symbol: str) -> str:
        if symbol in ETF_SYMBOLS:
            return "n/a (ETF)"
        cache = self.state["cache"]["recommendation"].get(symbol)
        if cache and time.time() - cache.get("fetched", 0) < RECOMMENDATION_CACHE_SEC:
            return cache["summary"]
        data = self.finnhub_get("/stock/recommendation", {"symbol": symbol})
        if not isinstance(data, list) or not data:
            return cache["summary"] if cache else "unavailable"
        latest = sorted(data, key=lambda r: str(r.get("period", "")), reverse=True)[0]
        sb, b, h = int(latest.get("strongBuy", 0)), int(latest.get("buy", 0)), int(latest.get("hold", 0))
        s, ss = int(latest.get("sell", 0)), int(latest.get("strongSell", 0))
        total = max(sb + b + h + s + ss, 1)
        summary = (f"{latest.get('period', '?')}: strongBuy={sb} buy={b} hold={h} sell={s} strongSell={ss} "
                   f"(bullish {100.0 * (sb + b) / total:.0f}%)")
        self.state["cache"]["recommendation"][symbol] = {"summary": summary, "fetched": time.time()}
        return summary

    def finnhub_news(self, symbol: str) -> list[dict[str, Any]]:
        today = now_utc().date()
        data = self.finnhub_get("/company-news", {"symbol": symbol,
                                                  "from": (today - timedelta(days=3)).isoformat(),
                                                  "to": today.isoformat()})
        out: list[dict[str, Any]] = []
        if not isinstance(data, list):
            return out
        cutoff = now_utc() - timedelta(hours=NEWS_LOOKBACK_HOURS)
        for item in data:
            headline = str(item.get("headline", "")).strip()
            ts = fnum(item.get("datetime"))
            if not headline or not ts:
                continue
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            if dt >= cutoff:
                out.append({"time": dt, "source": str(item.get("source", "Finnhub")), "headline": headline})
        return out

    # --------------------------------------------------------------- Gate 3
    def alpaca_news(self, symbol: str) -> list[dict[str, Any]]:
        end = now_utc()
        request = NewsRequest(symbols=norm_symbol(symbol), start=end - timedelta(hours=NEWS_LOOKBACK_HOURS),
                              end=end, limit=50, include_content=False)
        resp = retry_call(f"Alpaca news {symbol}", self.news_client.get_news, request, attempts=2)
        if resp is None:
            return []
        items: Any = []
        data = getattr(resp, "data", None)
        if isinstance(data, dict):
            items = data.get("news", []) or []
        elif isinstance(resp, dict):
            items = resp.get("news", []) or []
        else:
            items = getattr(resp, "news", []) or []
        out: list[dict[str, Any]] = []
        for item in items:
            get = item.get if isinstance(item, dict) else (lambda k, d=None, _i=item: getattr(_i, k, d))
            headline = str(get("headline", "") or "").strip()
            created = parse_iso(get("created_at", None))
            if headline and created:
                out.append({"time": created, "source": str(get("source", "Alpaca") or "Alpaca"), "headline": headline})
        return out

    def get_headlines(self, symbol: str) -> list[dict[str, Any]]:
        merged = self.alpaca_news(symbol)
        if asset_class_of(symbol) == "stock":
            merged += self.finnhub_news(symbol)
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for item in sorted(merged, key=lambda x: x["time"], reverse=True):
            key = re.sub(r"[^a-z0-9]", "", item["headline"].lower())[:120]
            if key and key not in seen:
                seen.add(key)
                unique.append(item)
        return unique[:MAX_HEADLINES]

    def build_prompt(self, symbol: str, tech: dict[str, float], macro: str, fng: Optional[dict[str, Any]],
                     consensus: str, headlines: list[dict[str, Any]], regime: dict[str, Any],
                     context: str, position: Optional[dict[str, Any]] = None, price: Optional[float] = None) -> str:
        asset_class = asset_class_of(symbol)
        stop_pct = max(STOP_MIN_PCT, min(STOP_MAX_PCT, ATR_STOP_MULT * tech["atr_pct"]))
        lines = []
        if context == "entry":
            lines.append("TASK: Evaluate a NEW long entry for a 1-week swing trade (hold up to 7 days).")
            lines.append(f"PLAN: stop-loss -{stop_pct * 100:.1f}%, take-profit +{TP_MULT * stop_pct * 100:.1f}%, "
                         f"breakeven trail after +{BREAKEVEN_TRIGGER_PCT * 100:.0f}%.")
        else:
            lines.append("TASK: 7-DAY HOLD REVIEW. Decide whether to keep this open long for ~3 more days "
                         "(APPROVE) or close it now (VETO).")
        lines.append(f"ASSET: {symbol} | TYPE: {'crypto (trades 24/7)' if asset_class == 'crypto' else 'US stock/ETF'}")
        lines.append(
            f"DAILY: close={fmt_px(tech['close'])} EMA20={fmt_px(tech['ema20'])} EMA50={fmt_px(tech['ema50'])} "
            f"RSI14={tech['rsi']:.1f} ATR%={tech['atr_pct'] * 100:.2f} vol_ratio_20d={tech['vol_ratio']:.2f} "
            f"from_30d_high={tech['from_30d_high_pct']:+.1f}% from_30d_low={tech['from_30d_low_pct']:+.1f}%")
        lines.append(
            f"4H: close={fmt_px(tech['h4_close'])} EMA20={fmt_px(tech['h4_ema20'])} EMA50={fmt_px(tech['h4_ema50'])} "
            f"RSI14={tech['h4_rsi']:.1f} MACD_hist={tech['h4_macd_hist']:.6g} MACD_hist_slope="
            f"{'rising' if tech['h4_macd_slope'] > 0 else 'falling'}")
        lines.append(f"MARKET REGIME: {regime.get('summary', 'unknown')}")
        lines.append(f"MACRO (FRED): {macro}")
        if fng:
            prev = f", previous {fng['previous']}" if fng.get("previous") is not None else ""
            lines.append(f"CRYPTO FEAR & GREED: {fng['value']} ({fng['classification']}){prev}")
        else:
            lines.append("CRYPTO FEAR & GREED: unavailable")
        if asset_class == "stock":
            lines.append(f"ANALYST CONSENSUS (Finnhub): {consensus}")
        if position is not None and price is not None:
            entry = float(position["entry_price"])
            held_h = (now_utc() - parse_iso(position["entry_time"])).total_seconds() / 3600.0
            lines.append(
                f"POSITION: entry={fmt_px(entry)} current={fmt_px(price)} unrealized={(price / entry - 1) * 100:+.2f}% "
                f"held={held_h:.0f}h stop={fmt_px(position['stop_price'])} target={fmt_px(position['tp_price'])} "
                f"reviews_so_far={position.get('review_count', 0)}")
        lines.append(f"HEADLINES (last {NEWS_LOOKBACK_HOURS}h, newest first, UTC):")
        if headlines:
            for h in headlines:
                lines.append(f"- {h['time'].strftime('%Y-%m-%d %H:%M')} | {h['source'][:30]} | {h['headline'][:220]}")
        else:
            lines.append("- (no recent headlines found)")
        lines.append(
            "OUTPUT: JSON with decision (APPROVE/VETO), confidence (0-100 int), sentiment (-1.0..1.0), "
            "risk_flags (list of short snake_case strings), reason (1-2 sentences).")
        return "\n".join(lines)

    def log_ai(self, symbol: str, context: str, model: str, decision: Optional[AIDecision],
               score: Optional[float], action: str) -> None:
        append_csv(AI_DECISIONS_CSV, AI_FIELDS, {
            "timestamp": iso(now_utc()),
            "symbol": symbol,
            "asset_class": asset_class_of(symbol),
            "context": context,
            "model": model,
            "decision": decision.decision if decision else "VETO",
            "confidence": decision.confidence if decision else 0,
            "sentiment": f"{decision.sentiment:.2f}" if decision else "0.00",
            "risk_flags": "|".join(decision.risk_flags) if decision else "ai_unavailable",
            "reason": decision.reason if decision else f"Gemini unavailable ({model}); fail-safe veto.",
            "tech_score": "" if score is None else f"{score:.2f}",
            "action": action,
        })

    # --------------------------------------------------------------- Regime
    def compute_regime(self, fng: Optional[dict[str, Any]]) -> dict[str, Any]:
        spy = self.get_technicals(STOCK_REGIME_SYMBOL)
        btc = self.get_technicals(CRYPTO_REGIME_SYMBOL)
        stock_ok, crypto_ok = False, False
        parts = []
        if spy:
            above = spy["close"] > spy["ema50"]
            oversold = spy["rsi"] < SPY_OVERSOLD_RSI
            stock_ok = above or oversold
            parts.append(f"SPY close {fmt_px(spy['close'])} {'>' if above else '<='} EMA50 {fmt_px(spy['ema50'])}, "
                         f"RSI {spy['rsi']:.1f}{' (oversold bounce mode)' if oversold and not above else ''}")
        else:
            parts.append("SPY data unavailable (stocks blocked)")
        if btc:
            above = btc["close"] > btc["ema20"]
            fear = bool(fng) and fng["value"] < FNG_EXTREME_FEAR
            crypto_ok = above or fear
            parts.append(f"BTC close {fmt_px(btc['close'])} {'>' if above else '<='} EMA20 {fmt_px(btc['ema20'])}"
                         f"{' (extreme-fear reversal mode)' if fear and not above else ''}")
        else:
            parts.append("BTC data unavailable (crypto blocked)")
        return {"stock_ok": stock_ok, "crypto_ok": crypto_ok, "summary": "; ".join(parts)}

    # --------------------------------------------------------------- Startup
    def validate_assets(self) -> None:
        valid_stocks = []
        for symbol in STOCK_SYMBOLS:
            asset = retry_call(f"get_asset {symbol}", self.trading.get_asset, symbol, attempts=2)
            if asset is None:
                log(f"{symbol}: asset lookup failed; keeping on watchlist (orders will be validated by Alpaca).", "WARN")
                valid_stocks.append(symbol)
                continue
            if getattr(asset, "tradable", False) and getattr(asset, "fractionable", False):
                valid_stocks.append(symbol)
            else:
                log(f"{symbol}: tradable={getattr(asset, 'tradable', None)} fractionable="
                    f"{getattr(asset, 'fractionable', None)} -> removed from trading watchlist.", "WARN")
        self.stock_symbols = valid_stocks
        valid_crypto = []
        for symbol in CRYPTO_SYMBOLS:
            asset = retry_call(f"get_asset {symbol}", self.trading.get_asset, norm_symbol(symbol), attempts=2, quiet=True)
            if asset is not None and not getattr(asset, "tradable", True):
                log(f"{symbol}: not tradable on Alpaca -> removed from trading watchlist.", "WARN")
                continue
            valid_crypto.append(symbol)
        self.crypto_symbols = valid_crypto
        log(f"Tradable watchlist: crypto={self.crypto_symbols} stocks={self.stock_symbols}")

    def fetch_alpaca_positions(self) -> Optional[dict[str, Any]]:
        result = retry_call("get_all_positions", self.trading.get_all_positions, attempts=3)
        if result is None:
            return None
        return {norm_symbol(p.symbol): p for p in result}

    def reconcile(self, alpaca_positions: dict[str, Any], startup: bool = False) -> None:
        positions = self.state["positions"]
        for symbol in list(positions.keys()):
            pos = positions[symbol]
            apos = alpaca_positions.get(norm_symbol(symbol))
            if apos is None:
                age = (now_utc() - (parse_iso(pos.get("entry_time")) or now_utc())).total_seconds()
                if not startup and age < GHOST_GRACE_SECONDS:
                    continue
                last = fnum(pos.get("last_price")) or float(pos["entry_price"])
                log(f"RECONCILE: {symbol} tracked locally but absent on Alpaca (closed externally). "
                    f"Booking exit at last mark {fmt_px(last)} and freeing slot.", "WARN")
                self.book_exit(symbol, float(pos["qty"]), last, "EXTERNAL_CLOSE", full=True)
                continue
            alpaca_qty = fnum(getattr(apos, "qty", None), 0.0) or 0.0
            if 0 < alpaca_qty < float(pos["qty"]) - 1e-9:
                if alpaca_qty < float(pos["qty"]) * 0.98:
                    log(f"RECONCILE: {symbol} Alpaca qty {alpaca_qty} < tracked {pos['qty']}; syncing down.", "WARN")
                pos["qty"] = alpaca_qty
        tracked = {norm_symbol(s) for s in positions}
        watch = {norm_symbol(s) for s in CRYPTO_SYMBOLS + STOCK_SYMBOLS}
        untracked = [s for s in alpaca_positions if s not in tracked and s in watch]
        if startup and untracked:
            log(f"Alpaca holds untracked watchlist positions {untracked}; they are outside the $100 wallet "
                f"and will be skipped for new entries.", "WARN")

    # --------------------------------------------------------------- Orders
    def submit_order(self, request: MarketOrderRequest, client_order_id: str) -> Any:
        try:
            return self.trading.submit_order(request)
        except Exception as exc:  # noqa: BLE001
            log(f"submit_order {request.symbol} {request.side} failed: {str(exc)[:300]}", "WARN")
            time.sleep(2.0)
            try:
                order = self.trading.get_order_by_client_id(client_order_id)
                if order is not None:
                    log(f"Order {client_order_id} was accepted despite the error; continuing.", "WARN")
                    return order
            except Exception:  # noqa: BLE001
                pass
            return None

    def wait_for_fill(self, order_id: Any) -> Optional[tuple[float, float]]:
        deadline = time.time() + ORDER_FILL_TIMEOUT_SEC
        last = None
        terminal = {"canceled", "cancelled", "expired", "rejected", "done_for_day", "stopped", "suspended"}
        while time.time() < deadline:
            order = retry_call("get_order_by_id", self.trading.get_order_by_id, order_id, attempts=2, quiet=True)
            if order is not None:
                last = order
                status = _status_str(order)
                if status == "filled":
                    qty = fnum(order.filled_qty, 0.0) or 0.0
                    price = fnum(order.filled_avg_price, 0.0) or 0.0
                    return (qty, price) if qty > 0 and price > 0 else None
                if status in terminal:
                    break
            time.sleep(1.0)
        if last is not None and _status_str(last) not in terminal and _status_str(last) != "filled":
            log(f"Order {order_id} not fully filled in {ORDER_FILL_TIMEOUT_SEC}s; cancelling remainder.", "WARN")
            retry_call("cancel_order", self.trading.cancel_order_by_id, order_id, attempts=2)
            time.sleep(1.5)
            refreshed = retry_call("get_order_by_id", self.trading.get_order_by_id, order_id, attempts=2)
            last = refreshed or last
        if last is not None:
            qty = fnum(getattr(last, "filled_qty", None), 0.0) or 0.0
            price = fnum(getattr(last, "filled_avg_price", None), 0.0) or 0.0
            if qty > 0 and price > 0:
                log(f"Order {order_id} partially filled: qty={qty} @ {fmt_px(price)}", "WARN")
                return qty, price
            log(f"Order {order_id} ended with status={_status_str(last)} and no fill.", "WARN")
        return None

    def open_position(self, cand: dict[str, Any], decision: AIDecision, model: str) -> bool:
        symbol = cand["symbol"]
        asset_class = asset_class_of(symbol)
        tech = cand["tech"]
        rate = fee_rate_for(asset_class)
        cash = float(self.state["wallet"]["cash"])
        size = floor_dp(min(MAX_POSITION_USD, cash / (1.0 + rate)), 2)
        if size < MIN_ORDER_USD:
            log(f"{symbol}: skip entry, size ${size:.2f} < min ${MIN_ORDER_USD:.2f} (cash ${cash:.2f}).")
            return False
        tif = TimeInForce.GTC if asset_class == "crypto" else TimeInForce.DAY
        coid = f"swing-{norm_symbol(symbol)}-{uuid.uuid4().hex[:12]}"
        request = MarketOrderRequest(symbol=symbol, notional=size, side=OrderSide.BUY,
                                     time_in_force=tif, client_order_id=coid)
        log(f"BUY {symbol}: notional ${size:.2f} ({tif.value}) score={cand['score']:.1f} "
            f"AI conf={decision.confidence} sent={decision.sentiment:+.2f}")
        order = self.submit_order(request, coid)
        if order is None:
            return False
        fill = self.wait_for_fill(order.id)
        if fill is None:
            log(f"BUY {symbol} not filled; no position opened.", "WARN")
            return False
        qty, price = fill
        cost = qty * price
        entry_fee = cost * rate
        stop_pct = max(STOP_MIN_PCT, min(STOP_MAX_PCT, ATR_STOP_MULT * tech["atr_pct"]))
        tp_pct = TP_MULT * stop_pct
        now = now_utc()
        self.state["positions"][symbol] = {
            "symbol": symbol,
            "asset_class": asset_class,
            "qty": qty,
            "entry_price": price,
            "entry_time": iso(now),
            "cost": cost,
            "entry_fee": entry_fee,
            "stop_pct": stop_pct,
            "tp_pct": tp_pct,
            "stop_price": price * (1.0 - stop_pct),
            "tp_price": price * (1.0 + tp_pct),
            "breakeven_armed": False,
            "highest_price": price,
            "last_price": price,
            "review_due": iso(now + timedelta(hours=HOLD_REVIEW_HOURS)),
            "review_count": 0,
            "order_id": str(order.id),
            "atr_pct": tech["atr_pct"],
            "entry_ai_confidence": decision.confidence,
            "entry_ai_model": model,
        }
        self.state["wallet"]["cash"] = cash - cost - entry_fee
        save_state(self.state)
        log(f"OPENED {symbol}: qty={qty:.8g} @ {fmt_px(price)} cost=${cost:.2f} fee=${entry_fee:.4f} "
            f"stop={fmt_px(price * (1 - stop_pct))} (-{stop_pct * 100:.2f}%) "
            f"target={fmt_px(price * (1 + tp_pct))} (+{tp_pct * 100:.2f}%) cash=${self.state['wallet']['cash']:.2f}")
        self.send_telegram(
            f"<b>TRADE OPENED: {html.escape(symbol)}</b>\n"
            f"Entry: <code>{html.escape(fmt_px(price))}</code> | Cost: <code>${cost:.2f}</code>\n"
            f"Stop-Loss: <code>{html.escape(fmt_px(price * (1.0 - stop_pct)))}</code> (-{stop_pct * 100:.2f}%)\n"
            f"Take-Profit: <code>{html.escape(fmt_px(price * (1.0 + tp_pct)))}</code> (+{tp_pct * 100:.2f}%)\n"
            f"Remaining Cash: <code>${self.state['wallet']['cash']:.2f}</code>",
            silent=False,
        )
        return True

    def book_exit(self, symbol: str, qty_closed: float, exit_price: float, reason: str, full: bool) -> None:
        pos = self.state["positions"].get(symbol)
        if pos is None:
            return
        asset_class = pos["asset_class"]
        tracked_qty = float(pos["qty"])
        frac = 1.0 if full or tracked_qty <= 0 else min(1.0, qty_closed / tracked_qty)
        cost_basis = float(pos["cost"]) * frac
        entry_fee = float(pos["entry_fee"]) * frac
        proceeds = qty_closed * exit_price
        exit_fee = proceeds * fee_rate_for(asset_class)
        gross = proceeds - cost_basis
        fees = entry_fee + exit_fee
        net = gross - fees
        wallet = self.state["wallet"]
        wallet["cash"] = float(wallet["cash"]) + proceeds - exit_fee
        wallet["realized_gross_pnl"] = float(wallet["realized_gross_pnl"]) + gross
        wallet["realized_net_pnl"] = float(wallet["realized_net_pnl"]) + net
        wallet["total_est_fees"] = float(wallet["total_est_fees"]) + fees
        wallet["closed_trades"] = int(wallet["closed_trades"]) + 1
        if net >= 0:
            wallet["wins"] = int(wallet["wins"]) + 1
        else:
            wallet["losses"] = int(wallet["losses"]) + 1
        entry_time = parse_iso(pos["entry_time"]) or now_utc()
        hold_hours = (now_utc() - entry_time).total_seconds() / 3600.0
        append_csv(TRADES_CSV, TRADE_FIELDS, {
            "entry_time": pos["entry_time"],
            "exit_time": iso(now_utc()),
            "symbol": symbol,
            "asset_class": asset_class,
            "qty": f"{qty_closed:.8f}",
            "entry_price": f"{float(pos['entry_price']):.8g}",
            "exit_price": f"{exit_price:.8g}",
            "cost_basis": f"{cost_basis:.4f}",
            "proceeds": f"{proceeds:.4f}",
            "gross_pnl": f"{gross:.4f}",
            "est_fees": f"{fees:.4f}",
            "net_pnl": f"{net:.4f}",
            "return_pct": f"{(net / cost_basis * 100.0) if cost_basis > 0 else 0.0:.3f}",
            "hold_hours": f"{hold_hours:.2f}",
            "exit_reason": reason,
            "wallet_cash_after": f"{wallet['cash']:.4f}",
        })
        log(f"CLOSED {symbol} [{reason}] qty={qty_closed:.8g} @ {fmt_px(exit_price)} gross=${gross:+.4f} "
            f"fees=${fees:.4f} net=${net:+.4f} held={hold_hours:.1f}h cash=${wallet['cash']:.2f}")
        remaining_qty = tracked_qty - qty_closed
        if frac >= 0.999 or remaining_qty * exit_price < DUST_USD:
            del self.state["positions"][symbol]
        else:
            pos["qty"] = remaining_qty
            pos["cost"] = float(pos["cost"]) - cost_basis
            pos["entry_fee"] = float(pos["entry_fee"]) - entry_fee
            log(f"{symbol}: partial exit, {remaining_qty:.8g} units still tracked.", "WARN")
        if reason in STOP_EXIT_REASONS:
            until = now_utc() + timedelta(hours=STOP_COOLDOWN_HOURS)
            self.state["cooldowns"][symbol] = iso(until)
            log(f"{symbol}: {STOP_COOLDOWN_HOURS}h cooldown until {iso(until)}")
        save_state(self.state)
        self.send_telegram(
            f"<b>TRADE CLOSED: {html.escape(symbol)}</b> ({html.escape(reason)})\n"
            f"Exit: <code>{html.escape(fmt_px(exit_price))}</code>\n"
            f"Gross P&amp;L: <code>${gross:+.4f}</code> | Fees: <code>${fees:.4f}</code> | Net P&amp;L: <code>${net:+.4f}</code>\n"
            f"Cash: <code>${float(wallet['cash']):.2f}</code> | Record: <code>W{wallet['wins']}/L{wallet['losses']}</code>",
            silent=False,
        )

    def close_position(self, symbol: str, reason: str, alpaca_pos: Any, mark: float) -> bool:
        pos = self.state["positions"].get(symbol)
        if pos is None:
            return False
        asset_class = pos["asset_class"]
        available = fnum(getattr(alpaca_pos, "qty_available", None)) if alpaca_pos is not None else None
        if available is None:
            available = fnum(getattr(alpaca_pos, "qty", None), 0.0) if alpaca_pos is not None else 0.0
        qty = floor_dp(min(float(pos["qty"]), float(available or 0.0)), 6)
        if qty <= 0:
            log(f"{symbol}: nothing available to sell (available={available}); booking as external close.", "WARN")
            self.book_exit(symbol, float(pos["qty"]), mark, "EXTERNAL_CLOSE", full=True)
            return True
        tif = TimeInForce.GTC if asset_class == "crypto" else TimeInForce.DAY
        coid = f"swing-exit-{norm_symbol(symbol)}-{uuid.uuid4().hex[:10]}"
        request = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL,
                                     time_in_force=tif, client_order_id=coid)
        log(f"SELL {symbol}: qty={qty} reason={reason} mark={fmt_px(mark)}")
        order = self.submit_order(request, coid)
        if order is None:
            return False
        fill = self.wait_for_fill(order.id)
        if fill is None:
            log(f"SELL {symbol} not filled; will retry next cycle.", "WARN")
            return False
        filled_qty, exit_price = fill
        self.book_exit(symbol, filled_qty, exit_price, reason, full=filled_qty >= qty * 0.999)
        return True

    # --------------------------------------------------------------- Risk
    def virtual_equity(self) -> float:
        equity = float(self.state["wallet"]["cash"])
        for pos in self.state["positions"].values():
            equity += float(pos["qty"]) * (fnum(pos.get("last_price")) or float(pos["entry_price"]))
        return equity

    def update_risk(self) -> None:
        risk = self.state["risk"]
        equity = self.virtual_equity()
        today = now_utc().strftime("%Y-%m-%d")
        if risk.get("day_date") != today:
            risk["day_date"] = today
            risk["day_start_equity"] = equity
        risk["peak_equity"] = max(float(risk.get("peak_equity", VIRTUAL_WALLET_USD)), equity)
        day_start = float(risk.get("day_start_equity") or equity) or equity
        daily_drop = (day_start - equity) / day_start if day_start > 0 else 0.0
        drawdown = (risk["peak_equity"] - equity) / risk["peak_equity"] if risk["peak_equity"] > 0 else 0.0
        reasons = []
        if daily_drop >= DAILY_LOSS_PAUSE_PCT:
            reasons.append(f"daily equity drop {daily_drop * 100:.2f}% >= {DAILY_LOSS_PAUSE_PCT * 100:.0f}%")
        if drawdown >= MAX_DRAWDOWN_PAUSE_PCT:
            reasons.append(f"drawdown from peak {drawdown * 100:.2f}% >= {MAX_DRAWDOWN_PAUSE_PCT * 100:.0f}%")
        paused = bool(reasons)
        prev_paused = bool(risk.get("entries_paused"))
        if paused != prev_paused:
            log(f"KILL SWITCH {'ENGAGED' if paused else 'RELEASED'}: {'; '.join(reasons) or 'risk back within limits'}",
                "WARN")
        risk["entries_paused"] = paused
        risk["pause_reason"] = "; ".join(reasons)
        risk["last_equity"] = equity
        if paused and not prev_paused:
            self.send_telegram(
                f"<b>KILL SWITCH PAUSED</b>\n"
                f"Reason: {html.escape('; '.join(reasons))}\n"
                f"Equity: <code>${equity:.2f}</code> | Peak: <code>${risk['peak_equity']:.2f}</code>",
                silent=False,
            )

    def in_cooldown(self, symbol: str) -> bool:
        until = parse_iso(self.state["cooldowns"].get(symbol))
        if until is None:
            return False
        if until <= now_utc():
            self.state["cooldowns"].pop(symbol, None)
            return False
        return True

    # --------------------------------------------------------------- Monitor
    def monitor_positions(self, market_open: bool) -> None:
        if not self.state["positions"]:
            return
        alpaca_positions = self.fetch_alpaca_positions()
        if alpaca_positions is None:
            log("Could not fetch Alpaca positions; skipping this monitoring pass.", "WARN")
            return
        self.reconcile(alpaca_positions, startup=False)
        for symbol in list(self.state["positions"].keys()):
            if STOP_REQUESTED:
                return
            pos = self.state["positions"].get(symbol)
            if pos is None:
                continue
            try:
                self._manage_position(symbol, pos, alpaca_positions.get(norm_symbol(symbol)), market_open)
            except Exception as exc:  # noqa: BLE001
                log(f"Error managing {symbol}: {exc}\n{traceback.format_exc()}", "ERROR")

    def _manage_position(self, symbol: str, pos: dict[str, Any], apos: Any, market_open: bool) -> None:
        asset_class = pos["asset_class"]
        price = self.mark_price(symbol, asset_class, apos)
        if price is None or price <= 0:
            log(f"{symbol}: no mark price available this cycle.", "WARN")
            return
        pos["last_price"] = price
        pos["highest_price"] = max(float(pos.get("highest_price", price)), price)
        entry = float(pos["entry_price"])
        gain = price / entry - 1.0
        if asset_class == "stock" and not market_open:
            return
        if gain >= BREAKEVEN_TRIGGER_PCT and float(pos["stop_price"]) < entry * (1.0 + BREAKEVEN_LOCK_PCT):
            pos["stop_price"] = entry * (1.0 + BREAKEVEN_LOCK_PCT)
            pos["breakeven_armed"] = True
            log(f"{symbol}: +{gain * 100:.2f}% -> breakeven trail armed, stop raised to {fmt_px(pos['stop_price'])} "
                f"(+{BREAKEVEN_LOCK_PCT * 100:.0f}%)")
            save_state(self.state)
        if price <= float(pos["stop_price"]):
            reason = "TRAILING_STOP" if float(pos["stop_price"]) >= entry else "STOP_LOSS"
            self.close_position(symbol, reason, apos, price)
            return
        if price >= float(pos["tp_price"]):
            self.close_position(symbol, "TAKE_PROFIT", apos, price)
            return
        review_due = parse_iso(pos.get("review_due"))
        if review_due is not None and now_utc() >= review_due:
            self.weekly_review(symbol, pos, apos, price)

    def weekly_review(self, symbol: str, pos: dict[str, Any], apos: Any, price: float) -> None:
        log(f"{symbol}: 7-day hold review #{int(pos.get('review_count', 0)) + 1} starting.")
        tech = self.get_technicals(symbol, fresh=True)
        if tech is None:
            pos["review_due"] = iso(now_utc() + timedelta(minutes=REVIEW_RETRY_MINUTES))
            log(f"{symbol}: review postponed {REVIEW_RETRY_MINUTES}m (no technical data).", "WARN")
            save_state(self.state)
            return
        trend_intact = tech["close"] > tech["ema50"] and tech["ema20"] > tech["ema50"]
        fng = self.get_fng()
        macro = self.get_fred_macro()
        regime = self.compute_regime(fng)
        consensus = self.analyst_consensus(symbol) if pos["asset_class"] == "stock" else "n/a"
        headlines = self.get_headlines(symbol)
        prompt = self.build_prompt(symbol, tech, macro, fng, consensus, headlines, regime,
                                   context="weekly_review", position=pos, price=price)
        decision, model = self.gemini_analyze(prompt)
        severe = severe_flags(decision.risk_flags) if decision else []
        keep = (decision is not None and decision.decision == "APPROVE"
                and decision.confidence >= AI_REVIEW_MIN_CONFIDENCE and trend_intact and not severe)
        self.log_ai(symbol, "weekly_review", model, decision, None, "EXTEND" if keep else "EXIT")
        if decision is not None:
            flags_str = ", ".join(decision.risk_flags) if decision.risk_flags else "none"
            self.send_telegram(
                f"<b>GATE 3 (7-DAY REVIEW): {html.escape(symbol)}</b> — {html.escape(decision.decision)} "
                f"({'EXTEND' if keep else 'EXIT'})\n"
                f"Confidence: <code>{decision.confidence}</code> | Sentiment: <code>{decision.sentiment:+.2f}</code>\n"
                f"Risk Flags: <code>{html.escape(flags_str)}</code>\n"
                f"Reason: {html.escape(decision.reason)}",
                silent=not keep,
            )
        else:
            self.send_telegram(
                f"<b>GATE 3 (7-DAY REVIEW): {html.escape(symbol)}</b> — VETO (EXIT)\n"
                f"Confidence: <code>0</code> | Sentiment: <code>+0.00</code>\n"
                f"Risk Flags: <code>ai_unavailable</code>\n"
                f"Reason: {html.escape(f'Gemini unavailable ({model}); fail-safe veto.')}",
                silent=True,
            )
        if keep:
            entry = float(pos["entry_price"])
            pos["review_due"] = iso(now_utc() + timedelta(hours=REVIEW_EXTENSION_HOURS))
            pos["review_count"] = int(pos.get("review_count", 0)) + 1
            if price > entry:
                lock = entry + 0.5 * (price - entry)
                if lock > float(pos["stop_price"]):
                    pos["stop_price"] = lock
            log(f"{symbol}: review APPROVED (conf={decision.confidence}); extended {REVIEW_EXTENSION_HOURS}h, "
                f"stop now {fmt_px(pos['stop_price'])}. {decision.reason}")
            save_state(self.state)
        else:
            why = ("trend broken" if not trend_intact else
                   f"AI {decision.decision} conf={decision.confidence} flags={severe or decision.risk_flags}"
                   if decision else f"AI unavailable ({model})")
            log(f"{symbol}: review -> exit ({why}).")
            self.close_position(symbol, "WEEKLY_REVIEW_EXIT", apos, price)

    # --------------------------------------------------------------- Entry scan
    def scan_due(self, market_open: bool) -> bool:
        now = now_utc()
        last = parse_iso(self.state["scan"].get("last_entry_scan"))
        last_stock = parse_iso(self.state["scan"].get("last_stock_scan"))
        if last is None or (now - last).total_seconds() >= ENTRY_SCAN_INTERVAL_SEC:
            return True
        if market_open and (last_stock is None or (now - last_stock).total_seconds() >= ENTRY_SCAN_INTERVAL_SEC):
            return True
        return False

    def run_entry_scan(self, market_open: bool) -> None:
        now = now_utc()
        self.state["scan"]["last_entry_scan"] = iso(now)
        if market_open:
            self.state["scan"]["last_stock_scan"] = iso(now)
        log(f"=== ENTRY SCAN (US market {'OPEN' if market_open else 'CLOSED'}) ===")
        if self.state["risk"].get("entries_paused"):
            log(f"Entries paused by kill switch: {self.state['risk'].get('pause_reason')}", "WARN")
            return
        positions = self.state["positions"]
        free_slots = MAX_OPEN_POSITIONS - len(positions)
        if free_slots <= 0:
            log("All position slots in use; scan skipped.")
            return
        cash = float(self.state["wallet"]["cash"])
        if cash < MIN_ORDER_USD:
            log(f"Virtual cash ${cash:.2f} below minimum order; scan skipped.")
            return
        class_counts = {"crypto": 0, "stock": 0}
        for pos in positions.values():
            class_counts[pos["asset_class"]] = class_counts.get(pos["asset_class"], 0) + 1

        alpaca_positions = self.fetch_alpaca_positions() or {}
        tracked = {norm_symbol(s) for s in positions}
        externally_held = {s for s in alpaca_positions if s not in tracked}

        fng = self.get_fng()
        macro = self.get_fred_macro()
        regime = self.compute_regime(fng)
        log(f"Regime: stocks_ok={regime['stock_ok']} crypto_ok={regime['crypto_ok']} | {regime['summary']}")
        if fng:
            log(f"Crypto Fear & Greed: {fng['value']} ({fng['classification']})")

        universe: list[str] = []
        if regime["crypto_ok"] and class_counts["crypto"] < MAX_PER_ASSET_CLASS:
            universe += self.crypto_symbols
        if market_open and regime["stock_ok"] and class_counts["stock"] < MAX_PER_ASSET_CLASS:
            universe += self.stock_symbols
        universe = [s for s in universe if s not in positions and not self.in_cooldown(s)
                    and norm_symbol(s) not in externally_held]
        if not universe:
            log("No eligible symbols after regime/slot/cooldown filters.")
            return

        # ---- Gate 1
        candidates = []
        for symbol in universe:
            if STOP_REQUESTED:
                return
            tech = self.get_technicals(symbol)
            if tech is None:
                continue
            score, note = technical_score(tech)
            if score is None:
                log(f"G1 reject {symbol}: {note}")
                continue
            log(f"G1 pass {symbol}: score={score:.1f} ({note}) RSI={tech['rsi']:.1f} ATR%={tech['atr_pct'] * 100:.2f}")
            candidates.append({"symbol": symbol, "tech": tech, "score": score})
        candidates.sort(key=lambda c: c["score"], reverse=True)
        top = candidates[:TOP_TECH_CANDIDATES]
        if not top:
            log("Gate 1: no technical candidates this scan.")
            return
        log(f"Gate 1 top candidates: {[(c['symbol'], c['score']) for c in top]}")

        # ---- Gates 2 & 3
        approved = []
        for cand in top:
            if STOP_REQUESTED:
                return
            symbol = cand["symbol"]
            asset_class = asset_class_of(symbol)
            consensus = "n/a"
            if asset_class == "stock":
                has_earnings = self.earnings_within_7d(symbol)
                if has_earnings is None:
                    log(f"G2 veto {symbol}: earnings calendar unavailable (fail-safe).", "WARN")
                    continue
                if has_earnings:
                    dates = self.state["cache"]["earnings"].get(symbol, {}).get("dates", [])
                    log(f"G2 HARD VETO {symbol}: earnings within 7 days {dates}.")
                    continue
                consensus = self.analyst_consensus(symbol)
            headlines = self.get_headlines(symbol)
            prompt = self.build_prompt(symbol, cand["tech"], macro, fng, consensus, headlines, regime, context="entry")
            decision, model = self.gemini_analyze(prompt)
            if decision is None:
                log(f"G3 veto {symbol}: Gemini unavailable ({model}); fail-safe veto.", "WARN")
                self.log_ai(symbol, "entry", model, None, cand["score"], "SKIP_AI_UNAVAILABLE")
                self.send_telegram(
                    f"<b>GATE 3 VETO: {html.escape(symbol)}</b>\n"
                    f"Confidence: <code>0</code> | Sentiment: <code>+0.00</code>\n"
                    f"Risk Flags: <code>ai_unavailable</code>\n"
                    f"Reason: {html.escape(f'Gemini unavailable ({model}); fail-safe veto.')}",
                    silent=True,
                )
                continue
            severe = severe_flags(decision.risk_flags)
            ok = (decision.decision == "APPROVE" and decision.confidence >= AI_MIN_CONFIDENCE
                  and decision.sentiment >= AI_MIN_SENTIMENT and not severe)
            self.log_ai(symbol, "entry", model, decision, cand["score"], "CANDIDATE" if ok else "REJECT")
            flags_str = ", ".join(decision.risk_flags) if decision.risk_flags else "none"
            self.send_telegram(
                f"<b>GATE 3 {html.escape(decision.decision)}: {html.escape(symbol)}</b> ({'PASS' if ok else 'REJECT'})\n"
                f"Confidence: <code>{decision.confidence}</code> | Sentiment: <code>{decision.sentiment:+.2f}</code>\n"
                f"Risk Flags: <code>{html.escape(flags_str)}</code>\n"
                f"Reason: {html.escape(decision.reason)}",
                silent=not ok,
            )
            log(f"G3 {symbol} via {model}: {decision.decision} conf={decision.confidence} "
                f"sent={decision.sentiment:+.2f} flags={decision.risk_flags} -> {'PASS' if ok else 'REJECT'} | "
                f"{decision.reason}")
            if ok:
                cand["decision"], cand["model"] = decision, model
                approved.append(cand)

        # ---- Gate 4
        for cand in approved:
            if STOP_REQUESTED:
                return
            symbol = cand["symbol"]
            asset_class = asset_class_of(symbol)
            counts = {"crypto": 0, "stock": 0}
            for pos in self.state["positions"].values():
                counts[pos["asset_class"]] = counts.get(pos["asset_class"], 0) + 1
            if len(self.state["positions"]) >= MAX_OPEN_POSITIONS:
                log("Position slots filled; remaining approvals skipped.")
                break
            if counts[asset_class] >= MAX_PER_ASSET_CLASS:
                log(f"{symbol}: {asset_class} class limit reached; skipped.")
                continue
            if asset_class == "stock":
                clock = retry_call("get_clock", self.trading.get_clock, attempts=2)
                if clock is None or not getattr(clock, "is_open", False):
                    log(f"{symbol}: market no longer open; skipped.")
                    continue
            self.open_position(cand, cand["decision"], cand["model"])

    # --------------------------------------------------------------- Main loop
    def heartbeat(self, market_open: bool) -> None:
        wallet = self.state["wallet"]
        parts = []
        for symbol, pos in self.state["positions"].items():
            last = fnum(pos.get("last_price")) or float(pos["entry_price"])
            parts.append(f"{symbol} {(last / float(pos['entry_price']) - 1) * 100:+.2f}% "
                         f"(stop {fmt_px(pos['stop_price'])}, tp {fmt_px(pos['tp_price'])})")
        log(f"HEARTBEAT equity=${self.virtual_equity():.2f} cash=${float(wallet['cash']):.2f} "
            f"net_pnl=${float(wallet['realized_net_pnl']):+.2f} fees=${float(wallet['total_est_fees']):.2f} "
            f"trades={wallet['closed_trades']} (W{wallet['wins']}/L{wallet['losses']}) "
            f"market={'open' if market_open else 'closed'} paused={self.state['risk'].get('entries_paused')} "
            f"positions=[{'; '.join(parts) or 'none'}]")

    def startup(self) -> None:
        log("=" * 72)
        log("Multi-asset 1-week swing bot starting (Alpaca PAPER)")
        log(f"DATA_DIR={os.path.abspath(DATA_DIR)} | wallet cap=${VIRTUAL_WALLET_USD:.2f} | "
            f"max positions={MAX_OPEN_POSITIONS} (<= {MAX_PER_ASSET_CLASS}/class) | "
            f"size ${MIN_ORDER_USD:.0f}-${MAX_POSITION_USD:.0f}")
        if not FINNHUB_API_KEY:
            log("FINNHUB_API_KEY not set: stock entries will be vetoed (earnings calendar unavailable).", "WARN")
        if not FRED_API_KEY:
            log("FRED_API_KEY not set: macro context will be marked unavailable.", "WARN")
        account = retry_call("get_account", self.trading.get_account, attempts=3)
        if account is not None:
            log(f"Alpaca paper account status={getattr(account, 'status', '?')} "
                f"equity=${fnum(getattr(account, 'equity', 0), 0.0):,.2f} "
                f"trading_blocked={getattr(account, 'trading_blocked', '?')} (bot uses only its $100 virtual wallet)")
        self.validate_assets()
        alpaca_positions = self.fetch_alpaca_positions()
        if alpaca_positions is not None:
            self.reconcile(alpaca_positions, startup=True)
        else:
            log("Startup reconciliation skipped (positions unavailable); will retry in monitoring loop.", "WARN")
        self.update_risk()
        save_state(self.state)
        self.send_telegram(
            f"<b>BOT STARTED</b> (Alpaca Paper)\n"
            f"Virtual Equity: <code>${self.virtual_equity():.2f}</code> | "
            f"Cash: <code>${float(self.state['wallet']['cash']):.2f}</code> | "
            f"Open Positions: <code>{len(self.state['positions'])}</code>",
            silent=True,
        )

    def cycle(self) -> None:
        clock = retry_call("get_clock", self.trading.get_clock, attempts=3)
        market_open = bool(getattr(clock, "is_open", False)) if clock is not None else False
        self.monitor_positions(market_open)
        self.update_risk()
        if not STOP_REQUESTED and self.scan_due(market_open):
            try:
                self.run_entry_scan(market_open)
            except Exception as exc:  # noqa: BLE001
                log(f"Entry scan error: {exc}\n{traceback.format_exc()}", "ERROR")
            self.update_risk()
        self.heartbeat(market_open)

    def run(self) -> None:
        self.startup()
        while not STOP_REQUESTED:
            started = time.time()
            try:
                self.cycle()
            except Exception as exc:  # noqa: BLE001
                log(f"Unhandled cycle error: {exc}\n{traceback.format_exc()}", "ERROR")
            save_state(self.state)
            remaining = max(5.0, MONITOR_INTERVAL_SEC - (time.time() - started))
            end = time.time() + remaining
            while not STOP_REQUESTED and time.time() < end:
                time.sleep(1.0)
        save_state(self.state)
        log("Bot stopped cleanly; state saved.")


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    missing = [k for k, v in (("ALPACA_API_KEY", ALPACA_API_KEY), ("ALPACA_SECRET_KEY", ALPACA_SECRET_KEY)) if not v]
    if missing:
        log(f"Missing required environment variables: {missing}. Exiting.", "ERROR")
        sys.exit(1)
    while not STOP_REQUESTED:
        try:
            SwingBot().run()
            break
        except Exception as exc:  # noqa: BLE001
            log(f"Fatal bot error: {exc}\n{traceback.format_exc()}\nRestarting in 60s.", "ERROR")
            end = time.time() + 60
            while not STOP_REQUESTED and time.time() < end:
                time.sleep(1.0)


if __name__ == "__main__":
    main()
