import csv
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import (
    CryptoBarsRequest,
    CryptoLatestQuoteRequest,
    StockBarsRequest,
    StockLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderStatus, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

# =============================================================================
# CONFIGURATION (Strict $100 Multi-Asset Simulation)
# =============================================================================
STARTING_BUDGET_USD = 100.00

# 24/7 Crypto pairs (validated automatically at startup against Alpaca)
CRYPTO_SYMBOLS = [
    "BTC/USD",
    "ETH/USD",
    "SOL/USD",
    "LINK/USD",
    "AVAX/USD",
    "LTC/USD",
    "DOGE/USD",
    "UNI/USD",
]

# US Stocks & ETFs (traded automatically only when US market is open)
STOCK_SYMBOLS = [
    "SPY",
    "QQQ",
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "TSLA",
]

MAX_OPEN_POSITIONS = 3          # Hold up to 3 positions at once inside $100
MAX_POSITION_USD = 32.00        # Max $32 per trade (3 x $32 = $96 + $4 buffer)
MIN_ORDER_USD = 12.00           # Safely above Alpaca's crypto minimum
RISK_PER_TRADE_PCT = 0.02       # Plan to risk ~$2 per trade

CRYPTO_TAKER_FEE = 0.0025       # 0.25% entry-tier taker fee per side on crypto
STOCK_FEE_RATE = 0.0000         # $0 commission on US stocks (spread still applies)

MIN_STOP_PCT = 0.012            # 1.2% minimum stop-loss distance
MAX_STOP_PCT = 0.030            # 3.0% maximum stop-loss distance
REWARD_TO_RISK = 2.0            # Target 2x the stop distance
BREAKEVEN_TRIGGER_PCT = 0.015   # Arm trailing stop once up 1.5%
BREAKEVEN_LOCK_PCT = 0.006      # Lock in +0.6% (covers crypto round-trip fees)

DAILY_MAX_LOSS_PCT = 0.05       # Pause new buys if down 5% ($5) in one UTC day
TOTAL_MAX_DRAWDOWN_PCT = 0.15   # Pause new buys if down 15% from peak equity
LOSS_COOLDOWN_MINUTES = 60      # Wait 60 min on a symbol after a stop-loss

BAR_MINUTES = 15                # 15-minute candles
LOOP_INTERVAL_SECONDS = 60      # Check live prices & signals every 60 seconds

# Supports Railway Volumes by setting DATA_DIR=/data in environment variables
DATA_DIR = Path(os.environ.get("DATA_DIR", "."))
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = DATA_DIR / "bot_state.json"
TRADES_CSV = DATA_DIR / "trades.csv"

# =============================================================================
# ALPACA CLIENTS (Paper Only)
# =============================================================================
API_KEY = os.environ.get("ALPACA_API_KEY")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")

if not API_KEY or not SECRET_KEY:
    raise SystemExit(
        "Missing API keys. Set ALPACA_API_KEY and ALPACA_SECRET_KEY first."
    )

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
crypto_data = CryptoHistoricalDataClient()
stock_data = StockHistoricalDataClient(API_KEY, SECRET_KEY)


# =============================================================================
# HELPERS & STATE MANAGEMENT
# =============================================================================
def is_crypto(symbol: str) -> bool:
    return "/" in symbol


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def today_str() -> str:
    return utc_now().strftime("%Y-%m-%d")


def default_state() -> dict:
    return {
        "starting_budget": STARTING_BUDGET_USD,
        "cash": STARTING_BUDGET_USD,
        "peak_equity": STARTING_BUDGET_USD,
        "day": today_str(),
        "day_start_equity": STARTING_BUDGET_USD,
        "total_fees_paid": 0.0,
        "wins": 0,
        "losses": 0,
        "positions": {},
        "cooldown_until": {},
    }


def load_state() -> dict:
    if STATE_FILE.exists():
        with STATE_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)
    state = default_state()
    save_state(state)
    return state


def save_state(state: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    tmp.replace(STATE_FILE)


def log_closed_trade(row: dict) -> None:
    headers = [
        "closed_at_utc",
        "symbol",
        "asset_type",
        "reason",
        "entry_price",
        "exit_price",
        "qty",
        "cost_usd",
        "gross_pnl_usd",
        "est_fees_usd",
        "net_pnl_usd",
        "new_cash_usd",
    ]
    file_exists = TRADES_CSV.exists()
    with TRADES_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def validate_symbols(symbols: list[str], require_fractionable: bool = False) -> list[str]:
    """Filters out any symbols that are untradable or non-fractionable on Alpaca."""
    valid = []
    for sym in symbols:
        try:
            asset = trading.get_asset(sym)
            if not asset.tradable:
                print(f"  [skip] {sym} is not tradable on Alpaca.", flush=True)
                continue
            if require_fractionable and not asset.fractionable:
                print(f"  [skip] {sym} is not fractionable on Alpaca.", flush=True)
                continue
            valid.append(sym)
        except Exception as exc:
            print(f"  [skip] {sym} validation failed: {exc}", flush=True)
    return valid


# =============================================================================
# BATCH MARKET DATA & INDICATORS
# =============================================================================
def build_indicator_df(bar_list: list) -> pd.DataFrame:
    if not bar_list:
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "timestamp": b.timestamp,
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": float(b.volume),
            }
            for b in bar_list
        ]
    ).sort_values("timestamp").reset_index(drop=True)

    df["ema_fast"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    return df


def fetch_batch_data(
    crypto_syms: list[str], stock_syms: list[str], market_open: bool
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Fetches candles and live bid prices in batched API calls."""
    candles: dict[str, pd.DataFrame] = {}
    live_bids: dict[str, float] = {}

    # 1. Crypto (24/7)
    if crypto_syms:
        try:
            req = CryptoBarsRequest(
                symbol_or_symbols=crypto_syms,
                timeframe=TimeFrame(BAR_MINUTES, TimeFrameUnit.Minute),
                start=utc_now() - timedelta(hours=36),
            )
            bars = crypto_data.get_crypto_bars(req)
            for sym in crypto_syms:
                df = build_indicator_df(bars.data.get(sym, []))
                if not df.empty:
                    candles[sym] = df
                    live_bids[sym] = float(df.iloc[-1]["close"])

            quotes = crypto_data.get_crypto_latest_quote(
                CryptoLatestQuoteRequest(symbol_or_symbols=crypto_syms)
            )
            for sym, q in quotes.items():
                if q and float(q.bid_price) > 0:
                    live_bids[sym] = float(q.bid_price)
        except Exception as exc:
            print(f"  [warn] Crypto data fetch error: {exc}", flush=True)

    # 2. Stocks & ETFs (only when US market is open, or for held stock positions)
    if stock_syms and market_open:
        try:
            # 10-day lookback guarantees 55+ closed 15m bars even after 3-day weekends
            req = StockBarsRequest(
                symbol_or_symbols=stock_syms,
                timeframe=TimeFrame(BAR_MINUTES, TimeFrameUnit.Minute),
                start=utc_now() - timedelta(days=10),
                feed=DataFeed.IEX,
            )
            bars = stock_data.get_stock_bars(req)
            for sym in stock_syms:
                df = build_indicator_df(bars.data.get(sym, []))
                if not df.empty:
                    candles[sym] = df
                    live_bids[sym] = float(df.iloc[-1]["close"])

            quotes = stock_data.get_stock_latest_quote(
                StockLatestQuoteRequest(
                    symbol_or_symbols=stock_syms,
                    feed=DataFeed.IEX,
                )
            )
            for sym, q in quotes.items():
                if q and float(q.bid_price) > 0:
                    live_bids[sym] = float(q.bid_price)
        except Exception as exc:
            print(f"  [warn] Stock data fetch error: {exc}", flush=True)

    return candles, live_bids


# =============================================================================
# ORDER EXECUTION
# =============================================================================
def wait_for_fill(order_id: str, timeout_sec: int = 25):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        order = trading.get_order_by_id(order_id)
        if order.status == OrderStatus.FILLED:
            return order
        if order.status in (
            OrderStatus.CANCELED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        ):
            raise RuntimeError(f"Order {order_id} ended with status: {order.status}")
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for order {order_id} to fill.")


def get_alpaca_available_qty(symbol: str) -> float:
    clean_symbol = symbol.replace("/", "")
    try:
        pos = trading.get_open_position(clean_symbol)
        return float(pos.qty_available)
    except APIError:
        return 0.0


def open_trade(
    state: dict,
    symbol: str,
    notional_usd: float,
    stop_pct: float,
    current_equity: float,
) -> None:
    notional_usd = round(notional_usd, 2)
    tif = TimeInForce.GTC if is_crypto(symbol) else TimeInForce.DAY

    print(f"  -> Submitting PAPER BUY ${notional_usd:.2f} of {symbol} ({tif.value})...", flush=True)
    order = trading.submit_order(
        MarketOrderRequest(
            symbol=symbol,
            notional=notional_usd,
            side=OrderSide.BUY,
            time_in_force=tif,
        )
    )
    filled = wait_for_fill(str(order.id))
    entry_price = float(filled.filled_avg_price)
    filled_qty = float(filled.filled_qty)
    actual_cost = entry_price * filled_qty

    stop_price = entry_price * (1.0 - stop_pct)
    take_profit_price = entry_price * (1.0 + stop_pct * REWARD_TO_RISK)

    state["cash"] = round(state["cash"] - actual_cost, 4)
    state["positions"][symbol] = {
        "order_id": str(filled.id),
        "asset_type": "crypto" if is_crypto(symbol) else "stock",
        "opened_at": utc_now().isoformat(),
        "entry_price": entry_price,
        "qty": filled_qty,
        "cost_usd": actual_cost,
        "stop_price": stop_price,
        "take_profit_price": take_profit_price,
        "breakeven_armed": False,
    }
    save_state(state)

    print(
        f"  [OPENED] {symbol} | Qty: {filled_qty:.6f} @ ${entry_price:,.2f} "
        f"| Cost: ${actual_cost:.2f} | SL: ${stop_price:,.2f} | TP: ${take_profit_price:,.2f} "
        f"| Equity: ${current_equity:.2f}",
        flush=True,
    )


def close_trade(state: dict, symbol: str, reason: str, live_bid: float) -> None:
    pos = state["positions"][symbol]
    tracked_qty = float(pos["qty"])
    available_qty = get_alpaca_available_qty(symbol)

    # Floor to 6 decimals so rounding never exceeds Alpaca's available qty
    raw_sell = min(tracked_qty, available_qty)
    sell_qty = math.floor(raw_sell * 1_000_000) / 1_000_000
    tif = TimeInForce.GTC if is_crypto(symbol) else TimeInForce.DAY

    if sell_qty <= 0:
        print(f"  [warn] No live Alpaca qty for {symbol}; clearing local state.", flush=True)
        exit_price = live_bid
    else:
        print(f"  -> Submitting PAPER SELL {sell_qty:.6f} {symbol} ({reason})...", flush=True)
        order = trading.submit_order(
            MarketOrderRequest(
                symbol=symbol,
                qty=sell_qty,
                side=OrderSide.SELL,
                time_in_force=tif,
            )
        )
        filled = wait_for_fill(str(order.id))
        exit_price = float(filled.filled_avg_price)

    entry_price = float(pos["entry_price"])
    cost_usd = float(pos["cost_usd"])
    fee_rate = CRYPTO_TAKER_FEE if is_crypto(symbol) else STOCK_FEE_RATE

    gross_pnl = (exit_price - entry_price) * tracked_qty
    est_fees = (cost_usd + (exit_price * tracked_qty)) * fee_rate
    net_pnl = gross_pnl - est_fees

    state["cash"] = round(state["cash"] + cost_usd + net_pnl, 4)
    state["total_fees_paid"] = round(state["total_fees_paid"] + est_fees, 4)

    if net_pnl >= 0:
        state["wins"] += 1
    else:
        state["losses"] += 1
        cooldown_end = utc_now() + timedelta(minutes=LOSS_COOLDOWN_MINUTES)
        state["cooldown_until"][symbol] = cooldown_end.isoformat()

    asset_type = pos.get("asset_type", "crypto" if is_crypto(symbol) else "stock")
    del state["positions"][symbol]
    save_state(state)

    log_closed_trade(
        {
            "closed_at_utc": utc_now().isoformat(),
            "symbol": symbol,
            "asset_type": asset_type,
            "reason": reason,
            "entry_price": round(entry_price, 4),
            "exit_price": round(exit_price, 4),
            "qty": round(tracked_qty, 8),
            "cost_usd": round(cost_usd, 2),
            "gross_pnl_usd": round(gross_pnl, 4),
            "est_fees_usd": round(est_fees, 4),
            "net_pnl_usd": round(net_pnl, 4),
            "new_cash_usd": round(state["cash"], 2),
        }
    )

    print(
        f"  [CLOSED] {symbol} ({reason}) | Exit: ${exit_price:,.2f} "
        f"| Gross: ${gross_pnl:+.2f} | Fees: -${est_fees:.2f} "
        f"| Net: ${net_pnl:+.2f} | Cash: ${state['cash']:.2f}",
        flush=True,
    )


# =============================================================================
# STRATEGY & RISK MANAGEMENT
# =============================================================================
def compute_virtual_equity(state: dict, live_bids: dict[str, float]) -> float:
    open_value = 0.0
    for sym, pos in state["positions"].items():
        price = live_bids.get(sym, pos["entry_price"])
        open_value += float(pos["qty"]) * price
    return state["cash"] + open_value


def in_cooldown(state: dict, symbol: str) -> bool:
    until_iso = state["cooldown_until"].get(symbol)
    if not until_iso:
        return False
    return utc_now() < datetime.fromisoformat(until_iso)


def evaluate_signal(df: pd.DataFrame) -> tuple[bool, float, float]:
    """
    Returns (should_buy, stop_pct, trend_score) on the last CLOSED 15m candle.
    """
    if len(df) < 55:
        return False, 0.0, 0.0

    bar = df.iloc[-2]
    close = float(bar["close"])
    ema_fast = float(bar["ema_fast"])
    ema_slow = float(bar["ema_slow"])
    rsi = float(bar["rsi"])
    atr = float(bar["atr"])

    if np.isnan(atr) or close <= 0 or ema_slow <= 0:
        return False, 0.0, 0.0

    raw_stop_pct = (1.5 * atr) / close
    stop_pct = max(MIN_STOP_PCT, min(MAX_STOP_PCT, raw_stop_pct))

    trend_ok = ema_fast > ema_slow
    momentum_ok = close > ema_fast
    rsi_ok = 48.0 <= rsi <= 68.0
    trend_score = (ema_fast - ema_slow) / ema_slow

    return (trend_ok and momentum_ok and rsi_ok), stop_pct, trend_score


def size_position(equity: float, available_cash: float, stop_pct: float) -> float:
    risk_dollars = equity * RISK_PER_TRADE_PCT
    target_notional = risk_dollars / stop_pct
    capped = min(target_notional, MAX_POSITION_USD, available_cash)
    return capped if capped >= MIN_ORDER_USD else 0.0


# =============================================================================
# MAIN CYCLE
# =============================================================================
def run_cycle(state: dict, crypto_syms: list[str], stock_syms: list[str]) -> None:
    clock = trading.get_clock()
    market_open = bool(clock.is_open)

    candles, live_bids = fetch_batch_data(crypto_syms, stock_syms, market_open)
    equity = compute_virtual_equity(state, live_bids)

    if state["day"] != today_str():
        state["day"] = today_str()
        state["day_start_equity"] = equity

    if equity > state["peak_equity"]:
        state["peak_equity"] = equity
    save_state(state)

    daily_return = (equity - state["day_start_equity"]) / state["day_start_equity"]
    total_drawdown = (state["peak_equity"] - equity) / state["peak_equity"]

    print(
        f"\n[{utc_now().strftime('%Y-%m-%d %H:%M:%S')} UTC] "
        f"US Market: {'OPEN' if market_open else 'CLOSED'} | "
        f"Equity: ${equity:.2f} | Cash: ${state['cash']:.2f} | "
        f"Open: {len(state['positions'])}/{MAX_OPEN_POSITIONS} | "
        f"W/L: {state['wins']}/{state['losses']} | Fees: ${state['total_fees_paid']:.2f}",
        flush=True,
    )

    # 1. MANAGE OPEN POSITIONS
    for sym in list(state["positions"].keys()):
        # Skip managing stock positions while US market is closed
        if not is_crypto(sym) and not market_open:
            print(f"  [HOLD] {sym} | Waiting for US market open.", flush=True)
            continue
        if sym not in live_bids:
            continue

        pos = state["positions"][sym]
        bid = live_bids[sym]
        entry = float(pos["entry_price"])
        unrealized_pct = (bid - entry) / entry

        if not pos["breakeven_armed"] and unrealized_pct >= BREAKEVEN_TRIGGER_PCT:
            new_stop = entry * (1.0 + BREAKEVEN_LOCK_PCT)
            if new_stop > pos["stop_price"]:
                pos["stop_price"] = new_stop
                pos["breakeven_armed"] = True
                save_state(state)
                print(
                    f"  [TRAIL] {sym} up {unrealized_pct*100:.2f}% -> SL moved to ${new_stop:,.2f}",
                    flush=True,
                )

        if bid <= pos["stop_price"]:
            reason = "TRAILING_STOP" if pos["breakeven_armed"] else "STOP_LOSS"
            close_trade(state, sym, reason, bid)
        elif bid >= pos["take_profit_price"]:
            close_trade(state, sym, "TAKE_PROFIT", bid)
        else:
            df = candles.get(sym)
            if df is not None and len(df) >= 55:
                bar = df.iloc[-2]
                if float(bar["ema_fast"]) < float(bar["ema_slow"]):
                    close_trade(state, sym, "TREND_REVERSAL", bid)
                    continue
            print(
                f"  [HOLD] {sym} | Bid: ${bid:,.2f} ({unrealized_pct*100:+.2f}%) "
                f"| SL: ${pos['stop_price']:,.2f} | TP: ${pos['take_profit_price']:,.2f}",
                flush=True,
            )

    # 2. RISK KILL SWITCHES
    if daily_return <= -DAILY_MAX_LOSS_PCT:
        print(f"  [PAUSED] Daily loss limit hit ({daily_return*100:.2f}%).", flush=True)
        return
    if total_drawdown >= TOTAL_MAX_DRAWDOWN_PCT:
        print(f"  [PAUSED] Max drawdown hit ({total_drawdown*100:.2f}%).", flush=True)
        return
    if len(state["positions"]) >= MAX_OPEN_POSITIONS:
        return

    # 3. SCAN ALL ACTIVE SYMBOLS & RANK BEST SIGNALS
    active_watchlist = list(crypto_syms) + (list(stock_syms) if market_open else [])
    candidates = []

    for sym in active_watchlist:
        if sym in state["positions"] or sym not in candles or in_cooldown(state, sym):
            continue
        should_buy, stop_pct, score = evaluate_signal(candles[sym])
        if should_buy:
            candidates.append((score, sym, stop_pct))

    if not candidates:
        print(f"  [SCAN] Checked {len(active_watchlist)} assets -> no buy setups.", flush=True)
        return

    # Pick strongest trend setups first
    candidates.sort(reverse=True, key=lambda x: x[0])

    for score, sym, stop_pct in candidates:
        if len(state["positions"]) >= MAX_OPEN_POSITIONS:
            break
        notional = size_position(equity, state["cash"], stop_pct)
        if notional >= MIN_ORDER_USD:
            open_trade(state, sym, notional, stop_pct, equity)
        else:
            print(f"  [SKIP] {sym} signal found, but cash (${state['cash']:.2f}) below min order.", flush=True)
            break


def main() -> None:
    account = trading.get_account()
    valid_crypto = validate_symbols(CRYPTO_SYMBOLS, require_fractionable=False)
    valid_stocks = validate_symbols(STOCK_SYMBOLS, require_fractionable=True)

    print("=" * 74, flush=True)
    print(f"Alpaca Paper Connected | Status: {account.status}", flush=True)
    print(f"Virtual Budget Cap: ${STARTING_BUDGET_USD:.2f} | Max Concurrent Positions: {MAX_OPEN_POSITIONS}", flush=True)
    print(f"Crypto ({len(valid_crypto)}): {', '.join(valid_crypto)}", flush=True)
    print(f"Stocks ({len(valid_stocks)}): {', '.join(valid_stocks)}", flush=True)
    print("=" * 74, flush=True)

    state = load_state()

    while True:
        try:
            run_cycle(state, valid_crypto, valid_stocks)
        except KeyboardInterrupt:
            print("\nBot stopped safely. State saved.", flush=True)
            break
        except Exception as exc:
            print(f"  [error] Cycle failed: {exc}", flush=True)

        try:
            time.sleep(LOOP_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            print("\nBot stopped safely. State saved.", flush=True)
            break


if __name__ == "__main__":
    main()