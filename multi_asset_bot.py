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
# CONFIGURATION (Fast "Binary-Style" 5-Minute Mode inside $100 Budget)
# =============================================================================
STARTING_BUDGET_USD = 100.00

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

MAX_OPEN_POSITIONS = 3          # Up to 3 fast trades running at once
TRADE_SIZE_USD = 32.00          # Fixed ~$32 stake per trade (3 x $32 = $96)
MIN_ORDER_USD = 12.00

# Binary-style timing & fast exits
HOLD_EXPIRY_MINUTES = 5         # Auto-close every trade after 5 minutes
TAKE_PROFIT_PCT = 0.0080        # +0.80% early win exit
STOP_LOSS_PCT = 0.0050          # -0.50% early stop exit

# Realistic fees
CRYPTO_TAKER_FEE = 0.0025       # 0.25% per side on Tier 1 crypto (0.50% round trip)
STOCK_FEE_RATE = 0.0000         # $0 commission on US stocks

# Fast-test guardrails
DAILY_MAX_LOSS_PCT = 0.10       # Pause new buys if down 10% ($10) in one UTC day
TOTAL_MAX_DRAWDOWN_PCT = 0.25   # Pause new buys if down 25% from peak
LOSS_COOLDOWN_MINUTES = 3       # Short 3-minute cooldown on a symbol after a loss

PRICE_CHECK_SECONDS = 15        # Check live exits & 5-minute expiry every 15s
SCAN_INTERVAL_SECONDS = 60      # Scan 1-minute candles for new entries every 60s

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
    raise SystemExit("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY.")

trading = TradingClient(API_KEY, SECRET_KEY, paper=True)
crypto_data = CryptoHistoricalDataClient()
stock_data = StockHistoricalDataClient(API_KEY, SECRET_KEY)


# =============================================================================
# HELPERS & STATE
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
        "total_gross_pnl": 0.0,
        "total_fees_paid": 0.0,
        "total_net_pnl": 0.0,
        "wins": 0,
        "losses": 0,
        "positions": {},
        "cooldown_until": {},
    }


def load_state() -> dict:
    if STATE_FILE.exists():
        with STATE_FILE.open("r", encoding="utf-8") as f:
            state = json.load(f)
        # Ensure newer keys exist if loading an older bot_state.json
        for k, v in default_state().items():
            state.setdefault(k, v)
        return state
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
        "hold_seconds",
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
    valid = []
    for sym in symbols:
        try:
            asset = trading.get_asset(sym)
            if not asset.tradable:
                continue
            if require_fractionable and not asset.fractionable:
                continue
            valid.append(sym)
        except Exception as exc:
            print(f"  [skip] {sym}: {exc}", flush=True)
    return valid


# =============================================================================
# DATA & INDICATORS (1-MINUTE BARS)
# =============================================================================
def build_fast_df(bar_list: list) -> pd.DataFrame:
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

    df["ema_fast"] = df["close"].ewm(span=5, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=15, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)
    return df


def fetch_fast_candles(
    crypto_syms: list[str], stock_syms: list[str], market_open: bool
) -> dict[str, pd.DataFrame]:
    candles: dict[str, pd.DataFrame] = {}

    if crypto_syms:
        try:
            req = CryptoBarsRequest(
                symbol_or_symbols=crypto_syms,
                timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                start=utc_now() - timedelta(minutes=90),
            )
            bars = crypto_data.get_crypto_bars(req)
            for sym in crypto_syms:
                df = build_fast_df(bars.data.get(sym, []))
                if not df.empty:
                    candles[sym] = df
        except Exception as exc:
            print(f"  [warn] Crypto 1m bars error: {exc}", flush=True)

    if stock_syms and market_open:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=stock_syms,
                timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                start=utc_now() - timedelta(days=5),
                feed=DataFeed.IEX,
            )
            bars = stock_data.get_stock_bars(req)
            for sym in stock_syms:
                df = build_fast_df(bars.data.get(sym, []))
                if not df.empty:
                    candles[sym] = df
        except Exception as exc:
            print(f"  [warn] Stock 1m bars error: {exc}", flush=True)

    return candles


def fetch_position_prices(state: dict, market_open: bool) -> dict[str, float]:
    """
    Uses Alpaca's real position mark price first (avoids stale IEX stock bid dips),
    falling back to latest quotes if needed.
    """
    prices: dict[str, float] = {}
    if not state["positions"]:
        return prices

    # 1. Real Alpaca mark prices for open positions
    try:
        pos_map = {
            p.symbol: float(p.current_price)
            for p in trading.get_all_positions()
            if float(p.current_price) > 0
        }
        for sym in state["positions"]:
            clean = sym.replace("/", "")
            if clean in pos_map:
                prices[sym] = pos_map[clean]
    except Exception as exc:
        print(f"  [warn] Position mark sync error: {exc}", flush=True)

    # 2. Fallback to live quotes for any symbol missing from positions
    missing_crypto = [s for s in state["positions"] if is_crypto(s) and s not in prices]
    if missing_crypto:
        try:
            quotes = crypto_data.get_crypto_latest_quote(
                CryptoLatestQuoteRequest(symbol_or_symbols=missing_crypto)
            )
            for sym, q in quotes.items():
                if q and float(q.bid_price) > 0:
                    prices[sym] = float(q.bid_price)
        except Exception:
            pass

    missing_stocks = [
        s for s in state["positions"] if (not is_crypto(s)) and market_open and s not in prices
    ]
    if missing_stocks:
        try:
            quotes = stock_data.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=missing_stocks, feed=DataFeed.IEX)
            )
            for sym, q in quotes.items():
                if q and float(q.bid_price) > 0:
                    prices[sym] = float(q.bid_price)
        except Exception:
            pass

    return prices


# =============================================================================
# ORDER EXECUTION
# =============================================================================
def wait_for_fill(order_id: str, timeout_sec: int = 20):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        order = trading.get_order_by_id(order_id)
        if order.status == OrderStatus.FILLED:
            return order
        if order.status in (OrderStatus.CANCELED, OrderStatus.REJECTED, OrderStatus.EXPIRED):
            raise RuntimeError(f"Order {order_id} ended with status: {order.status}")
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for order {order_id}.")


def get_alpaca_available_qty(symbol: str) -> float:
    try:
        pos = trading.get_open_position(symbol.replace("/", ""))
        return float(pos.qty_available)
    except APIError:
        return 0.0


def open_trade(state: dict, symbol: str, notional_usd: float) -> None:
    notional_usd = round(notional_usd, 2)
    tif = TimeInForce.GTC if is_crypto(symbol) else TimeInForce.DAY

    print(f"  -> FAST BUY ${notional_usd:.2f} {symbol} (Expiry: {HOLD_EXPIRY_MINUTES}m)...", flush=True)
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

    stop_price = entry_price * (1.0 - STOP_LOSS_PCT)
    take_profit_price = entry_price * (1.0 + TAKE_PROFIT_PCT)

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
    }
    save_state(state)

    print(
        f"  [OPENED] {symbol} @ ${entry_price:,.4f} | Cost: ${actual_cost:.2f} "
        f"| SL: ${stop_price:,.4f} (-{STOP_LOSS_PCT*100:.2f}%) "
        f"| TP: ${take_profit_price:,.4f} (+{TAKE_PROFIT_PCT*100:.2f}%)",
        flush=True,
    )


def close_trade(state: dict, symbol: str, reason: str, live_price: float) -> None:
    pos = state["positions"][symbol]
    tracked_qty = float(pos["qty"])
    available_qty = get_alpaca_available_qty(symbol)

    raw_sell = min(tracked_qty, available_qty)
    sell_qty = math.floor(raw_sell * 1_000_000) / 1_000_000
    tif = TimeInForce.GTC if is_crypto(symbol) else TimeInForce.DAY

    if sell_qty <= 0:
        print(f"  [warn] No Alpaca qty found for {symbol}; closing locally.", flush=True)
        exit_price = live_price
    else:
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

    opened_at = datetime.fromisoformat(pos["opened_at"])
    hold_seconds = int((utc_now() - opened_at).total_seconds())

    entry_price = float(pos["entry_price"])
    cost_usd = float(pos["cost_usd"])
    fee_rate = CRYPTO_TAKER_FEE if is_crypto(symbol) else STOCK_FEE_RATE

    gross_pnl = (exit_price - entry_price) * tracked_qty
    est_fees = (cost_usd + (exit_price * tracked_qty)) * fee_rate
    net_pnl = gross_pnl - est_fees

    state["cash"] = round(state["cash"] + cost_usd + net_pnl, 4)
    state["total_gross_pnl"] = round(state["total_gross_pnl"] + gross_pnl, 4)
    state["total_fees_paid"] = round(state["total_fees_paid"] + est_fees, 4)
    state["total_net_pnl"] = round(state["total_net_pnl"] + net_pnl, 4)

    if net_pnl >= 0:
        state["wins"] += 1
        outcome = "WIN"
    else:
        state["losses"] += 1
        outcome = "LOSS"
        state["cooldown_until"][symbol] = (
            utc_now() + timedelta(minutes=LOSS_COOLDOWN_MINUTES)
        ).isoformat()

    asset_type = pos.get("asset_type", "crypto" if is_crypto(symbol) else "stock")
    del state["positions"][symbol]
    save_state(state)

    log_closed_trade(
        {
            "closed_at_utc": utc_now().isoformat(),
            "symbol": symbol,
            "asset_type": asset_type,
            "reason": reason,
            "hold_seconds": hold_seconds,
            "entry_price": round(entry_price, 6),
            "exit_price": round(exit_price, 6),
            "qty": round(tracked_qty, 8),
            "cost_usd": round(cost_usd, 2),
            "gross_pnl_usd": round(gross_pnl, 4),
            "est_fees_usd": round(est_fees, 4),
            "net_pnl_usd": round(net_pnl, 4),
            "new_cash_usd": round(state["cash"], 2),
        }
    )

    print(
        f"  [{outcome} - {reason}] {symbol} ({hold_seconds}s) | Exit: ${exit_price:,.4f} "
        f"| Gross: ${gross_pnl:+.3f} | Fees: -${est_fees:.3f} | Net: ${net_pnl:+.3f} "
        f"| Cash: ${state['cash']:.2f}",
        flush=True,
    )


# =============================================================================
# STRATEGY & MAIN LOOP
# =============================================================================
def compute_virtual_equity(state: dict, prices: dict[str, float]) -> float:
    open_val = sum(
        float(pos["qty"]) * prices.get(sym, float(pos["entry_price"]))
        for sym, pos in state["positions"].items()
    )
    return state["cash"] + open_val


def in_cooldown(state: dict, symbol: str) -> bool:
    until_iso = state["cooldown_until"].get(symbol)
    return bool(until_iso and utc_now() < datetime.fromisoformat(until_iso))


def evaluate_fast_signal(df: pd.DataFrame) -> tuple[bool, float]:
    """
    Fast 1-minute momentum burst on the last closed bar:
      - EMA(5) > EMA(15)
      - Green candle (close > open)
      - RSI(14) between 52 and 72 (pushing higher, not overextended)
    """
    if len(df) < 25:
        return False, 0.0

    bar = df.iloc[-2]
    close = float(bar["close"])
    open_p = float(bar["open"])
    ema_fast = float(bar["ema_fast"])
    ema_slow = float(bar["ema_slow"])
    rsi = float(bar["rsi"])

    if ema_slow <= 0:
        return False, 0.0

    ok = (ema_fast > ema_slow) and (close > open_p) and (52.0 <= rsi <= 72.0)
    score = (ema_fast - ema_slow) / ema_slow
    return ok, score


def main() -> None:
    account = trading.get_account()
    valid_crypto = validate_symbols(CRYPTO_SYMBOLS, require_fractionable=False)
    valid_stocks = validate_symbols(STOCK_SYMBOLS, require_fractionable=True)

    print("=" * 78, flush=True)
    print(f"Alpaca Paper FAST BINARY-STYLE MODE | Status: {account.status}", flush=True)
    print(
        f"Budget: ${STARTING_BUDGET_USD:.2f} | Stake: ${TRADE_SIZE_USD:.2f} "
        f"| Expiry: {HOLD_EXPIRY_MINUTES}m | TP: +{TAKE_PROFIT_PCT*100:.2f}% | SL: -{STOP_LOSS_PCT*100:.2f}%",
        flush=True,
    )
    print(f"Crypto ({len(valid_crypto)}): {', '.join(valid_crypto)}", flush=True)
    print(f"Stocks ({len(valid_stocks)}): {', '.join(valid_stocks)}", flush=True)
    print("=" * 78, flush=True)

    state = load_state()
    last_scan_ts = 0.0

    while True:
        try:
            clock = trading.get_clock()
            market_open = bool(clock.is_open)
            prices = fetch_position_prices(state, market_open)
            equity = compute_virtual_equity(state, prices)

            if state["day"] != today_str():
                state["day"] = today_str()
                state["day_start_equity"] = equity
            if equity > state["peak_equity"]:
                state["peak_equity"] = equity
            save_state(state)

            total_trades = state["wins"] + state["losses"]
            win_rate = (state["wins"] / total_trades * 100.0) if total_trades > 0 else 0.0

            print(
                f"\n[{utc_now().strftime('%H:%M:%S')} UTC] "
                f"Mkt:{'OPEN' if market_open else 'CLOSED'} | Eq:${equity:.2f} | Cash:${state['cash']:.2f} "
                f"| Open:{len(state['positions'])}/{MAX_OPEN_POSITIONS} "
                f"| W/L:{state['wins']}/{state['losses']} ({win_rate:.0f}%) "
                f"| Gross:${state['total_gross_pnl']:+.2f} Fees:-${state['total_fees_paid']:.2f} "
                f"Net:${state['total_net_pnl']:+.2f}",
                flush=True,
            )

            # 1. CHECK OPEN TRADES EVERY 15s (TP / SL / 5-MINUTE EXPIRY)
            now = utc_now()
            for sym in list(state["positions"].keys()):
                if not is_crypto(sym) and not market_open:
                    print(f"  [HOLD] {sym} | Waiting for US market open.", flush=True)
                    continue

                pos = state["positions"][sym]
                price = prices.get(sym, float(pos["entry_price"]))
                entry = float(pos["entry_price"])
                pct = (price - entry) / entry

                opened_at = datetime.fromisoformat(pos["opened_at"])
                elapsed_sec = int((now - opened_at).total_seconds())
                remaining_sec = max(0, HOLD_EXPIRY_MINUTES * 60 - elapsed_sec)

                if price >= float(pos["take_profit_price"]):
                    close_trade(state, sym, "TAKE_PROFIT", price)
                elif price <= float(pos["stop_price"]):
                    close_trade(state, sym, "STOP_LOSS", price)
                elif elapsed_sec >= HOLD_EXPIRY_MINUTES * 60:
                    close_trade(state, sym, "TIME_EXPIRY", price)
                else:
                    print(
                        f"  [LIVE] {sym} @ ${price:,.4f} ({pct*100:+.2f}%) | Time left: {remaining_sec}s",
                        flush=True,
                    )

            # 2. SCAN FOR NEW 1-MINUTE ENTRIES EVERY 60s
            daily_ret = (equity - state["day_start_equity"]) / state["day_start_equity"]
            total_dd = (state["peak_equity"] - equity) / state["peak_equity"]

            if daily_ret <= -DAILY_MAX_LOSS_PCT:
                print(f"  [PAUSED] Daily loss limit hit ({daily_ret*100:.2f}%).", flush=True)
            elif total_dd >= TOTAL_MAX_DRAWDOWN_PCT:
                print(f"  [PAUSED] Max drawdown hit ({total_dd*100:.2f}%).", flush=True)
            elif (
                len(state["positions"]) < MAX_OPEN_POSITIONS
                and (time.time() - last_scan_ts) >= SCAN_INTERVAL_SECONDS
            ):
                last_scan_ts = time.time()
                candles = fetch_fast_candles(valid_crypto, valid_stocks, market_open)
                watchlist = list(valid_crypto) + (list(valid_stocks) if market_open else [])
                candidates = []

                for sym in watchlist:
                    if sym in state["positions"] or sym not in candles or in_cooldown(state, sym):
                        continue
                    ok, score = evaluate_fast_signal(candles[sym])
                    if ok:
                        candidates.append((score, sym))

                candidates.sort(reverse=True, key=lambda x: x[0])

                if not candidates:
                    print(f"  [SCAN] Checked {len(watchlist)} assets (1m) -> no setups.", flush=True)
                else:
                    for _, sym in candidates:
                        if len(state["positions"]) >= MAX_OPEN_POSITIONS:
                            break
                        stake = min(TRADE_SIZE_USD, state["cash"])
                        if stake >= MIN_ORDER_USD:
                            open_trade(state, sym, stake)
                        else:
                            break

        except KeyboardInterrupt:
            print("\nBot stopped safely.", flush=True)
            break
        except Exception as exc:
            print(f"  [error] Loop error: {exc}", flush=True)

        try:
            time.sleep(PRICE_CHECK_SECONDS)
        except KeyboardInterrupt:
            print("\nBot stopped safely.", flush=True)
            break


if __name__ == "__main__":
    main()