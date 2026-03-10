"""
alpaca_options_trader.py — v2.0
================================
Merges the original AlpacaOptionsTrader interface (required by server_combined.py)
with InstitutionalOptionsExecutor features:

NEW FROM InstitutionalOptionsExecutor:
  - Structured audit log table + _audit() method (every order/fill/error persisted)
  - Duplicate trade guard via active_trade_keys set
  - Full risk engine: per-trade cap, portfolio risk cap, margin utilization, drawdown CB
  - Startup reconciliation: detects Alpaca positions not in local ledger
  - Order monitoring task: marks FILLED / logs timeout after 60s
  - _compute_credit() with minimum credit floor ($0.30)
  - DB trades table as authoritative ledger (replaces in-memory trade_log)
  - RiskError / ExecutionError typed exceptions

KEPT FROM original AlpacaOptionsTrader:
  - All public method signatures used by server_combined.py
  - get_account(), get_open_positions(), close_position()
  - place_credit_spread() / place_single_leg() keyword-arg signatures
  - execute_from_signal() auto-trade helper
  - start_order_stream() WebSocket order updates
  - in-memory trade_log list (still populated for /api/alpaca/trades endpoint)
  - is_paper property
"""

import os
import json
import uuid
import asyncio
import sqlite3
import logging
import threading
from datetime import datetime, timedelta, timezone, date
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

# Market hours (ET timezone — works with both pytz and stdlib zoneinfo)
try:
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
except ImportError:
    try:
        import pytz
        _ET = pytz.timezone("America/New_York")
    except ImportError:
        _ET = None  # fallback: assume market open (safe for paper trading)

logger = logging.getLogger("enhanced-engine")


# ── Typed exceptions (from InstitutionalOptionsExecutor) ──────────────────────
class RiskError(Exception):
    """Raised when a proposed trade violates a risk rule."""

class ExecutionError(Exception):
    """Raised when order submission fails or is blocked."""


# ─────────────────────────────────────────────────────────────────────────────
class AlpacaOptionsTrader:
    """
    Production-grade Alpaca options executor.

    Risk limits (all tunable via .env):
        ALPACA_MAX_PORTFOLIO_RISK  — fraction of equity at risk across all open trades  (default 0.15)
        ALPACA_MAX_RISK_PER_TRADE  — fraction of equity at risk on a single trade       (default 0.02)
        ALPACA_MAX_DRAWDOWN        — circuit-breaker drawdown threshold                  (default 0.10)
        ALPACA_MAX_MARGIN_USAGE    — fraction of equity that may be consumed by margin   (default 0.50)
        ALPACA_MIN_CREDIT          — minimum net credit to accept on a spread            (default 0.30)
    """

    # ── Market hours ──────────────────────────────────────────────────────────
    #
    # Options market:  9:30 AM – 4:00 PM ET, Monday–Friday
    # Pre/post-market: NOT supported for options (exchange rule)
    #
    # Submission frequency (auto-trades from screener):
    #   - Fires on every run_enhanced_screening() call that finds BUY/SELL signals
    #   - Screener runs at startup, on manual refresh, and monthly retrain
    #   - No internal throttle beyond the duplicate-key guard (same spread won't
    #     re-submit until active_trade_keys is cleared by _monitor_order finishing)
    #   - All submissions are gated by is_market_open() — rejected outside hours
    #
    # Manual orders (/api/alpaca/trade):
    #   - Gated the same way — raise ExecutionError with clear message if closed

    @staticmethod
    def market_status() -> Dict:
        """
        Return current market status with ET time details.
        Used by dashboard /api/alpaca/market-status endpoint.
        """
        if _ET is None:
            return {"open": True, "reason": "timezone unavailable — assuming open",
                    "et_time": None, "session": "unknown"}

        now_et = datetime.now(_ET)
        weekday = now_et.weekday()          # 0=Mon … 6=Sun
        hm      = now_et.hour * 60 + now_et.minute

        OPEN_HM  = 9 * 60 + 30             # 9:30 AM
        CLOSE_HM = 16 * 60                 # 4:00 PM

        is_weekday = weekday < 5
        in_hours   = is_weekday and OPEN_HM <= hm < CLOSE_HM

        if not is_weekday:
            reason  = "Market closed — weekend"
            session = "closed"
        elif hm < OPEN_HM:
            mins    = OPEN_HM - hm
            reason  = f"Pre-market — opens in {mins // 60}h {mins % 60}m"
            session = "pre-market"
        elif hm >= CLOSE_HM:
            reason  = "After-hours — market closed for the day"
            session = "after-hours"
        else:
            reason  = "Market open"
            session = "open"

        return {
            "open":     in_hours,
            "session":  session,
            "reason":   reason,
            "et_time":  now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "et_weekday": now_et.strftime("%A"),
        }

    def _assert_market_open(self, allow_manual_override: bool = False):
        """
        Raise ExecutionError if options market is closed.
        Set allow_manual_override=True only for paper-trading test runs.
        """
        # Paper accounts get a configurable bypass via .env for testing
        if self.is_paper and os.getenv("ALPACA_IGNORE_HOURS", "false").lower() == "true":
            logger.warning("[Alpaca] ALPACA_IGNORE_HOURS=true — bypassing market-hours check (paper only)")
            return

        status = self.market_status()
        if not status["open"]:
            raise ExecutionError(
                f"Market closed — {status['reason']} ({status['et_time']}). "
                f"Options orders are only accepted 9:30 AM–4:00 PM ET, Mon–Fri."
            )

    # ── Construction ──────────────────────────────────────────────────────────
    def __init__(self, db_path: str = "data/ohlcv.db"):
        self.db_path = db_path

        # ── Feature flags / credentials ───────────────────────────────────────
        self.enabled   = os.getenv("ALPACA_ENABLED", "false").lower() == "true"
        self.api_key   = os.getenv("ALPACA_API_KEY", "")
        self.secret    = os.getenv("ALPACA_SECRET_KEY", "")
        self.base_url  = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
        self.is_paper  = "paper" in self.base_url

        # ── Risk parameters (institutional) ───────────────────────────────────
        self.max_portfolio_risk = float(os.getenv("ALPACA_MAX_PORTFOLIO_RISK", "0.15"))
        self.max_risk_per_trade = float(os.getenv("ALPACA_MAX_RISK_PER_TRADE", "0.02"))
        self.max_drawdown       = float(os.getenv("ALPACA_MAX_DRAWDOWN",       "0.10"))
        self.max_margin_usage   = float(os.getenv("ALPACA_MAX_MARGIN_USAGE",   "0.50"))
        self.min_credit         = float(os.getenv("ALPACA_MIN_CREDIT",         "0.30"))

        # ── State ─────────────────────────────────────────────────────────────
        self.trade_log:        List[Dict] = []          # kept for /api/alpaca/trades
        self.active_trade_keys: set       = set()       # duplicate guard
        self._peak_equity:     float      = 0.0         # for drawdown calc

        # ── Alpaca SDK clients ─────────────────────────────────────────────────
        self.trading_client  = None
        self.data_client     = None
        self._stream_thread  = None

        if self.enabled:
            self._init_clients()

        # ── DB schema (always ensure tables exist) ────────────────────────────
        self._ensure_schema()

    def _init_clients(self):
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.data.historical.option import OptionHistoricalDataClient
            self.trading_client = TradingClient(
                self.api_key, self.secret, paper=self.is_paper
            )
            self.data_client = OptionHistoricalDataClient(
                self.api_key, self.secret
            )
            logger.info(f"[Alpaca] Client initialised — {'PAPER' if self.is_paper else 'LIVE'}")
        except ImportError:
            logger.warning("[Alpaca] alpaca-py not installed — trading disabled")
            self.enabled = False
        except Exception as e:
            logger.error(f"[Alpaca] Client init failed: {e}")
            self.enabled = False

    # ── DB schema ─────────────────────────────────────────────────────────────
    def _ensure_schema(self):
        """Create trades + audit_log tables (from InstitutionalOptionsExecutor)."""
        con = sqlite3.connect(self.db_path)
        cur = con.cursor()

        # Authoritative trade ledger
        cur.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id          TEXT PRIMARY KEY,
                ticker      TEXT,
                direction   TEXT,
                order_type  TEXT DEFAULT 'spread',
                short_leg   TEXT,
                long_leg    TEXT,
                credit      REAL,
                max_risk    REAL,
                qty         INTEGER,
                status      TEXT,
                regime      TEXT,
                created_at  TEXT,
                filled_at   TEXT
            )
        """)

        # Structured audit log (every event: submission, fill, risk block, timeout)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                level     TEXT,
                event     TEXT,
                message   TEXT,
                metadata  TEXT
            )
        """)

        con.commit()
        con.close()

    # ── Startup reconciliation ────────────────────────────────────────────────
    async def initialize(self):
        """
        Call once at startup (from lifespan) after trading_client is ready.
        Reconciles live Alpaca positions against the local ledger.
        """
        if not self.enabled:
            logger.info("[Alpaca] Execution disabled — skipping reconciliation")
            return

        try:
            await self.reconcile_positions()
        except Exception as e:
            logger.error(f"[Alpaca] Reconciliation error: {e}")

    async def reconcile_positions(self):
        """
        Detect any Alpaca positions that aren't in the local trades ledger
        and create an audit warning so operators can investigate.
        """
        try:
            positions = self.trading_client.get_all_positions()
            for pos in positions:
                if not self._ledger_contains(pos.symbol):
                    self._audit("WARNING", "RECONCILE_ORPHAN",
                                f"Position {pos.symbol} not in ledger — may be manual",
                                {"symbol": pos.symbol, "qty": pos.qty,
                                 "market_value": str(pos.market_value)})
            self._audit("INFO", "RECONCILE_COMPLETE",
                        f"Reconciliation complete — {len(positions)} position(s) checked")
        except Exception as e:
            self._audit("ERROR", "RECONCILE_FAILED", str(e))

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — kept compatible with server_combined.py
    # ─────────────────────────────────────────────────────────────────────────

    def start_order_stream(self):
        """
        Launch a background thread that subscribes to Alpaca order updates
        via WebSocket and marks trades FILLED in the ledger.
        No-ops silently if ALPACA_ENABLED=false.
        """
        if not self.enabled:
            return
        self._stream_thread = threading.Thread(
            target=self._order_stream_worker, daemon=True
        )
        self._stream_thread.start()
        logger.info("[Alpaca] Order stream thread started")

    def _order_stream_worker(self):
        """Runs in a daemon thread; reconnects on failure."""
        import time
        while True:
            try:
                from alpaca.trading.stream import TradingStream
                stream = TradingStream(
                    self.api_key, self.secret, paper=self.is_paper
                )

                async def _handler(data):
                    event  = getattr(data, "event", None)
                    sym    = getattr(data, "symbol", "")
                    oid    = str(getattr(data, "order", {}).get("id", ""))
                    status = str(getattr(data, "order", {}).get("status", ""))
                    if event == "fill":
                        self._mark_filled(oid)
                        self._audit("INFO", "ORDER_FILLED",
                                    f"{sym} order {oid[:8]} filled",
                                    {"order_id": oid, "symbol": sym})

                stream.subscribe_trade_updates(_handler)
                stream.run()
            except Exception as e:
                logger.error(f"[Alpaca] Stream error: {e} — reconnecting in 30s")
                time.sleep(30)

    # ── Account / positions ───────────────────────────────────────────────────
    async def get_account(self) -> Dict:
        if not self.enabled:
            return {"enabled": False, "paper": self.is_paper,
                    "error": "ALPACA_ENABLED=false"}
        try:
            acct = self.trading_client.get_account()
            equity = float(acct.equity)
            # Track peak equity for drawdown calculation
            if equity > self._peak_equity:
                self._peak_equity = equity
            return {
                "enabled":         True,
                "paper":           self.is_paper,
                "portfolio_value": equity,
                "cash":            float(acct.cash),
                "buying_power":    float(acct.buying_power),
                "margin_used":     float(getattr(acct, "margin_used", 0)),
                "status":          str(acct.status),
            }
        except Exception as e:
            self._audit("ERROR", "GET_ACCOUNT_FAILED", str(e))
            return {"enabled": True, "paper": self.is_paper, "error": str(e)}

    async def get_open_positions(self) -> List[Dict]:
        if not self.enabled:
            return []
        try:
            positions = self.trading_client.get_all_positions()
            return [
                {
                    "symbol":        p.symbol,
                    "qty":           float(p.qty),
                    "market_value":  float(p.market_value),
                    "unrealized_pl": float(p.unrealized_pl),
                    "unrealized_plpc": float(p.unrealized_plpc) * 100,
                }
                for p in positions
            ]
        except Exception as e:
            self._audit("ERROR", "GET_POSITIONS_FAILED", str(e))
            return []

    async def close_position(self, symbol: str) -> bool:
        if not self.enabled:
            return False
        try:
            self.trading_client.close_position(symbol)
            self._audit("INFO", "POSITION_CLOSED", f"Closed {symbol}",
                        {"symbol": symbol})
            return True
        except Exception as e:
            self._audit("ERROR", "CLOSE_POSITION_FAILED", str(e),
                        {"symbol": symbol})
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # Risk Engine (from InstitutionalOptionsExecutor)
    # ─────────────────────────────────────────────────────────────────────────

    def _portfolio_state(self) -> Dict:
        """Fetch live account state and compute risk metrics."""
        acct       = self.trading_client.get_account()
        net_liq    = float(acct.equity)
        margin     = float(getattr(acct, "margin_used", 0))
        open_risk  = self._calculate_open_risk()
        drawdown   = self._calculate_drawdown(net_liq)

        # Update peak
        if net_liq > self._peak_equity:
            self._peak_equity = net_liq

        return {
            "net_liq":   net_liq,
            "margin":    margin,
            "open_risk": open_risk,
            "drawdown":  drawdown,
        }

    def _validate_trade(self, proposed_risk: float):
        """
        Raises RiskError if any risk limit is breached.
        Checks (in order):
          1. Drawdown circuit-breaker
          2. Per-trade dollar cap
          3. Portfolio-level risk cap
          4. Margin utilisation cap
        """
        state = self._portfolio_state()
        net   = state["net_liq"]

        if state["drawdown"] >= self.max_drawdown:
            raise RiskError(
                f"Circuit breaker: drawdown {state['drawdown']:.1%} ≥ limit {self.max_drawdown:.1%}"
            )

        per_trade_cap = net * self.max_risk_per_trade
        if proposed_risk > per_trade_cap:
            raise RiskError(
                f"Per-trade cap: proposed ${proposed_risk:.0f} > limit ${per_trade_cap:.0f}"
            )

        portfolio_cap = net * self.max_portfolio_risk
        if state["open_risk"] + proposed_risk > portfolio_cap:
            raise RiskError(
                f"Portfolio risk cap: open ${state['open_risk']:.0f} + proposed "
                f"${proposed_risk:.0f} > limit ${portfolio_cap:.0f}"
            )

        margin_limit = net * self.max_margin_usage
        if state["margin"] > margin_limit:
            raise RiskError(
                f"Margin utilisation: ${state['margin']:.0f} > limit ${margin_limit:.0f}"
            )

    def _calculate_open_risk(self) -> float:
        """Sum max_risk of all OPEN trades from the ledger."""
        con = sqlite3.connect(self.db_path)
        row = con.execute(
            "SELECT COALESCE(SUM(max_risk), 0) FROM trades WHERE status='OPEN'"
        ).fetchone()
        con.close()
        return float(row[0])

    def _calculate_drawdown(self, current_equity: float) -> float:
        """Peak-to-trough drawdown. Returns 0 if peak not yet established."""
        if self._peak_equity <= 0:
            return 0.0
        return max(0.0, (self._peak_equity - current_equity) / self._peak_equity)

    # ─────────────────────────────────────────────────────────────────────────
    # Credit Spread Execution
    # ─────────────────────────────────────────────────────────────────────────

    async def place_credit_spread(
        self,
        underlying:        str,
        direction:         str,          # "bull" | "bear"
        underlying_price:  float,
        qty:               int   = 1,
        signal_meta:       Dict  = None,
    ) -> Dict:
        """
        Select strikes, validate risk, submit a two-leg credit spread order.
        Incorporates:
          - duplicate-trade guard (active_trade_keys)
          - _compute_credit() with $0.30 floor
          - _validate_trade() risk checks
          - audit log on every state change
          - _monitor_order() task for fill / timeout tracking
        """
        if not self.enabled:
            raise ExecutionError("Trading disabled (ALPACA_ENABLED=false)")

        # ── 0. Market hours gate ──────────────────────────────────────────────
        self._assert_market_open()

        # ── 1. Select strikes ─────────────────────────────────────────────────
        short_sym, long_sym, width = self._select_spread_legs(
            underlying, direction, underlying_price
        )

        # ── 2. Duplicate guard ────────────────────────────────────────────────
        trade_key = f"{underlying}_{short_sym}_{long_sym}"
        if trade_key in self.active_trade_keys:
            raise ExecutionError(f"Duplicate trade blocked: {trade_key}")

        # ── 3. Quote + credit computation ─────────────────────────────────────
        short_q = self._get_option_quote(short_sym)
        long_q  = self._get_option_quote(long_sym)
        credit  = self._compute_credit(short_q, long_q)  # raises if < min_credit

        # ── 4. Risk validation ────────────────────────────────────────────────
        max_risk = (width - credit) * 100 * qty
        try:
            self._validate_trade(max_risk)
        except RiskError as e:
            self._audit("WARNING", "RISK_BLOCKED",
                        f"{underlying} spread blocked: {e}",
                        {"ticker": underlying, "reason": str(e)})
            raise

        # ── 5. Submit order ───────────────────────────────────────────────────
        order_id = await self._submit_spread_order(
            short_sym, long_sym, credit, qty
        )

        # ── 6. Register & persist ─────────────────────────────────────────────
        self.active_trade_keys.add(trade_key)
        regime = (signal_meta or {}).get("regime", "unknown")

        record = {
            "order_id":   order_id,
            "order_type": "spread",
            "ticker":     underlying,
            "direction":  direction,
            "type":       f"{'bull_put' if direction == 'bull' else 'bear_call'}_spread",
            "short_leg":  short_sym,
            "long_leg":   long_sym,
            "credit":     credit,
            "max_risk":   max_risk,
            "qty":        qty,
            "status":     "SUBMITTED",
            "regime":     regime,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }

        self._write_trade(order_id, underlying, direction, "spread",
                          short_sym, long_sym, credit, max_risk, qty, regime)
        self.trade_log.append(record)

        self._audit("INFO", "ORDER_SUBMITTED",
                    f"{underlying} {direction} spread submitted",
                    {"order_id": order_id, "credit": credit, "max_risk": max_risk})

        # ── 7. Background fill monitor ────────────────────────────────────────
        asyncio.create_task(self._monitor_order(order_id, trade_key))

        return record

    @staticmethod
    def _occ_symbol(underlying: str, expiry: date, opt_type: str, strike: float) -> str:
        """
        Build an Alpaca-compatible option symbol.
        Alpaca format: {TICKER}{YYMMDD}{C/P}{strike*1000:08d}  — NO spaces, NO padding.
        Alpaca regex:  ^[A-Z]{1,5}\\d{6,7}[CP]\\d{8}$

        OCC/CBOE clearing uses 6-char space-padded tickers but Alpaca's API
        does NOT — it rejects symbols containing spaces.

        Examples:
            SPY  expiry=2026-03-20 P strike=550.0  -> SPY260320P00550000
            BIIB expiry=2026-03-20 P strike=195.0  -> BIIB260320P00195000
        """
        exp_str    = expiry.strftime("%y%m%d")
        strike_int = int(round(strike * 1000))
        return f"{underlying.upper()}{exp_str}{opt_type.upper()}{strike_int:08d}"

    def _select_spread_legs(
        self, underlying: str, direction: str, price: float
    ) -> Tuple[str, str, float]:
        """
        Build OCC option symbols for a ~$5-wide spread expiring next monthly cycle.
        Returns (short_symbol, long_symbol, width).
        """
        expiry = self._next_monthly_expiry()
        atm = round(price / 5) * 5  # nearest $5 strike

        if direction == "bull":
            # Bull Put Spread: sell ATM put, buy lower put
            short_strike = atm
            long_strike  = atm - 5
            opt_type     = "P"
        else:
            # Bear Call Spread: sell ATM call, buy higher call
            short_strike = atm
            long_strike  = atm + 5
            opt_type     = "C"

        short_sym = self._occ_symbol(underlying, expiry, opt_type, short_strike)
        long_sym  = self._occ_symbol(underlying, expiry, opt_type, long_strike)
        width     = abs(long_strike - short_strike)
        return short_sym, long_sym, float(width)

    def _next_monthly_expiry(self) -> date:
        """Return the third Friday of next month (standard monthly options expiry)."""
        today = date.today()
        # First day of next month
        if today.month == 12:
            first = date(today.year + 1, 1, 1)
        else:
            first = date(today.year, today.month + 1, 1)
        # Walk forward to find third Friday — use timedelta to avoid day-overflow bugs
        fridays = 0
        d = first
        while True:
            if d.weekday() == 4:   # Friday = 4
                fridays += 1
                if fridays == 3:
                    return d
            d += timedelta(days=1)  # safe — no manual day arithmetic

    def _get_option_quote(self, symbol: str) -> object:
        """Fetch latest quote for an OCC symbol."""
        try:
            from alpaca.data.requests import OptionLatestQuoteRequest
            req = OptionLatestQuoteRequest(symbol_or_symbols=symbol)
            quotes = self.data_client.get_option_latest_quote(req)
            return quotes.get(symbol)
        except Exception as e:
            raise ExecutionError(f"Quote fetch failed for {symbol}: {e}")

    def _compute_credit(self, short_q, long_q) -> float:
        """
        Mid-market credit = short_mid - long_mid.
        Raises ExecutionError if credit is below the configured floor.
        (Incorporates InstitutionalOptionsExecutor._compute_credit)
        """
        if short_q is None or long_q is None:
            raise ExecutionError("Option quotes unavailable")

        short_mid = (float(short_q.bid_price) + float(short_q.ask_price)) / 2
        long_mid  = (float(long_q.bid_price)  + float(long_q.ask_price))  / 2
        credit    = round(short_mid - long_mid, 2)

        if credit < self.min_credit:
            raise ExecutionError(
                f"Credit ${credit:.2f} below minimum ${self.min_credit:.2f}"
            )
        return credit

    async def _submit_spread_order(
        self, short_sym: str, long_sym: str, credit: float, qty: int
    ) -> str:
        """
        Submit a two-leg credit spread via direct REST POST to /v2/orders.

        Bypasses the alpaca-py SDK entirely for spread submission because
        MultiLegOrderRequest / OptionLegRequest availability varies wildly
        across alpaca-py versions. The REST endpoint has been stable since 2023
        and works regardless of which SDK version is installed.
        """
        return await self._submit_spread_rest(short_sym, long_sym, credit, qty)

    async def _submit_spread_rest(
        self, short_sym: str, long_sym: str, credit: float, qty: int
    ) -> str:
        """
        Submit a multi-leg order via direct HTTPS POST to /v2/orders.
        Used when the installed alpaca-py version lacks MultiLegOrderRequest.
        Alpaca's REST API has supported the legs[] payload since 2023.
        """
        import urllib.request
        import urllib.error

        payload = {
            "type":           "limit",
            "limit_price":    round(credit, 2),    # float — was wrongly str()
            "qty":            qty,                  # int   — was wrongly str()
            "time_in_force":  "day",
            "order_class":    "mleg",
            "legs": [
                {
                    "symbol":          short_sym,
                    "side":            "sell",
                    "ratio_qty":       1,           # int   — was wrongly "1"
                    "position_intent": "sell_to_open",
                },
                {
                    "symbol":          long_sym,
                    "side":            "buy",
                    "ratio_qty":       1,           # int   — was wrongly "1"
                    "position_intent": "buy_to_open",
                },
            ],
        }

        body    = json.dumps(payload).encode()
        url     = self.base_url.rstrip("/") + "/v2/orders"
        headers = {
            "APCA-API-KEY-ID":     self.api_key,
            "APCA-API-SECRET-KEY": self.secret,
            "Content-Type":        "application/json",
            "Accept":              "application/json",
        }

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data     = json.loads(resp.read().decode())
                order_id = data.get("id", "")
                if not order_id:
                    raise ExecutionError(f"REST order returned no id: {data}")
                logger.info(f"[Alpaca] Spread submitted via REST — order {order_id[:8]}")
                return order_id

        except urllib.error.HTTPError as e:
            body_err = e.read().decode(errors="replace")
            raise ExecutionError(
                f"REST order HTTP {e.code}: {body_err[:300]}"
            )
        except ExecutionError:
            raise
        except Exception as e:
            raise ExecutionError(f"REST order failed: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Single-Leg Execution
    # ─────────────────────────────────────────────────────────────────────────

    async def place_single_leg(
        self,
        underlying:       str,
        option_type:      str,           # "call" | "put"
        side:             str,           # "buy" | "sell"
        underlying_price: float,
        qty:              int   = 1,
        strike:           Optional[float] = None,
        expiry_days:      int   = 30,
        signal_meta:      Dict  = None,
    ) -> Dict:
        """
        Submit a single-leg options order with full risk validation.
        """
        if not self.enabled:
            raise ExecutionError("Trading disabled (ALPACA_ENABLED=false)")

        # ── Market hours gate ─────────────────────────────────────────────────
        self._assert_market_open()

        # ── Resolve strike ────────────────────────────────────────────────────
        if strike is None:
            strike = round(underlying_price / 5) * 5

        # ── Build OCC symbol ──────────────────────────────────────────────────
        expiry = date.today() + timedelta(days=expiry_days)
        opt_c  = "C" if option_type == "call" else "P"
        symbol = self._occ_symbol(underlying, expiry, opt_c, strike)

        # ── Duplicate guard ───────────────────────────────────────────────────
        trade_key = f"{underlying}_{side}_{symbol}"
        if trade_key in self.active_trade_keys:
            raise ExecutionError(f"Duplicate trade blocked: {trade_key}")

        # ── Quote & premium ───────────────────────────────────────────────────
        quote   = self._get_option_quote(symbol)
        if quote is None:
            raise ExecutionError(f"No quote available for {symbol}")
        premium = round((float(quote.bid_price) + float(quote.ask_price)) / 2, 2)

        # ── Risk validation (only for sold options) ───────────────────────────
        if side == "sell":
            max_risk = (strike * 100) * qty          # naked worst case
        else:
            max_risk = premium * 100 * qty           # debit paid

        try:
            self._validate_trade(max_risk)
        except RiskError as e:
            self._audit("WARNING", "RISK_BLOCKED",
                        f"{underlying} single-leg blocked: {e}",
                        {"ticker": underlying, "symbol": symbol, "reason": str(e)})
            raise

        # ── Submit ────────────────────────────────────────────────────────────
        order_id = await self._submit_single_order(symbol, side, premium, qty)

        # ── Persist ───────────────────────────────────────────────────────────
        self.active_trade_keys.add(trade_key)
        regime = (signal_meta or {}).get("regime", "unknown")

        record = {
            "order_id":       order_id,
            "order_type":     "single",
            "ticker":         underlying,
            "option_type":    option_type,
            "side":           side,
            "contract_symbol": symbol,
            "strike":         strike,
            "premium":        premium,
            "max_risk":       max_risk,
            "qty":            qty,
            "status":         "SUBMITTED",
            "regime":         regime,
            "submitted_at":   datetime.now(timezone.utc).isoformat(),
        }

        self._write_trade(order_id, underlying,
                          "buy" if side == "buy" else "sell", "single",
                          symbol, None, premium, max_risk, qty, regime)
        self.trade_log.append(record)

        self._audit("INFO", "SINGLE_LEG_SUBMITTED",
                    f"{side.upper()} {option_type} {symbol}",
                    {"order_id": order_id, "premium": premium, "max_risk": max_risk})

        asyncio.create_task(self._monitor_order(order_id, trade_key))
        return record

    async def _submit_single_order(
        self, symbol: str, side: str, limit_price: float, qty: int
    ) -> str:
        """
        Submit a single-leg options order via direct REST POST.
        Uses urllib (no SDK dependency) to avoid OptionOrderRequest import issues.
        """
        import urllib.request
        import urllib.error

        payload = {
            "symbol":         symbol,
            "qty":            qty,
            "side":           side,                # "buy" or "sell"
            "type":           "limit",
            "limit_price":    round(limit_price, 2),
            "time_in_force":  "day",
            "order_class":    "simple",
            "position_intent": "buy_to_open" if side == "buy" else "sell_to_open",
        }

        body    = json.dumps(payload).encode()
        url     = self.base_url.rstrip("/") + "/v2/orders"
        headers = {
            "APCA-API-KEY-ID":     self.api_key,
            "APCA-API-SECRET-KEY": self.secret,
            "Content-Type":        "application/json",
            "Accept":              "application/json",
        }

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data     = json.loads(resp.read().decode())
                order_id = data.get("id", "")
                if not order_id:
                    raise ExecutionError(f"Single-leg REST returned no id: {data}")
                logger.info(f"[Alpaca] Single-leg submitted via REST — order {order_id[:8]}")
                return order_id

        except urllib.error.HTTPError as e:
            body_err = e.read().decode(errors="replace")
            logger.error(f"[Alpaca] Single-leg REST HTTP {e.code}: {body_err}")
            raise ExecutionError(f"Single-leg REST HTTP {e.code}: {body_err[:300]}")
        except ExecutionError:
            raise
        except Exception as e:
            raise ExecutionError(f"Single-leg REST failed: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Order Monitoring (from InstitutionalOptionsExecutor._monitor_order)
    # ─────────────────────────────────────────────────────────────────────────

    async def _monitor_order(self, order_id: str, trade_key: str,
                              timeout_seconds: int = None):
        """
        Monitor an open order until it fills, is rejected/cancelled by the exchange,
        or our session timeout expires.

        Timing strategy
        ---------------
        Options are DAY orders — Alpaca cancels them automatically at 4 PM ET.
        We therefore do NOT force-cancel orders ourselves on timeout; we just
        stop watching and release the duplicate guard. This lets a spread that
        hasn't filled by mid-morning continue working through the session.

        Poll schedule (adaptive backoff to minimise API calls):
          0–5 min   : poll every 30 s  (10 polls) — catches fast fills
          5–30 min  : poll every 2 min (12 polls) — working orders
          30 min+   : poll every 5 min until timeout — long-duration monitoring

        Default timeout: ALPACA_ORDER_TIMEOUT_MINUTES env var (default 390 = full day).
        Set to a smaller value (e.g. 30) for tighter auto-trade management.
        """
        if timeout_seconds is None:
            timeout_minutes = int(os.getenv("ALPACA_ORDER_TIMEOUT_MINUTES", "390"))
            timeout_seconds = timeout_minutes * 60

        waited = 0

        def _poll_interval(elapsed: int) -> int:
            """Adaptive poll interval based on how long the order has been open."""
            if elapsed < 300:        # first 5 min — check every 30s
                return 30
            elif elapsed < 1800:     # 5–30 min — check every 2 min
                return 120
            else:                    # 30 min+ — check every 5 min
                return 300

        self._audit("INFO", "ORDER_MONITORING",
                    f"Order {order_id[:8]} — watching for up to {timeout_seconds//60}m",
                    {"order_id": order_id, "timeout_minutes": timeout_seconds // 60})

        while waited < timeout_seconds:
            poll = _poll_interval(waited)
            await asyncio.sleep(poll)
            waited += poll

            try:
                order  = self.trading_client.get_order_by_id(order_id)
                status = str(order.status).lower()

                if status in ("filled", "partially_filled"):
                    self._mark_filled(order_id)
                    self._audit("INFO", "ORDER_FILLED",
                                f"Order {order_id[:8]} {status} after {waited//60}m {waited%60}s",
                                {"order_id": order_id, "status": status,
                                 "waited_seconds": waited})
                    for t in self.trade_log:
                        if t.get("order_id") == order_id:
                            t["status"] = "FILLED"
                    break

                if status in ("canceled", "expired", "rejected"):
                    # Exchange or Alpaca cancelled it (EOD sweep, manual cancel, etc.)
                    self._audit("WARNING", "ORDER_TERMINAL",
                                f"Order {order_id[:8]} terminal: {status} after {waited//60}m",
                                {"order_id": order_id, "status": status,
                                 "waited_seconds": waited})
                    self._update_trade_status(order_id, status.upper())
                    break

                # Still pending — log every 30 min to show it's alive
                if waited % 1800 == 0:
                    self._audit("INFO", "ORDER_PENDING",
                                f"Order {order_id[:8]} still {status} after {waited//60}m",
                                {"order_id": order_id, "status": status,
                                 "waited_seconds": waited})

            except Exception as e:
                self._audit("ERROR", "MONITOR_ERROR",
                            f"Order {order_id[:8]} poll error: {e}")
        else:
            # Our monitoring window expired — order may still be live at Alpaca
            # DAY orders are cancelled by Alpaca at 4 PM ET automatically;
            # we do NOT force-cancel here so the order keeps working.
            self._audit("INFO", "MONITOR_TIMEOUT",
                        f"Order {order_id[:8]} — stopped monitoring after {waited//60}m "
                        f"(order remains open at Alpaca until EOD or manual cancel)",
                        {"order_id": order_id, "waited_seconds": waited})
            self._update_trade_status(order_id, "MONITORING_STOPPED")

        # Release duplicate guard so the same spread can be re-entered next session
        self.active_trade_keys.discard(trade_key)

    # ─────────────────────────────────────────────────────────────────────────
    # Auto-trade helper (called by server_combined.py execute_from_signal)
    # ─────────────────────────────────────────────────────────────────────────

    async def execute_from_signal(self, signal: Dict):
        """
        Auto-execute a signal from the screener pipeline.
        Only fires on BUY/SELL with xgb_prob > 0.65 / < 0.35.
        """
        ticker   = signal.get("ticker", "")
        sig      = signal.get("signal", "HOLD")
        prob     = signal.get("xgb_prob", 0.5)
        price    = signal.get("price", 0)
        regime   = signal.get("regime", "unknown")

        if sig not in ("BUY", "SELL"):
            return
        if sig == "BUY"  and prob < 0.65:
            return
        if sig == "SELL" and prob > 0.35:
            return
        if price <= 0:
            return

        # Market hours check — paper accounts always allowed, live accounts enforce ET hours
        status = self.market_status()
        if not status["open"]:
            if self.is_paper:
                logger.info(
                    f"[Alpaca] Auto-trade {ticker} — market closed ({status['reason']}) "
                    f"but submitting on paper account"
                )
            else:
                logger.info(
                    f"[Alpaca] Auto-trade skipped {ticker} — {status['reason']} "
                    f"(live account enforces market hours)"
                )
                return

        direction = "bull" if sig == "BUY" else "bear"
        meta      = {"regime": regime, "auto": True, "xgb_prob": prob}

        try:
            await self.place_credit_spread(
                underlying=ticker,
                direction=direction,
                underlying_price=price,
                qty=1,
                signal_meta=meta,
            )
            logger.info(f"[Alpaca] Auto-trade executed: {ticker} {direction}")
        except (RiskError, ExecutionError) as e:
            logger.warning(f"[Alpaca] Auto-trade skipped {ticker}: {e}")
        except Exception as e:
            logger.error(f"[Alpaca] Auto-trade error {ticker}: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Ledger helpers (from InstitutionalOptionsExecutor)
    # ─────────────────────────────────────────────────────────────────────────

    def _write_trade(self, trade_id: str, ticker: str, direction: str,
                     order_type: str, short_leg: str, long_leg: Optional[str],
                     credit: float, max_risk: float, qty: int, regime: str):
        con = sqlite3.connect(self.db_path)
        con.execute("""
            INSERT OR IGNORE INTO trades
            (id, ticker, direction, order_type, short_leg, long_leg,
             credit, max_risk, qty, status, regime, created_at, filled_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            trade_id, ticker, direction, order_type,
            short_leg, long_leg, credit, max_risk, qty,
            "OPEN", regime,
            datetime.now(timezone.utc).isoformat(), None
        ))
        con.commit()
        con.close()

    def _mark_filled(self, order_id: str):
        con = sqlite3.connect(self.db_path)
        con.execute("""
            UPDATE trades SET status='FILLED', filled_at=?
            WHERE id=?
        """, (datetime.now(timezone.utc).isoformat(), order_id))
        con.commit()
        con.close()

    def _update_trade_status(self, order_id: str, status: str):
        con = sqlite3.connect(self.db_path)
        con.execute("UPDATE trades SET status=? WHERE id=?", (status, order_id))
        con.commit()
        con.close()

    def _ledger_contains(self, symbol: str) -> bool:
        con = sqlite3.connect(self.db_path)
        row = con.execute(
            "SELECT 1 FROM trades WHERE short_leg=? OR long_leg=?",
            (symbol, symbol)
        ).fetchone()
        con.close()
        return row is not None

    # ─────────────────────────────────────────────────────────────────────────
    # Structured audit logging (from InstitutionalOptionsExecutor._audit)
    # ─────────────────────────────────────────────────────────────────────────

    def _audit(self, level: str, event: str, message: str,
               metadata: Dict = None):
        """
        Dual-write: structured JSON to the Python logger AND to audit_log table.
        Every order submission, fill, risk block, timeout, and error is recorded.
        """
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level":     level,
            "event":     event,
            "message":   message,
            "metadata":  metadata or {},
        }

        # Logger output (picked up by uvicorn log handler)
        log_fn = {
            "INFO":    logger.info,
            "WARNING": logger.warning,
            "ERROR":   logger.error,
        }.get(level, logger.info)
        log_fn(f"[AUDIT] {event}: {message}")

        # DB persistence (non-blocking; failures must not interrupt trading)
        try:
            con = sqlite3.connect(self.db_path)
            con.execute("""
                INSERT INTO audit_log (timestamp, level, event, message, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (
                entry["timestamp"], entry["level"],
                entry["event"],     entry["message"],
                json.dumps(entry["metadata"])
            ))
            con.commit()
            con.close()
        except Exception as e:
            logger.error(f"[AUDIT DB WRITE FAILED] {e}")
