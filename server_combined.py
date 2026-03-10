"""
Enhanced ATR XGBoost Strategy Engine — v4.0
=============================================
NEW FEATURES:
  - Regime-based modeling: Separate XGBoost models per regime
  - Advanced risk management: 2% per trade, 10% ATR risk, sector limits
  - Sophisticated options analytics: IV rank, delta targeting, spread selection
  - Drawdown circuit breaker: Stop trading after 8% drawdown
  
Regimes:
  1. bull_low_vol   — QQQ > 200MA, VIX < 50th pct, RV < median
  2. bull_high_vol  — QQQ > 200MA, high vol environment
  3. bear_low_vol   — QQQ < 200MA, VIX < 50th pct, RV < median
  4. bear_high_vol  — QQQ < 200MA, high vol environment

Usage:
    pip install fastapi uvicorn[standard] websockets apscheduler xgboost
                scikit-learn pandas numpy requests python-dotenv aiohttp yfinance
    export POLYGON_API_KEY=your_key_here   # required for options data & real-time
    uvicorn server_combined:app --host 0.0.0.0 --port 8000 --reload

Environment variables (.env or shell):
    POLYGON_API_KEY   — required for options data and WebSocket real-time feed
    RETRAIN_DAY       — day of month to retrain (default: 1)
    RETRAIN_HOUR      — hour (UTC) to retrain  (default: 6)
    LOOKBACK_YEARS    — years of history to train on (default: 2)
    LOOKFORWARD_DAYS  — forward return window for labels (default: 5)
"""

import os
import json
import math
import time
import asyncio
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, date, timezone
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import requests
import aiohttp
import websockets
import yfinance as yf

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from contextlib import asynccontextmanager

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# New enhanced imports
from regime_detector import RegimeDetector, get_regime_stats
from risk_manager import RiskManager
from options_analytics import OptionsAnalyzer
from alpaca_options_trader import AlpacaOptionsTrader, RiskError, ExecutionError

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("enhanced-engine")  # Renamed to avoid collisions

# ─── Config ───────────────────────────────────────────────────────────────────
POLYGON_API_KEY  = os.getenv("POLYGON_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
RETRAIN_DAY      = int(os.getenv("RETRAIN_DAY", "1"))
RETRAIN_HOUR     = int(os.getenv("RETRAIN_HOUR", "6"))
LOOKBACK_YEARS   = int(os.getenv("LOOKBACK_YEARS", "2"))
LOOKFORWARD_DAYS = int(os.getenv("LOOKFORWARD_DAYS", "5"))
MODEL_PATH       = "model_cache/xgb_model.joblib"
SCALER_PATH      = "model_cache/scaler.joblib"
META_PATH        = "model_cache/model_meta.json"
DB_PATH          = "data/ohlcv.db"
BASE_URL         = "https://api.polygon.io"
MODEL_DIR = "model_cache_v4"

NDX100 = [
    "AAPL","MSFT","NVDA","AMZN","META","GOOGL","GOOG","TSLA","AVGO","COST",
    "NFLX","AMD","ADBE","QCOM","CSCO","PEP","INTC","INTU","CMCSA","HON",
    "TXN","AMGN","AMAT","BKNG","LRCX","ISRG","MU","ADI","REGN","VRTX",
    "PANW","KLAC","SNPS","CDNS","MRVL","ASML","CRWD","FTNT","MELI","KDP",
    "ADP","ABNB","CTAS","ORLY","IDXX","MDLZ","PCAR","WDAY","NXPI","MNST",
    "FAST","ROST","ODFL","GEHC","ON","DDOG","ZS","TEAM","BIIB","ILMN",
]

# ─── Feature columns ──────────────────────────────────────────────────────────
# Per-ticker absolute features
_BASE_FEATURE_COLS = [
    "ATR14", "ATR_pct", "ROC10", "ROC20",
    "EMA_ratio", "MACD_hist", "Vol_ROC5",
    "VIX", "VIX_ROC5", "RSI14",
]

# Cross-sectional z-score features (relative rank within the universe per day)
_CS_FEATURE_COLS = [
    "CS_ROC10_z", "CS_ROC20_z", "CS_ATR_pct_z",
    "CS_Vol_ROC5_z", "CS_MACD_hist_z", "CS_RSI14_z",
]

FEATURE_COLS = _BASE_FEATURE_COLS + _CS_FEATURE_COLS

# Source column → CS column mapping
CS_ZSCORE_MAP = {
    "ROC10":     "CS_ROC10_z",
    "ROC20":     "CS_ROC20_z",
    "ATR_pct":   "CS_ATR_pct_z",
    "Vol_ROC5":  "CS_Vol_ROC5_z",
    "MACD_hist": "CS_MACD_hist_z",
    "RSI14":     "CS_RSI14_z",
}

# Risk management defaults
INITIAL_CAPITAL = 100000
MAX_RISK_PER_TRADE = 0.02  # 2%
MAX_ATR_RISK = 0.10        # 10%
MAX_POSITIONS_PER_SECTOR = 3
MAX_DRAWDOWN = 0.08        # 8%

# ─── Globals ──────────────────────────────────────────────────────────────────
model:      Optional[XGBClassifier] = None
scaler:     Optional[StandardScaler] = None
model_meta: Dict = {}
screener_cache: List[Dict] = []
live_quotes:    Dict[str, float] = {}
ws_clients:     List[WebSocket] = []
retrain_lock  = threading.Lock()
is_retraining = False
polygon_task: Optional[asyncio.Task] = None

# Enhanced globals
regime_detector: Optional[RegimeDetector] = None
risk_manager: Optional[RiskManager] = None
options_analyzer: Optional[OptionsAnalyzer] = None
alpaca_trader: Optional[AlpacaOptionsTrader] = None

# Regime-specific models
regime_models: Dict[str, XGBClassifier] = {}
regime_scalers: Dict[str, StandardScaler] = {}
regime_meta: Dict[str, Dict] = {}

current_regime: str = "unknown"

# GICS Sector mapping (simplified)
SECTOR_MAP = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication", "GOOG": "Communication", "META": "Communication",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "JNJ": "Health Care", "UNH": "Health Care", "PFE": "Health Care",
    "XOM": "Energy", "CVX": "Energy",
}

# ─── Utility Functions ────────────────────────────────────────────────────────
def clean_nan_values(obj):
    """
    Recursively convert NaN and inf values to None (JSON-serializable).
    Handles dicts, lists, floats, and other types.
    """
    if isinstance(obj, dict):
        return {k: clean_nan_values(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_nan_values(v) for v in obj]
    elif isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    else:
        return obj

def _next_retrain_date():
    today = date.today()
    next_retrain = date(today.year, today.month, RETRAIN_DAY)
    if today.day > RETRAIN_DAY:
        next_retrain = date(today.year, today.month + 1, RETRAIN_DAY)
    return next_retrain.strftime("%Y-%m-%d")

# ─── Startup / Shutdown ───────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global regime_detector, risk_manager, options_analyzer
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    # Initialize database
    init_db()
    
    qqq_start = (date.today() - timedelta(days=800)).strftime("%Y-%m-%d")  # extra buffer for 200MA
    qqq_df = load_ohlcv_from_db("QQQ", qqq_start, date.today().strftime("%Y-%m-%d"))
    if qqq_df.empty or len(qqq_df) < 200:
        logger.info("Initial QQQ fetch for regime detection")
        rows = fetch_ohlcv_yfinance("QQQ", qqq_start, date.today().strftime("%Y-%m-%d"))
        if rows:
            upsert_ohlcv("QQQ", rows)
    # Initialize components
    regime_detector = RegimeDetector(lookback_days=252)
    risk_manager = RiskManager(
        capital=INITIAL_CAPITAL,
        max_risk_per_trade=MAX_RISK_PER_TRADE,
        max_atr_risk=MAX_ATR_RISK,
        max_positions_per_sector=MAX_POSITIONS_PER_SECTOR,
        max_drawdown=MAX_DRAWDOWN
    )
    risk_manager.update_sector_map(SECTOR_MAP)
    
    options_analyzer = OptionsAnalyzer()

    # Initialize Alpaca trader (safe no-op if ALPACA_ENABLED=false or alpaca-py not installed)
    global alpaca_trader
    alpaca_trader = AlpacaOptionsTrader()
    alpaca_trader.start_order_stream()

    # Load regime models from disk
    load_regime_models()
    if not regime_models:
        logger.warning("No regime models loaded — forcing minimal training")
        await run_enhanced_screening(force_retrain=True)  # Force train if none
    logger.info("Enhanced trading engine v4.0 started")
    logger.info(f"Risk Manager: {MAX_RISK_PER_TRADE:.1%} per trade, {MAX_ATR_RISK:.1%} ATR risk")
    logger.info(f"Circuit breaker: {MAX_DRAWDOWN:.1%} max drawdown")
    
    asyncio.create_task(startup_screening())
    # Start Polygon WS feed — only create once; if it exits due to plan restriction it won't be restarted
    global polygon_task
    polygon_task = asyncio.create_task(polygon_ws_feed())
    # yfinance REST poller runs in parallel — provides quotes when Polygon WS is unavailable
    asyncio.create_task(yfinance_quote_poller())

    scheduler = AsyncIOScheduler(timezone="UTC")
    scheduler.add_job(
        scheduled_retrain,
        CronTrigger(day=RETRAIN_DAY, hour=RETRAIN_HOUR, minute=0),
        id="monthly_retrain",
        replace_existing=True,
    )
    scheduler.start()
    logger.info(f"Scheduler started — retrain on day {RETRAIN_DAY} at {RETRAIN_HOUR:02d}:00 UTC")

    yield
    
    scheduler.shutdown()
    logger.info("Server shutting down")

app = FastAPI(
    title="Enhanced ATR XGBoost Strategy Engine",
    version="4.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── SQLite Database ──────────────────────────────────────────────────────────
def init_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS ohlcv (
            ticker TEXT NOT NULL,
            date   TEXT NOT NULL,
            open   REAL, high REAL, low REAL, close REAL, volume REAL,
            PRIMARY KEY (ticker, date)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS vix (
            date  TEXT PRIMARY KEY,
            close REAL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS options_chain (
            ticker             TEXT NOT NULL,
            expiration         TEXT NOT NULL,
            strike             REAL NOT NULL,
            option_type        TEXT NOT NULL,
            last_updated       TEXT,
            bid                REAL, ask REAL, last_price REAL,
            volume             INTEGER, open_interest INTEGER,
            implied_volatility REAL,
            delta REAL, gamma REAL, theta REAL, vega REAL,
            PRIMARY KEY (ticker, expiration, strike, option_type)
        )
    """)
    con.commit()
    con.close()
    logger.info("Database initialised")

def upsert_ohlcv(ticker: str, rows: List[Dict]):
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executemany(
        "INSERT OR REPLACE INTO ohlcv (ticker,date,open,high,low,close,volume) VALUES (?,?,?,?,?,?,?)",
        [(ticker, r["t"], r["o"], r["h"], r["l"], r["c"], r["v"]) for r in rows]
    )
    con.commit(); con.close()

def upsert_vix(rows: List[Dict]):
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executemany(
        "INSERT OR REPLACE INTO vix (date,close) VALUES (?,?)",
        [(r["t"], r["c"]) for r in rows]
    )
    con.commit(); con.close()

def load_ohlcv_from_db(ticker: str, start: str, end: str) -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT date,open,high,low,close,volume FROM ohlcv "
        "WHERE ticker=? AND date>=? AND date<=? ORDER BY date",
        con, params=(ticker, start, end)
    )
    con.close()
    if df.empty: return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df.columns = ["Open","High","Low","Close","Volume"]
    return df

def load_vix_from_db(start: str, end: str) -> pd.Series:
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT date,close FROM vix WHERE date>=? AND date<=? ORDER BY date",
        con, params=(start, end)
    )
    con.close()
    if df.empty: return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"].rename("VIX")

# ─── Polygon REST API ─────────────────────────────────────────────────────────
_last_request_time = 0
_request_delay     = 0.5

def polygon_get(path: str, params: Dict = {}) -> Optional[Dict]:
    if not POLYGON_API_KEY:
        logger.warning("No POLYGON_API_KEY — options data unavailable")
        return None

    global _last_request_time
    params["apiKey"] = POLYGON_API_KEY
    max_retries = 3
    retry_delay = 2

    for attempt in range(max_retries):
        try:
            elapsed = time.time() - _last_request_time
            if elapsed < _request_delay:
                time.sleep(_request_delay - elapsed)
            _last_request_time = time.time()
            r = requests.get(f"{BASE_URL}{path}", params=params, timeout=15)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                if attempt < max_retries - 1:
                    logger.warning(f"Rate limited (429) — retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                    retry_delay *= 2
                    continue
            logger.error(f"Polygon REST error {path}: {e}")
            return None
        except Exception as e:
            logger.error(f"Polygon REST error {path}: {e}")
            return None

    return None

# ─── yfinance Stock Data ──────────────────────────────────────────────────────
def fetch_ohlcv_yfinance(ticker: str, start: str, end: str) -> List[Dict]:
    try:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True,
                         progress=False, threads=False)
        if df.empty:
            logger.warning(f"yfinance returned no data for {ticker}")
            return []
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        rows = []
        for idx, row in df.iterrows():
            rows.append({
                "t": idx.strftime("%Y-%m-%d"),
                "o": float(row["Open"]),
                "h": float(row["High"]),
                "l": float(row["Low"]),
                "c": float(row["Close"]),
                "v": float(row["Volume"]),
            })
        return rows
    except Exception as e:
        logger.error(f"yfinance OHLCV error {ticker}: {e}")
        return []

def fetch_vix_yfinance(start: str, end: str) -> List[Dict]:
    try:
        df = yf.download("^VIX", start=start, end=end, auto_adjust=True,
                         progress=False, threads=False)
        if df.empty:
            logger.warning("yfinance returned no VIX data")
            return []
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        rows = []
        for idx, row in df.iterrows():
            rows.append({"t": idx.strftime("%Y-%m-%d"), "c": float(row["Close"])})
        return rows
    except Exception as e:
        logger.error(f"yfinance VIX error: {e}")
        return []

def fetch_latest_quote_yfinance(ticker: str) -> Optional[float]:
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="2d")
        if hist.empty:
            return None
        return float(hist["Close"].iloc[-1])
    except Exception as e:
        logger.error(f"yfinance quote error {ticker}: {e}")
        return None

# ─── Refresh Functions ────────────────────────────────────────────────────────
def refresh_ohlcv(ticker: str) -> bool:
    end = date.today().strftime("%Y-%m-%d")
    start = (date.today() - timedelta(days=730)).strftime("%Y-%m-%d")
    rows = fetch_ohlcv_yfinance(ticker, start, end)
    if not rows:
        return False
    upsert_ohlcv(ticker, rows)
    logger.info(f"Refreshed OHLCV for {ticker}")
    return True

def refresh_vix() -> bool:
    end = date.today().strftime("%Y-%m-%d")
    start = (date.today() - timedelta(days=730)).strftime("%Y-%m-%d")
    rows = fetch_vix_yfinance(start, end)
    if not rows:
        return False
    upsert_vix(rows)
    logger.info("Refreshed VIX history")
    return True

def refresh_options(ticker: str) -> bool:
    if not POLYGON_API_KEY:
        return False
    end = date.today().strftime("%Y-%m-%d")
    start = (date.today() - timedelta(days=7)).strftime("%Y-%m-%d")
    data = polygon_get("/v3/snapshot/options", params={
        "underlying_asset": ticker,
        "limit": 1000
    })
    if not data or "results" not in data:
        return False
    rows = []
    ts = datetime.now(timezone.utc).isoformat()
    for opt in data["results"]:
        rows.append((
            ticker,
            opt["expiration_date"],
            opt["strike_price"],
            opt["option_type"],
            ts,
            opt.get("bid"),
            opt.get("ask"),
            opt.get("last_price"),
            opt.get("volume", 0),
            opt.get("open_interest", 0),
            opt.get("implied_volatility"),
            opt.get("greeks", {}).get("delta"),
            opt.get("greeks", {}).get("gamma"),
            opt.get("greeks", {}).get("theta"),
            opt.get("greeks", {}).get("vega")
        ))
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executemany("""
        INSERT OR REPLACE INTO options_chain (
            ticker, expiration, strike, option_type, last_updated,
            bid, ask, last_price, volume, open_interest,
            implied_volatility, delta, gamma, theta, vega
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    con.commit()
    con.close()
    logger.info(f"Refreshed options for {ticker} ({len(rows)} contracts)")
    return True

def load_options_from_db(ticker: str, expiration: Optional[str] = None, option_type: Optional[str] = None) -> List[Dict]:
    con = sqlite3.connect(DB_PATH)
    query = "SELECT * FROM options_chain WHERE ticker = ?"
    params = [ticker]
    if expiration:
        query += " AND expiration = ?"
        params.append(expiration)
    if option_type:
        query += " AND option_type = ?"
        params.append(option_type)
    query += " ORDER BY expiration, strike"
    df = pd.read_sql(query, con, params=params)
    con.close()
    return df.to_dict(orient="records")

# ─── Polygon WebSocket Feed ───────────────────────────────────────────────────
async def polygon_ws_feed():
    """
    Attempt Polygon WebSocket connection up to MAX_ATTEMPTS times.
    If connection closes within 5s of subscribing (plan restriction), stop permanently.
    Falls back to yfinance_quote_poller for REST-based quotes.
    """
    if not POLYGON_API_KEY:
        logger.warning("No POLYGON_API_KEY — skipping Polygon WS, using yfinance poller")
        return

    uri               = f"wss://socket.polygon.io/stocks?apiKey={POLYGON_API_KEY}"
    subscribe_tickers = [f"Q.{t}" for t in NDX100]
    MAX_ATTEMPTS      = 3

    for attempt in range(1, MAX_ATTEMPTS + 1):
        subscribe_time = 0.0
        try:
            async with websockets.connect(uri, ping_interval=20, open_timeout=15, close_timeout=5) as ws:
                await ws.send(json.dumps({"action": "auth", "params": POLYGON_API_KEY}))
                auth_raw = await asyncio.wait_for(ws.recv(), timeout=10)
                logger.info(f"Polygon WS auth response received (attempt {attempt})")
                try:
                    aj = json.loads(auth_raw)
                    if isinstance(aj, list) and aj:
                        if aj[0].get("status") in ("auth_failed", "error"):
                            logger.error(f"Polygon WS auth error: {aj[0].get('message')} — stopping")
                            return
                except Exception:
                    pass

                for i in range(0, len(subscribe_tickers), 20):
                    await ws.send(json.dumps({"action": "subscribe", "params": ",".join(subscribe_tickers[i:i+20])}))
                logger.info(f"Subscribed to {len(subscribe_tickers)} quote streams")
                subscribe_time = asyncio.get_event_loop().time()

                async for raw in ws:
                    try:
                        msgs = json.loads(raw)
                    except Exception:
                        continue
                    for msg in (msgs if isinstance(msgs, list) else [msgs]):
                        ev = msg.get("ev")
                        if ev == "status" and msg.get("status") == "error":
                            logger.warning(f"Polygon WS stream error: {msg.get('message')} — stopping")
                            return
                        if ev in ("Q", "T"):
                            ticker = msg.get("sym", "")
                            price  = round((msg.get("bp",0)+msg.get("ap",0))/2,4) if ev=="Q" else msg.get("p",0)
                            if price and price > 0:
                                live_quotes[ticker] = price
                                payload = json.dumps({"type":"quote","ticker":ticker,"price":price,"ts":msg.get("t",0)})
                                for client in list(ws_clients):
                                    try: await client.send_text(payload)
                                    except Exception: pass

        except websockets.exceptions.ConnectionClosedOK as e:
            uptime = asyncio.get_event_loop().time() - subscribe_time
            if uptime < 5.0:
                logger.warning(
                    f"Polygon WS closed {uptime:.1f}s after subscribe — plan restriction detected "
                    f"(attempt {attempt}/{MAX_ATTEMPTS})"
                )
                if attempt >= MAX_ATTEMPTS:
                    logger.error(
                        "Polygon WS plan restriction confirmed — stopped permanently. "
                        "yfinance REST poller will supply quotes instead."
                    )
                    return
                await asyncio.sleep(5 * attempt)
            else:
                logger.info(f"Polygon WS closed after {uptime:.0f}s")
                if attempt >= MAX_ATTEMPTS:
                    return
                await asyncio.sleep(5)

        except Exception as e:
            logger.error(f"Polygon WS error (attempt {attempt}): {e}")
            if attempt >= MAX_ATTEMPTS:
                return
            await asyncio.sleep(10)


async def yfinance_quote_poller():
    """
    REST fallback: fetch latest 1-min close for all NDX100 tickers every 60s.
    Only runs during market hours (9:30-16:00 ET, Mon-Fri).
    Broadcasts a quotes_snapshot message to all WS clients.
    """
    try:
        import pytz
        ET = pytz.timezone("America/New_York")
    except ImportError:
        from zoneinfo import ZoneInfo
        ET = ZoneInfo("America/New_York")

    logger.info("yfinance quote poller started (60s interval)")

    while True:
        try:
            now_et       = datetime.now(ET) if hasattr(ET, "localize") else datetime.now().astimezone(ET)
            is_weekday   = now_et.weekday() < 5
            market_open  = now_et.replace(hour=9,  minute=30, second=0, microsecond=0)
            market_close = now_et.replace(hour=16, minute=0,  second=0, microsecond=0)
            in_hours     = is_weekday and market_open <= now_et <= market_close

            if in_hours:
                updated = 0
                for i in range(0, len(NDX100), 20):
                    batch = NDX100[i:i+20]
                    try:
                        raw = await asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda b=" ".join(batch): yf.download(b, period="1d", interval="1m",
                                                                   progress=False, auto_adjust=True)
                        )
                        if hasattr(raw.columns, "levels"):
                            closes = raw["Close"].iloc[-1] if not raw.empty else {}
                            for t in batch:
                                try:
                                    p = float(closes[t])
                                    if p > 0: live_quotes[t] = p; updated += 1
                                except Exception: pass
                        elif not raw.empty:
                            p = float(raw["Close"].iloc[-1])
                            if p > 0: live_quotes[batch[0]] = p; updated += 1
                    except Exception as ex:
                        logger.debug(f"yfinance poll error batch {i}: {ex}")
                    await asyncio.sleep(0.5)

                if updated:
                    payload = json.dumps({"type":"quotes_snapshot","quotes":live_quotes,
                                          "ts":datetime.now(timezone.utc).isoformat()})
                    for client in list(ws_clients):
                        try: await client.send_text(payload)
                        except Exception: pass
                    logger.debug(f"yfinance poller: {updated}/{len(NDX100)} quotes updated")

        except Exception as e:
            logger.error(f"yfinance poller error: {e}")

        await asyncio.sleep(60)


# ─── Model Management ─────────────────────────────────────────────────────────
def load_model_from_disk() -> None:
    global model, scaler, model_meta
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        if os.path.exists(META_PATH):
            with open(META_PATH) as f:
                model_meta = json.load(f)
        logger.info("Loaded model from disk")
    else:
        logger.info("No saved model found")

def save_model(mdl, scl, acc, report, importances) -> Dict:
    joblib.dump(mdl, MODEL_PATH)
    joblib.dump(scl, SCALER_PATH)
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "accuracy": acc,
        "classification_report": report,
        "feature_importances": {k: float(v) for k, v in importances.items()},
        "n_estimators": mdl.n_estimators,
        "next_retrain": _next_retrain_date(),
        "feature_cols": FEATURE_COLS,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    return meta

def load_regime_models():
    """Load all regime-specific models from disk"""
    global regime_models, regime_scalers, regime_meta
    
    regimes = ["bull_low_vol", "bull_high_vol", "bear_low_vol", "bear_high_vol"]
    
    for regime in regimes:
        model_path = f"{MODEL_DIR}/{regime}_model.joblib"
        scaler_path = f"{MODEL_DIR}/{regime}_scaler.joblib"
        meta_path = f"{MODEL_DIR}/{regime}_meta.json"
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            regime_models[regime] = joblib.load(model_path)
            regime_scalers[regime] = joblib.load(scaler_path)
            
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    regime_meta[regime] = json.load(f)
            
            logger.info(f"Loaded model for regime: {regime}")
        else:
            logger.warning(f"No saved model for regime: {regime}")

def save_regime_model(regime: str, model: XGBClassifier, scaler: StandardScaler, meta: Dict):
    """Save regime-specific model to disk"""
    joblib.dump(model, f"{MODEL_DIR}/{regime}_model.joblib")
    joblib.dump(scaler, f"{MODEL_DIR}/{regime}_scaler.joblib")
    
    with open(f"{MODEL_DIR}/{regime}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    logger.info(f"Saved model for regime: {regime}")

def train_regime_models(
    ticker_dfs: Dict[str, pd.DataFrame],
    lookforward_days: int = 5
) -> Dict:
    """
    Train separate XGBoost models for each market regime
    
    Returns:
        Dict with training results per regime
    """
    global regime_models, regime_scalers, regime_meta
    
    logger.info("Training regime-specific models...")
    
    # Combine all ticker data
    all_data = []
    for ticker, df in ticker_dfs.items():
        if "regime" not in df.columns:
            continue
        df_copy = df.copy()
        df_copy["ticker"] = ticker
        all_data.append(df_copy)
    
    if not all_data:
        raise ValueError("No data with regime labels available")

    combined = pd.concat(all_data, ignore_index=True)

    # Sanity-check regime column
    if "regime" not in combined.columns or combined["regime"].isna().all():
        logger.warning("regime column missing or all-NaN — assigning 'bull_low_vol' to all rows as fallback")
        combined["regime"] = "bull_low_vol"

    logger.info(f"Regime distribution: {combined['regime'].value_counts().to_dict()}")
    
    # Calculate forward returns for labels
    combined["forward_return"] = combined.groupby("ticker")["Close"].pct_change(lookforward_days).shift(-lookforward_days)
    combined["label"] = (combined["forward_return"] > 0).astype(int)
    
    results = {}
    
    # Train model for each regime
    for regime in combined["regime"].unique():
        if regime == "unknown":
            continue
        
        regime_data = combined[combined["regime"] == regime].copy()
        
        # Remove rows with missing labels
        regime_data = regime_data.dropna(subset=["label"])
        
        if len(regime_data) < 100:
            logger.warning(f"Insufficient data for regime {regime}: {len(regime_data)} rows")
            continue
        
        # Prepare features and labels
        X = regime_data[FEATURE_COLS].values
        y = regime_data["label"].values
        
        # Remove any remaining NaNs
        mask = ~np.isnan(X).any(axis=1)
        X = X[mask]
        y = y[mask]
        
        if len(X) < 100:
            logger.warning(f"Too few valid samples for regime {regime} after cleaning")
            continue
        
        # Train/test split (80/20)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train XGBoost
        model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss"
        )
        
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_acc = model.score(X_train_scaled, y_train)
        test_acc = model.score(X_test_scaled, y_test)
        
        # Feature importances
        importances = dict(zip(FEATURE_COLS, model.feature_importances_))
        
        meta = {
            "regime": regime,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_accuracy": float(train_acc),
            "test_accuracy": float(test_acc),
            "feature_importances": {k: float(v) for k, v in importances.items()},
            "n_estimators": 100
        }
        
        # Save model
        regime_models[regime] = model
        regime_scalers[regime] = scaler
        regime_meta[regime] = meta
        
        save_regime_model(regime, model, scaler, meta)
        
        results[regime] = meta
        logger.info(
            f"Trained {regime}: train_acc={train_acc:.3f}, test_acc={test_acc:.3f}, "
            f"samples={len(X_train)+len(X_test)}"
        )
    
    return results

def predict_with_regime(
    features: np.ndarray,
    regime: str
) -> Tuple[float, int]:
    """
    Make prediction using regime-specific model
    
    Returns:
        (probability, prediction)
    """
    if regime not in regime_models or regime not in regime_scalers:
        # Fall back to any available model
        if regime_models:
            regime = list(regime_models.keys())[0]
        else:
            return 0.5, 0
    
    model = regime_models[regime]
    scaler = regime_scalers[regime]
    
    features_scaled = scaler.transform(features.reshape(1, -1))
    proba = model.predict_proba(features_scaled)[0, 1]
    pred = int(proba > 0.5)
    
    return float(proba), pred

# ─── Feature Engineering ──────────────────────────────────────────────────────
def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, pc = df["High"], df["Low"], df["Close"].shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()

def _compute_roc(s: pd.Series, n: int) -> pd.Series:
    return (s - s.shift(n)) / s.shift(n) * 100

def _compute_ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def _compute_macd(s: pd.Series) -> pd.Series:
    return _compute_ema(s, 12) - _compute_ema(s, 26)

def _compute_rsi(s: pd.Series, period: int = 14) -> pd.Series:
    d    = s.diff()
    gain = d.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    rs   = gain / loss.replace(0, float("inf"))
    return 100 - (100 / (1 + rs))

def _compute_cs_zscores(ticker_dfs: Dict[str, pd.DataFrame],
                         cs_map: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """Cross-sectional z-score across the universe per date (mirrors server.py v3)."""
    if not ticker_dfs or not cs_map:
        return ticker_dfs

    frames = []
    for ticker, df in ticker_dfs.items():
        tmp = df[list(cs_map.keys())].copy()
        tmp["ticker"] = ticker
        frames.append(tmp)

    combined            = pd.concat(frames)
    combined.index.name = "date"
    combined            = combined.reset_index()

    for src, dst in cs_map.items():
        def _zsc(grp):
            std = grp.std(ddof=0)
            return (grp - grp.mean()) / std if std > 0 else grp * 0
        combined[dst] = combined.groupby("date")[src].transform(_zsc)

    combined = combined.set_index(["date", "ticker"])
    for ticker, df in ticker_dfs.items():
        df.index.name = "date"
        for dst in cs_map.values():
            try:
                df[dst] = df.index.map(combined.xs(ticker, level="ticker")[dst]).astype(float)
            except KeyError:
                df[dst] = 0.0
        for dst in cs_map.values():
            df[dst] = df[dst].fillna(0.0)
        ticker_dfs[ticker] = df

    return ticker_dfs

def build_features(ticker: str, vix_series: pd.Series) -> Optional[pd.DataFrame]:
    end_str = date.today().strftime("%Y-%m-%d")
    start_str = (date.today() - timedelta(days=LOOKBACK_YEARS*365 + 100)).strftime("%Y-%m-%d")
    df = load_ohlcv_from_db(ticker, start_str, end_str)
    if df.empty or len(df) < 100:
        return None

    df["ATR14"] = _compute_atr(df, 14)
    df["ATR_pct"] = df["ATR14"] / df["Close"] * 100
    df["ROC10"] = _compute_roc(df["Close"], 10)
    df["ROC20"] = _compute_roc(df["Close"], 20)
    df["EMA20"] = _compute_ema(df["Close"], 20)
    df["EMA50"] = _compute_ema(df["Close"], 50)
    df["EMA_ratio"] = df["EMA20"] / df["EMA50"]
    df["Vol_ROC5"] = _compute_roc(df["Volume"], 5)
    macd = _compute_macd(df["Close"])
    sig = _compute_ema(macd, 9)
    df["MACD_hist"] = macd - sig

    df["RSI14"] = _compute_rsi(df["Close"], 14)

    # VIX join
    if not vix_series.empty:
        df = df.join(vix_series, how="left")
        df["VIX"] = df["VIX"].ffill().fillna(20.0)
    else:
        df["VIX"] = 20.0
    df["VIX_ROC5"] = _compute_roc(df["VIX"], 5).fillna(0)

    # Pre-fill CS columns
    for col in FEATURE_COLS:
        if col.startswith("CS_") and col not in df.columns:
            df[col] = 0.0

    # Drop rows with missing base features
    base_required = [c for c in FEATURE_COLS if not c.startswith("CS_")]
    df = df.dropna(subset=base_required)

    return df

def add_cross_sectional_zscores(ticker_dfs: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    return _compute_cs_zscores(ticker_dfs, CS_ZSCORE_MAP)

def train_model(all_data: List[pd.DataFrame]) -> Tuple[XGBClassifier, StandardScaler, float, str, Dict]:
    combined = pd.concat(all_data, ignore_index=True)
    X = combined[FEATURE_COLS].values
    y = combined["label"].values

    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X = X[mask]
    y = y[mask]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, eval_metric="logloss")
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    importances = dict(zip(FEATURE_COLS, model.feature_importances_))

    return model, scaler, acc, report, importances

def derive_signal(prob: float, ema_ratio: float, macd_hist: float, rsi14: float) -> str:
    if prob >= 0.65 and ema_ratio > 1 and macd_hist > 0 and rsi14 < 70:
        return "BUY"
    elif prob <= 0.40 or (ema_ratio < 1 and macd_hist < 0) or rsi14 > 80:
        return "SELL"
    return "HOLD"

def score_ticker(ticker: str, df: pd.DataFrame, vix_current: float) -> Optional[Dict]:
    if df.empty:
        return None

    row = df.iloc[-1]
    features = np.array([row[col] for col in FEATURE_COLS])
    if np.isnan(features).any():
        return None

    scaled = scaler.transform(features.reshape(1, -1))
    prob = model.predict_proba(scaled)[0, 1]

    signal = derive_signal(prob, row["EMA_ratio"], row["MACD_hist"], row["RSI14"])

    return {
        "ticker": ticker,
        "price": float(row["Close"]),
        "signal": signal,
        "xgb_prob": float(prob),
        "vix": vix_current,
        "atr_pct": float(row["ATR_pct"]),
        "rsi14": float(row["RSI14"]),
        "macd_hist": float(row["MACD_hist"]),
        "ema_ratio": float(row["EMA_ratio"]),
        "sparkline": [round(x, 2) for x in df["Close"].tail(30).tolist()],
        "macd_series": [round(x, 4) for x in df["MACD_hist"].tail(30).tolist()],
        "rsi_series":  [round(x, 2) for x in df["RSI14"].tail(30).tolist()],
        "volume":      int(row["Volume"]),
        "ema20":       round(float(row["EMA20"]), 2),
        "ema50":       round(float(row["EMA50"]), 2),
    }

# ─── Screening Pipeline ───────────────────────────────────────────────────────
async def run_screening_pipeline(force_retrain: bool = False) -> Dict:
    # Original pipeline code here, but since enhanced has run_enhanced_screening, use that as main

    # For combined, use the enhanced one as primary
    return await run_enhanced_screening(force_retrain)

async def run_enhanced_screening(force_retrain: bool = False):
    global current_regime, screener_cache
    
    logger.info("Starting enhanced screening pipeline...")
    
    # 1. Fetch VIX history
    vix_series = load_vix_from_db((date.today() - timedelta(days=730)).strftime("%Y-%m-%d"), date.today().strftime("%Y-%m-%d"))
    if vix_series.empty:
        vix_rows = fetch_vix_yfinance((date.today() - timedelta(days=730)).strftime("%Y-%m-%d"), date.today().strftime("%Y-%m-%d"))
        upsert_vix(vix_rows)
        vix_series = load_vix_from_db((date.today() - timedelta(days=730)).strftime("%Y-%m-%d"), date.today().strftime("%Y-%m-%d"))
    
    # 2. Detect current regime
    regime_info = regime_detector.get_current_regime(vix_history=vix_series)
    current_regime = regime_info["regime"]
    
    logger.info(f"Current regime: {current_regime}")
    
    # 3. Fetch OHLCV for all tickers
    ticker_dfs = {}
    start_str = (date.today() - timedelta(days=730)).strftime("%Y-%m-%d")
    end_str = date.today().strftime("%Y-%m-%d")
    for ticker in NDX100:
        df = load_ohlcv_from_db(ticker, start_str, end_str)
        if df.empty:
            rows = fetch_ohlcv_yfinance(ticker, start_str, end_str)
            if rows:
                upsert_ohlcv(ticker, rows)
                df = load_ohlcv_from_db(ticker, start_str, end_str)
        if not df.empty:
            ticker_dfs[ticker] = df
    # Fetch QQQ if missing (critical for regime)
    qqq_df = load_ohlcv_from_db("QQQ", start_str, end_str)
    if qqq_df.empty or len(qqq_df) < 200:
        logger.info("QQQ data missing or insufficient — fetching from yfinance")
        qqq_rows = fetch_ohlcv_yfinance("QQQ", start_str, end_str)
        if qqq_rows:
            upsert_ohlcv("QQQ", qqq_rows)
            qqq_df = load_ohlcv_from_db("QQQ", start_str, end_str)
    
    if qqq_df.empty:
        logger.error("Failed to load/fetch QQQ data — regime detection may be inaccurate")
    # 4. Try add_regime_to_dataframe (may not work if index types mismatch)
    try:
        ticker_dfs = regime_detector.add_regime_to_dataframe(ticker_dfs, vix_series)
    except Exception as e:
        logger.warning(f"add_regime_to_dataframe failed: {e} — will assign regime after feature build")

    # 5. Compute features per ticker (build_features reloads from DB, losing regime column)
    #    Compute QQQ 200MA for regime labelling while we have the data available
    qqq_200ma = None
    qqq_price = None
    if not qqq_df.empty and len(qqq_df) >= 200:
        qqq_200ma = qqq_df["Close"].rolling(200).mean()
        qqq_price = qqq_df["Close"]
    else:
        logger.warning("Insufficient QQQ data for 200MA — using fallback regime logic")

    # VIX 50th percentile threshold for high/low vol split
    vix_p50 = float(vix_series.quantile(0.50)) if not vix_series.empty else 20.0

    def _assign_regime_col(feat_df: pd.DataFrame) -> pd.DataFrame:
        """Assign per-row regime label using VIX and QQQ 200MA on aligned index."""
        if "regime" in feat_df.columns and feat_df["regime"].notna().any() and (feat_df["regime"] != "unknown").any():
            return feat_df  # already populated correctly

        vix_aligned = vix_series.reindex(feat_df.index, method="ffill").fillna(vix_p50)

        if qqq_200ma is not None and qqq_price is not None:
            qqq_p_aligned  = qqq_price.reindex(feat_df.index, method="ffill")
            qqq_ma_aligned = qqq_200ma.reindex(feat_df.index, method="ffill")
            bull_mask = qqq_p_aligned > qqq_ma_aligned
        else:
            # Fallback: use current regime to determine bull/bear
            bull_mask = pd.Series(current_regime.startswith("bull"), index=feat_df.index)

        high_vol_mask = vix_aligned >= vix_p50

        feat_df = feat_df.copy()
        feat_df["regime"] = "bull_low_vol"  # default
        feat_df.loc[ bull_mask & ~high_vol_mask, "regime"] = "bull_low_vol"
        feat_df.loc[ bull_mask &  high_vol_mask, "regime"] = "bull_high_vol"
        feat_df.loc[~bull_mask & ~high_vol_mask, "regime"] = "bear_low_vol"
        feat_df.loc[~bull_mask &  high_vol_mask, "regime"] = "bear_high_vol"
        return feat_df

    featured_dfs = {}
    for ticker, raw_df in ticker_dfs.items():
        # Grab regime column from add_regime_to_dataframe result if it worked
        pre_regime = raw_df[["regime"]].copy() if "regime" in raw_df.columns else None

        feat_df = build_features(ticker, vix_series)
        if feat_df is None or feat_df.empty:
            continue

        # Try to restore regime from pre-computed column first
        if pre_regime is not None:
            try:
                feat_df = feat_df.join(pre_regime, how="left")
                feat_df["regime"] = feat_df["regime"].ffill()
            except Exception:
                pass

        # Always run inline assignment as fallback / correction for NaNs/unknowns
        feat_df = _assign_regime_col(feat_df)
        featured_dfs[ticker] = feat_df

    ticker_dfs = featured_dfs

    # Verify regime column populated
    sample = next(iter(ticker_dfs.values()), pd.DataFrame())
    if "regime" not in sample.columns or sample["regime"].isna().all():
        logger.error("regime column still missing after all attempts — assigning current_regime to all rows")
        for t in ticker_dfs:
            ticker_dfs[t]["regime"] = current_regime
    
    # 6. Add CS z-scores
    ticker_dfs = add_cross_sectional_zscores(ticker_dfs)
    
    # 7. Train if needed
    if force_retrain or not regime_models:
        train_regime_models(ticker_dfs, LOOKFORWARD_DAYS)
    
    # 8. Score
    results = []
    vix_current = float(vix_series.iloc[-1]) if not vix_series.empty else 20.0
    for ticker, df in ticker_dfs.items():
        if df.empty:
            continue
        latest = df.iloc[-1]
        features = np.array([latest[col] for col in FEATURE_COLS])
        if np.isnan(features).any():
            continue
        row_regime = latest.get("regime", current_regime)
        xgb_prob, xgb_pred = predict_with_regime(features, row_regime)
        price = latest["Close"]
        atr = latest["ATR14"]
        position_sizing = risk_manager.calculate_position_size(ticker, price, atr, xgb_prob, SECTOR_MAP.get(ticker, "Unknown"))
        results.append({
            "ticker": ticker,
            "price": price,
            "atr": atr,
            "ema_ratio": float(latest.get("EMA_ratio", 1.0)),
            "macd_hist": float(latest.get("MACD_hist", 0.0)),
            "rsi14": float(latest.get("RSI14", 50.0)),
            "signal": derive_signal(xgb_prob, latest.get("EMA_ratio", 1.0), latest.get("MACD_hist", 0.0), latest.get("RSI14", 50.0)),
            "xgb_prob": xgb_prob,
            "xgb_pred": xgb_pred,
            "regime": row_regime,
            "vix": vix_current,
            "position_size": position_sizing["shares"],
            "dollar_size": position_sizing["dollar_size"],
            "risk_dollars": position_sizing["risk_dollars"],
            "stop_loss": position_sizing["stop_loss"],
            "can_trade": position_sizing["can_trade"],
            "sizing_reason": position_sizing["reason"],
        })
    
    results.sort(key=lambda x: x["xgb_prob"], reverse=True)
    screener_cache = results

    # ── Auto-trade top signals via Alpaca (only if ALPACA_ENABLED=true) ────────
    if alpaca_trader and alpaca_trader.enabled:
        if alpaca_trader and alpaca_trader.enabled:
           top_signals = [
               r for r in results
               if r.get("signal") in ("BUY", "SELL")
               and r.get("can_trade", False)    # ← respect risk manager
           ][:3]
        for sig in top_signals:
            async def _safe_trade(s=sig):
                try:
                    await alpaca_trader.execute_from_signal(s)
                except RuntimeError as e:
                    logger.warning(f"[Alpaca] Auto-trade skipped for {s.get('ticker')}: {e}")
                except Exception as e:
                    logger.error(f"[Alpaca] Auto-trade error for {s.get('ticker')}: {e}")
            asyncio.create_task(_safe_trade())
    
    return clean_nan_values({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "current_regime": current_regime,
        "regime_info": regime_info,
        "models_loaded": list(regime_models.keys()),
        "tickers_screened": len(results),
        "risk_manager_status": risk_manager.get_portfolio_status(),
        "stocks": results
    })
async def startup_screening():
    await asyncio.sleep(2)
    try:
        await run_screening_pipeline()
    except Exception as e:
        logger.error(f"Startup screening failed: {e}")

async def scheduled_retrain():
    logger.info("=== MONTHLY SCHEDULED RETRAIN TRIGGERED ===")
    await run_enhanced_screening(force_retrain=True)

# ─── REST Endpoints ───────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return clean_nan_values({
        "status": "ok",
        "version": "4.0.0",
        "current_regime": current_regime,
        "models_loaded": list(regime_models.keys()),
        "risk_manager_capital": risk_manager.capital if risk_manager else 0,
        "stocks_cached": len(screener_cache),
        "utc_now": datetime.now(timezone.utc).isoformat()
    })

@app.get("/api/model")
async def get_model_info():
    """Return metadata for all regime-specific models. Returns partial data if models not yet trained."""

    # Aggregate from regime_meta if available
    all_test_acc = [m.get("test_accuracy", 0) for m in regime_meta.values()] if regime_meta else []
    best_acc     = max(all_test_acc) if all_test_acc else None
    avg_acc      = sum(all_test_acc) / len(all_test_acc) if all_test_acc else None
    latest_meta  = max(regime_meta.values(), key=lambda m: m.get("trained_at", "")) if regime_meta else {}

    # Also pull from legacy model_meta if regime_meta is empty
    if not regime_meta and model_meta:
        avg_acc    = model_meta.get("accuracy") or model_meta.get("test_accuracy")
        best_acc   = avg_acc
        latest_meta = model_meta

    # Merge feature importances across regimes (average)
    fi_combined: Dict[str, list] = {}
    for meta in regime_meta.values():
        for feat, val in meta.get("feature_importances", {}).items():
            fi_combined.setdefault(feat, []).append(float(val))
    # Fall back to top-level model_meta feature importances
    if not fi_combined and model_meta.get("feature_importances"):
        fi_combined = {k: [float(v)] for k, v in model_meta["feature_importances"].items()}
    fi_avg = {k: sum(v)/len(v) for k, v in fi_combined.items()}

    return clean_nan_values({
        # Top-level summary
        "accuracy":          avg_acc,
        "best_accuracy":     best_acc,
        "trained_at":        latest_meta.get("trained_at"),
        "n_estimators":      latest_meta.get("n_estimators", 100),
        "next_retrain":      _next_retrain_date(),
        "lookforward_days":  LOOKFORWARD_DAYS,
        "lookback_years":    LOOKBACK_YEARS,
        "tickers_trained":   len(NDX100),
        "feature_cols":      FEATURE_COLS,
        "feature_importances": fi_avg,
        "current_regime":    current_regime,
        "is_retraining":     is_retraining,

        # Per-regime breakdown — empty dict if no regime models yet
        "regime_models": {
            regime: {
                "train_accuracy": meta.get("train_accuracy"),
                "test_accuracy":  meta.get("test_accuracy"),
                "train_samples":  meta.get("train_samples"),
                "test_samples":   meta.get("test_samples"),
                "trained_at":     meta.get("trained_at"),
                "n_estimators":   meta.get("n_estimators", 100),
                "feature_importances": meta.get("feature_importances", {}),
            }
            for regime, meta in regime_meta.items()
        },
        "active_regimes": list(regime_models.keys()),
        "models_trained":  len(regime_models),
    })


async def get_regime():
    if regime_detector is None:
        raise HTTPException(500, "Regime detector not initialized")
    
    regime_info = regime_detector.get_current_regime()
    
    return clean_nan_values({
        **regime_info,
        "available_models": list(regime_models.keys()),
        "model_stats": {
            regime: {
                "accuracy": meta.get("test_accuracy"),
                "samples": meta.get("train_samples", 0) + meta.get("test_samples", 0),
                "trained_at": meta.get("trained_at")
            }
            for regime, meta in regime_meta.items()
        }
    })

@app.get("/api/screener")
async def get_screener(refresh: bool = False):
    if refresh or not screener_cache:
        result = await run_enhanced_screening()
        return clean_nan_values(result)
    
    return clean_nan_values({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "current_regime": current_regime,
        "tickers_screened": len(screener_cache),
        "stocks": screener_cache,
        "risk_manager_status": risk_manager.get_portfolio_status()
    })

@app.get("/api/ohlcv/{ticker}")
async def get_ohlcv(ticker: str, days: int = 120):
    """Return OHLCV + indicators for the last N trading days from the local DB.
    Falls back to yfinance if the DB is empty for this ticker."""
    ticker = ticker.upper()
    end_str   = date.today().strftime("%Y-%m-%d")
    start_str = (date.today() - timedelta(days=days + 60)).strftime("%Y-%m-%d")  # +60 buffer for EMA warmup

    df = load_ohlcv_from_db(ticker, start_str, end_str)
    if df.empty or len(df) < 10:
        rows = fetch_ohlcv_yfinance(ticker, start_str, end_str)
        if rows:
            upsert_ohlcv(ticker, rows)
            df = load_ohlcv_from_db(ticker, start_str, end_str)

    if df.empty:
        raise HTTPException(404, f"No OHLCV data for {ticker}")

    # Compute indicators on the full range, then trim to requested days
    df = df.copy()
    df["EMA20"]     = _compute_ema(df["Close"], 20)
    df["EMA50"]     = _compute_ema(df["Close"], 50)
    df["ATR14"]     = _compute_atr(df, 14)
    macd            = _compute_macd(df["Close"])
    sig             = _compute_ema(macd, 9)
    df["MACD_hist"] = macd - sig

    df = df.tail(days).reset_index()  # 'date' becomes a column after reset_index

    records = []
    for _, row in df.iterrows():
        records.append({
            "date":      str(row["date"])[:10],
            "open":      round(float(row["Open"]),  4),
            "high":      round(float(row["High"]),  4),
            "low":       round(float(row["Low"]),   4),
            "close":     round(float(row["Close"]), 4),
            "volume":    int(row.get("Volume", 0)),
            "ema20":     round(float(row["EMA20"]),     4),
            "ema50":     round(float(row["EMA50"]),     4),
            "atr14":     round(float(row["ATR14"]),     4),
            "macd_hist": round(float(row["MACD_hist"]), 6),
        })

    return {"ticker": ticker, "days": len(records), "candles": records}


@app.get("/api/options/{ticker}")
async def get_options_analysis(ticker: str):
    ticker = ticker.upper()
    
    # Get stock from cache
    stock = next((s for s in screener_cache if s["ticker"] == ticker), None)
    if not stock:
        raise HTTPException(404, f"{ticker} not in screener cache")
    
    # Load options chain
    chain_df = pd.DataFrame(load_options_from_db(ticker))
    
    if chain_df.empty:
        refresh_options(ticker)
        chain_df = pd.DataFrame(load_options_from_db(ticker))
    
    if chain_df.empty:
        raise HTTPException(404, f"No options data for {ticker}")
    
    # Get IV history (simplified - use VIX as proxy)
    vix_history = load_vix_from_db((date.today() - timedelta(days=365)).strftime("%Y-%m-%d"), date.today().strftime("%Y-%m-%d"))
    iv_current = chain_df["implied_volatility"].median()
    
    # Calculate IV rank
    iv_rank = options_analyzer.calculate_iv_rank(iv_current, vix_history / 100)
    
    # Find trade candidates
    candidates = options_analyzer.rank_trade_candidates(
        stock_price=stock["price"],
        atr=stock["atr"],
        iv_current=iv_current,
        iv_rank=iv_rank,
        chain=chain_df
    )
    
    # Expected move analysis
    em_analysis = options_analyzer.compare_expected_move_to_atr(
        stock["price"],
        iv_current,
        30,
        stock["atr"]
    )
    
    return clean_nan_values({
        "ticker": ticker,
        "stock_price": stock["price"],
        "atr": stock["atr"],
        "regime": stock["regime"],
        "iv_current": iv_current,
        "iv_rank": iv_rank,
        "expected_move_analysis": em_analysis,
        "trade_candidates": candidates[:5],
        "total_contracts": len(chain_df)
    })

@app.get("/api/portfolio")
async def get_portfolio():
    if risk_manager is None:
        raise HTTPException(500, "Risk manager not initialized")
    
    status = risk_manager.get_portfolio_status()
    
    return clean_nan_values({
        **status,
        "current_regime": current_regime,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })

@app.post("/api/retrain")
async def force_retrain():
    """Force retrain all regime models"""
    try:
        result = await run_enhanced_screening(force_retrain=True)
        return clean_nan_values({
            "status": "success",
            "message": "Regime models retrained successfully",
            "models_trained": list(regime_models.keys()),
            "started_at": datetime.now(timezone.utc).isoformat()
        })
    except Exception as e:
        raise HTTPException(500, f"Retrain failed: {str(e)}")

# ─── Alpaca Trading Endpoints ─────────────────────────────────────────────────

@app.get("/api/alpaca/account")
async def get_alpaca_account():
    """Return Alpaca account equity, buying power, paper/live mode."""
    if alpaca_trader is None:
        raise HTTPException(503, "Alpaca trader not initialized")
    return clean_nan_values(await alpaca_trader.get_account())

@app.get("/api/alpaca/market-status")
async def get_market_status():
    if alpaca_trader is None:
        raise HTTPException(503, "Alpaca trader not initialized")
    return alpaca_trader.market_status()

@app.get("/api/alpaca/positions")
async def get_alpaca_positions():
    """Return all open Alpaca positions (stock + options)."""
    if alpaca_trader is None:
        raise HTTPException(503, "Alpaca trader not initialized")
    positions = await alpaca_trader.get_open_positions()
    return clean_nan_values({"positions": positions, "count": len(positions)})

@app.get("/api/alpaca/trades")
async def get_alpaca_trades():
    """Return in-memory trade log for this session."""
    if alpaca_trader is None:
        raise HTTPException(503, "Alpaca trader not initialized")
    return clean_nan_values({
        "trades": alpaca_trader.trade_log,
        "count": len(alpaca_trader.trade_log),
        "enabled": alpaca_trader.enabled,
        "paper": alpaca_trader.is_paper,
    })

@app.post("/api/alpaca/trade")
async def manual_trade(request: Request):
    """
    Execute an options order from the dashboard.
    Body for spread: { order_type: "spread", ticker, direction, qty }
    Body for single: { order_type: "single", ticker, option_type, side, qty, strike (opt), expiry_days (opt) }
    """
    if alpaca_trader is None:
        raise HTTPException(503, "Alpaca trader not initialized")
    if not alpaca_trader.enabled:
        raise HTTPException(400, "ALPACA_ENABLED=false — set it to 'true' in .env to enable trading")

    body       = await request.json()
    order_type = str(body.get("order_type", "spread")).lower()
    ticker     = str(body.get("ticker", "")).upper()
    qty        = max(1, int(body.get("qty", 1)))

    if not ticker:
        raise HTTPException(400, "ticker is required")

    # Resolve current price
    price = (
        live_quotes.get(ticker)
        or next((s["price"] for s in screener_cache if s["ticker"] == ticker), None)
    )
    if not price:
        raise HTTPException(404, f"No price data for {ticker} — run screener first or wait for quote update")

    try:
        if order_type == "single":
            option_type = str(body.get("option_type", "call")).lower()
            side        = str(body.get("side", "buy")).lower()
            strike      = body.get("strike")
            strike      = float(strike) if strike else None
            expiry_days = int(body.get("expiry_days", 30))

            if option_type not in ("call", "put"):
                raise HTTPException(400, "option_type must be 'call' or 'put'")
            if side not in ("buy", "sell"):
                raise HTTPException(400, "side must be 'buy' or 'sell'")

            record = await alpaca_trader.place_single_leg(
                underlying=ticker,
                option_type=option_type,
                side=side,
                underlying_price=price,
                qty=qty,
                strike=strike,
                expiry_days=expiry_days,
                signal_meta={"manual": True, "regime": current_regime},
            )

        else:  # spread
            direction = str(body.get("direction", "bull")).lower()
            if direction not in ("bull", "bear"):
                raise HTTPException(400, "direction must be 'bull' or 'bear'")

            record = await alpaca_trader.place_credit_spread(
                underlying=ticker,
                direction=direction,
                underlying_price=price,
                qty=qty,
                signal_meta={"manual": True, "regime": current_regime},
            )

    except RuntimeError as e:
        logger.error(f"[Alpaca] Order failed for {ticker}: {e}")
        raise HTTPException(422, str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[Alpaca] Unexpected error for {ticker}: {e}", exc_info=True)
        raise HTTPException(500, f"Unexpected error: {str(e)[:200]}")

    return clean_nan_values(record)

@app.delete("/api/alpaca/position/{symbol}")
async def close_alpaca_position(symbol: str):
    """Close a specific position by symbol."""
    if alpaca_trader is None:
        raise HTTPException(503, "Alpaca trader not initialized")
    success = await alpaca_trader.close_position(symbol.upper())
    if not success:
        raise HTTPException(502, f"Failed to close {symbol}")
    return {"status": "closed", "symbol": symbol.upper()}

# ─── AI Analysis Endpoint ─────────────────────────────────────────────────────

@app.post("/api/ai/analyze")
async def ai_analyze(request: Request):
    """
    Proxy Claude API call server-side to avoid browser CORS restrictions.
    Body: { prompt: str, max_tokens: int (optional) }
    Requires ANTHROPIC_API_KEY in .env
    """
    if not ANTHROPIC_API_KEY:
        raise HTTPException(503, "ANTHROPIC_API_KEY not set in .env — add it to enable AI analysis")

    body       = await request.json()
    prompt     = str(body.get("prompt", "")).strip()
    max_tokens = int(body.get("max_tokens", 500))

    if not prompt:
        raise HTTPException(400, "prompt is required")

    payload = {
        "model":      "claude-sonnet-4-6",
        "max_tokens": max_tokens,
        "messages":   [{"role": "user", "content": prompt}],
    }

    try:
        resp = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key":         ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type":      "application/json",
                },
                json=payload,
                timeout=30,
            )
        )
    except requests.exceptions.Timeout:
        raise HTTPException(504, "Anthropic API timeout")
    except requests.exceptions.ConnectionError as e:
        raise HTTPException(502, f"Could not reach Anthropic API: {e}")

    if resp.status_code == 401:
        raise HTTPException(401, "Invalid ANTHROPIC_API_KEY — check your .env file")
    if resp.status_code == 429:
        raise HTTPException(429, "Anthropic rate limit — try again in a moment")
    if not resp.ok:
        raise HTTPException(resp.status_code, f"Anthropic API error: {resp.text[:200]}")

    data = resp.json()
    text = "".join(block.get("text", "") for block in data.get("content", []))
    return {"text": text, "model": data.get("model", ""), "usage": data.get("usage", {})}


# ─── WebSocket endpoint ───────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    logger.info(f"WS client connected. Total: {len(ws_clients)}")

    try:
        msg = clean_nan_values({
            "type":         "snapshot",
            "quotes":       live_quotes,
            "ts":           datetime.now(timezone.utc).isoformat(),
            "accuracy":     model_meta.get("accuracy"),
            "next_retrain": _next_retrain_date(),
        })
        await ws.send_text(json.dumps(msg))

        while True:
            data = await asyncio.wait_for(ws.receive_text(), timeout=30)
            if data == "ping":
                await ws.send_text("pong")

    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    except Exception as e:
        logger.debug(f"WS error: {e}")
    finally:
        if ws in ws_clients:
            ws_clients.remove(ws)
        logger.info(f"WS client disconnected. Total: {len(ws_clients)}")

# Serve static files
app.mount("/static", StaticFiles(directory=".", html=True), name="static")

@app.get("/")
async def root():
    """Serve the dashboard HTML"""
    return FileResponse("dashboard.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)