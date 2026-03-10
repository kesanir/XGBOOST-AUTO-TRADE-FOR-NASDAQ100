
"""
Regime Detection Module
========================
Identifies market regimes based on:
  - QQQ vs 200-day moving average (trend)
  - VIX percentile (fear gauge)
  - 20-day realized volatility (recent turbulence)

Regimes:
  1. "bull_low_vol"   — QQQ > 200MA, VIX < 50th percentile, RV < median
  2. "bull_high_vol"  — QQQ > 200MA, VIX >= 50th percentile or RV >= median
  3. "bear_low_vol"   — QQQ < 200MA, VIX < 50th percentile, RV < median
  4. "bear_high_vol"  — QQQ < 200MA, VIX >= 50th percentile or RV >= median

Usage:
    from regime_detector import RegimeDetector
    
    detector = RegimeDetector()
    regime = detector.get_current_regime(df, vix_history)
    # Returns: {"regime": "bull_low_vol", "qqq_above_200ma": True, "vix_pct": 35.2, "rv_20d": 18.5}
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional
import yfinance as yf
from datetime import datetime, timedelta

_log = logging.getLogger("enhanced-engine")


def to_number(val) -> float:
    """Safely coerce a variety of pandas/numpy scalars or 1-element containers to float.

    - Uses `.item()` when available for pandas/numpy scalars
    - Falls back to extracting the last element via `.iloc` for Series-like objects
    - Handles arrays of size 1
    - Returns `float('nan')` on failure
    """
    # numpy / pandas scalar
    if hasattr(val, "item"):
        try:
            return float(val.item())
        except Exception:
            pass

    # pandas Series / Index-like
    if hasattr(val, "iloc"):
        try:
            x = val.iloc[-1]
            if hasattr(x, "item"):
                return float(x.item())
            return float(x)
        except Exception:
            pass

    # numpy array or other sequence
    try:
        arr = np.asarray(val)
        if arr.size == 1:
            return float(arr.item())
    except Exception:
        pass

    try:
        return float(val)
    except Exception:
        return float("nan")


class RegimeDetector:
    """Market regime detection based on QQQ trend, VIX, and realized volatility"""
    
    def __init__(self, lookback_days: int = 252):
        """
        Args:
            lookback_days: Days of VIX history for percentile calculation (default: 1 year)
        """
        self.lookback_days = lookback_days
        self.vix_cache = None
        self.last_vix_update = None
        
    def fetch_qqq_data(self, days: int = 250) -> pd.DataFrame:
        """Fetch QQQ OHLC data for 200MA calculation"""
        end = datetime.now()
        start = end - timedelta(days=days)

        qqq = yf.download("QQQ", start=start, end=end, auto_adjust=True, progress=False)
        if qqq.empty:
            raise ValueError("Failed to fetch QQQ data")
        # yfinance >=0.2 returns MultiIndex columns (field, ticker) for single-ticker downloads
        if isinstance(qqq.columns, pd.MultiIndex):
            qqq.columns = qqq.columns.get_level_values(0)
        return qqq
    
    def fetch_vix_history(self, days: Optional[int] = None) -> pd.Series:
        """Fetch VIX historical data for percentile calculation"""
        if days is None:
            days = self.lookback_days
            
        # Use cache if recent
        if (self.vix_cache is not None and 
            self.last_vix_update is not None and
            (datetime.now() - self.last_vix_update).total_seconds() < 3600):
            return self.vix_cache
        
        end = datetime.now()
        start = end - timedelta(days=days)
        
        vix = yf.download("^VIX", start=start, end=end, progress=False)
        if vix.empty:
            raise ValueError("Failed to fetch VIX data")
        
        self.vix_cache = vix["Close"]
        self.last_vix_update = datetime.now()
        return self.vix_cache
    
    def calculate_realized_volatility(self, df: pd.DataFrame, period: int = 20) -> float:
        """
        Calculate realized volatility over the last N days (annualized)
        
        Args:
            df: DataFrame with 'Close' prices
            period: Lookback period in days
            
        Returns:
            Annualized realized volatility as percentage
        """
        if len(df) < period + 1:
            return np.nan
        
        returns = df["Close"].pct_change(fill_method=None).iloc[-period:]
        rv = returns.std() * np.sqrt(252) * 100  # Annualized %
        # Ensure we return a scalar float using .item() for numpy/pandas types
        return rv.item() if hasattr(rv, 'item') else float(rv)
    
    def calculate_vix_percentile(self, current_vix: float, vix_history: pd.Series) -> float:
        """
        Calculate VIX percentile rank over historical period
        
        Args:
            current_vix: Current VIX level
            vix_history: Historical VIX series
            
        Returns:
            Percentile rank (0-100)
        """
        if len(vix_history) < 20:
            return 50.0  # Default to median if insufficient data
        
        percentile = (vix_history < current_vix).sum() / len(vix_history) * 100
        return percentile.item() if hasattr(percentile, 'item') else float(percentile)
    
    def get_regime(
        self,
        qqq_price: float,
        qqq_ma200: float,
        vix_percentile: float,
        rv_20d: float,
        rv_median: float = 15.0
    ) -> str:
        """
        Classify market regime based on inputs
        
        Args:
            qqq_price: Current QQQ price
            qqq_ma200: QQQ 200-day moving average
            vix_percentile: VIX percentile rank (0-100)
            rv_20d: 20-day realized volatility
            rv_median: Median realized volatility threshold (default: 15%)
            
        Returns:
            Regime label: bull_low_vol, bull_high_vol, bear_low_vol, bear_high_vol
        """
        qqq_price = to_number(qqq_price)
        qqq_ma200 = to_number(qqq_ma200)
        vix_percentile = to_number(vix_percentile)
        rv_20d = to_number(rv_20d)
        rv_median = to_number(rv_median)

        # Ensure boolean scalars (coerce numpy/pandas scalars safely)
        try:
            is_bull = bool(np.asarray(qqq_price > qqq_ma200).item())
        except Exception:
            is_bull = bool(qqq_price > qqq_ma200)

        try:
            vix_high = np.asarray(vix_percentile >= 50.0)
            rv_high = np.asarray(rv_20d >= rv_median)
            is_high_vol = bool(np.logical_or(vix_high, rv_high).item())
        except Exception:
            is_high_vol = (vix_percentile >= 50.0) or (rv_20d >= rv_median)

        if is_bull:
            return "bull_high_vol" if is_high_vol else "bull_low_vol"
        else:
            return "bear_high_vol" if is_high_vol else "bear_low_vol"
    
    def get_current_regime(
        self,
        qqq_df: Optional[pd.DataFrame] = None,
        vix_history: Optional[pd.Series] = None,
        current_vix: Optional[float] = None
    ) -> Dict:
        """
        Get current market regime with all context
        
        Args:
            qqq_df: QQQ DataFrame (if None, will fetch)
            vix_history: VIX history (if None, will fetch)
            current_vix: Current VIX level (if None, will use latest from history)
            
        Returns:
            Dictionary with regime, metrics, and boolean flags
        """
        # Fetch data if not provided
        if qqq_df is None:
            qqq_df = self.fetch_qqq_data()
        
        if vix_history is None:
            vix_history = self.fetch_vix_history()
        
        if current_vix is None:
            current_vix = vix_history.iloc[-1]
        
        # Calculate metrics
        qqq_price = to_number(qqq_df["Close"].iloc[-1])
        qqq_ma200 = to_number(qqq_df["Close"].rolling(200).mean().iloc[-1])
        current_vix = to_number(current_vix)
        vix_pct = self.calculate_vix_percentile(current_vix, vix_history)
        rv_20d = self.calculate_realized_volatility(qqq_df, period=20)
        
        # Calculate median RV over history for threshold
        rv_history = []
        for i in range(20, len(qqq_df)):
            rv_val = self.calculate_realized_volatility(
                qqq_df.iloc[:i], period=20
            )
            if not np.isnan(rv_val):
                rv_history.append(rv_val)
        rv_median = np.median(rv_history) if rv_history else 15.0
        
        regime = self.get_regime(qqq_price, qqq_ma200, vix_pct, rv_20d, rv_median)
        
        return {
            "regime": regime,
            "qqq_price": qqq_price,
            "qqq_ma200": qqq_ma200,
            "qqq_above_200ma": qqq_price > qqq_ma200,
            "vix_current": current_vix,
            "vix_percentile": vix_pct,
            "rv_20d": rv_20d,
            "rv_median": rv_median,
            "is_high_vol": (vix_pct >= 50.0) or (rv_20d >= rv_median),
            "timestamp": datetime.now().isoformat()
        }
    
    def add_regime_to_dataframe(
        self,
        ticker_dfs: Dict[str, pd.DataFrame],
        vix_history: pd.Series,
        qqq_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Add regime column to each ticker's DataFrame
        
        Args:
            ticker_dfs: Dict of {ticker: DataFrame with OHLCV}
            vix_history: VIX historical series
            qqq_df: QQQ DataFrame (if None, will fetch)
            
        Returns:
            Updated ticker_dfs with 'regime' column added
        """
        if qqq_df is None:
            qqq_df = self.fetch_qqq_data(days=max(250, len(vix_history) + 50))

        _log.debug(f"  [regime] qqq_df shape={qqq_df.shape}, vix len={len(vix_history)}")

        # Align QQQ data with VIX index
        qqq_aligned = qqq_df.reindex(vix_history.index, method="ffill")
        _log.debug(f"  [regime] qqq_aligned shape={qqq_aligned.shape}, cols={list(qqq_aligned.columns)}")

        # Vectorized 200MA
        qqq_ma200 = qqq_aligned["Close"].rolling(200, min_periods=100).mean()
        _log.debug("  [regime] 200MA done")

        # Vectorized rolling 20-day realized volatility (annualized %)
        log_ret = np.log(qqq_aligned["Close"] / qqq_aligned["Close"].shift(1))
        rv_series = log_ret.rolling(20, min_periods=20).std() * np.sqrt(252) * 100
        _log.debug("  [regime] RV series done")

        # Vectorized rolling RV median
        rv_median_rolling = rv_series.rolling(252, min_periods=60).median()
        _log.debug("  [regime] RV median done")

        # Vectorized VIX percentile rank using rolling window
        # Window of 253 so arr[-1] is current day, arr[:-1] is the 252-day lookback
        def _pct_rank(arr: np.ndarray) -> float:
            return float((arr[:-1] < arr[-1]).sum() / (len(arr) - 1) * 100) if len(arr) > 1 else 50.0

        _log.debug("  [regime] computing VIX pct rank...")
        vix_pct_series = vix_history.rolling(253, min_periods=21).apply(_pct_rank, raw=True)
        _log.debug("  [regime] VIX pct rank done")

        # Build a vectorized regime series over the VIX/QQQ shared index
        qqq_price = qqq_aligned["Close"]
        vix_pct_filled = vix_pct_series.fillna(50.0)
        rv_med_filled = rv_median_rolling.fillna(15.0)

        # Convert to plain numpy bool arrays — pandas Series with NaN produce non-boolean
        # values under & / ~ which np.select rejects ("invalid entry 0 in condlist")
        valid    = (~(qqq_price.isna() | qqq_ma200.isna() | rv_series.isna())).to_numpy(dtype=bool, na_value=False)
        is_bull  = (qqq_price > qqq_ma200).to_numpy(dtype=bool, na_value=False)
        is_high_vol = (
            (vix_pct_filled >= 50.0) | (rv_series >= rv_med_filled)
        ).to_numpy(dtype=bool, na_value=False)

        regime_arr = np.select(
            [valid & is_bull  & ~is_high_vol,
             valid & is_bull  &  is_high_vol,
             valid & ~is_bull & ~is_high_vol,
             valid & ~is_bull &  is_high_vol],
            ["bull_low_vol", "bull_high_vol", "bear_low_vol", "bear_high_vol"],
            default="unknown",
        )
        _log.debug("  [regime] np.select done")
        regime_series = pd.Series(regime_arr, index=vix_history.index)

        # Join regime to each ticker DataFrame (single reindex per ticker, no Python loop over rows)
        for ticker, df in ticker_dfs.items():
            df["regime"] = regime_series.reindex(df.index).fillna("unknown").values

        _log.debug("  [regime] all tickers labeled")
        return ticker_dfs


def get_regime_stats(df: pd.DataFrame) -> Dict:
    """
    Calculate statistics per regime from a DataFrame with 'regime' column
    
    Returns:
        Dict with regime distribution and forward return stats
    """
    if "regime" not in df.columns:
        return {}
    
    regime_counts = df["regime"].value_counts().to_dict()
    regime_pcts = (df["regime"].value_counts(normalize=True) * 100).to_dict()
    
    stats = {
        "total_rows": len(df),
        "regime_counts": regime_counts,
        "regime_percentages": regime_pcts,
        "regimes": {}
    }
    
    # Per-regime forward return stats (if available)
    if "forward_return" in df.columns:
        for regime in df["regime"].unique():
            regime_df = df[df["regime"] == regime]
            fwd_returns = regime_df["forward_return"].dropna()
            
            if len(fwd_returns) > 0:
                stats["regimes"][regime] = {
                    "count": len(regime_df),
                    "mean_fwd_return": fwd_returns.mean(),
                    "median_fwd_return": fwd_returns.median(),
                    "std_fwd_return": fwd_returns.std(),
                    "win_rate": (fwd_returns > 0).sum() / len(fwd_returns)
                }
    
    return stats


if __name__ == "__main__":
    # Example usage
    detector = RegimeDetector()
    
    print("Fetching current market regime...\n")
    regime_info = detector.get_current_regime()
    
    print("=" * 60)
    print("CURRENT MARKET REGIME")
    print("=" * 60)
    print(f"Regime:              {regime_info['regime']}")
    print(f"QQQ Price:           ${regime_info['qqq_price']:.2f}")
    print(f"QQQ 200MA:           ${regime_info['qqq_ma200']:.2f}")
    print(f"Above 200MA:         {regime_info['qqq_above_200ma']}")
    print(f"VIX Current:         {regime_info['vix_current']:.2f}")
    print(f"VIX Percentile:      {regime_info['vix_percentile']:.1f}%")
    print(f"Realized Vol (20d):  {regime_info['rv_20d']:.2f}%")
    print(f"RV Median:           {regime_info['rv_median']:.2f}%")
    print(f"High Volatility:     {regime_info['is_high_vol']}")
    print(f"Timestamp:           {regime_info['timestamp']}")
    print("=" * 60)
