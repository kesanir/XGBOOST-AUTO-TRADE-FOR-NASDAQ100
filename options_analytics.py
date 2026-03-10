"""
Advanced Options Analytics Module
===================================
Implements sophisticated options trading logic:

  1. True 1-year IV Rank calculation
  2. Delta targeting (0.35-0.55 range for optimal risk/reward)
  3. Open Interest + Volume filters (liquidity screening)
  4. Expected move vs ATR comparison
  5. Spread selection logic (vertical, calendar, diagonal)
  6. Greeks-based position management

Usage:
    from options_analytics import OptionsAnalyzer
    
    analyzer = OptionsAnalyzer()
    candidates = analyzer.find_trade_candidates(
        options_chain=chain_df,
        stock_price=175.50,
        atr=4.25,
        iv_history=iv_hist_df
    )
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from scipy.stats import norm
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("options_analytics")


class OptionsAnalyzer:
    """Advanced options analytics and trade selection"""
    
    def __init__(
        self,
        target_delta_min: float = 0.35,
        target_delta_max: float = 0.55,
        min_open_interest: int = 100,
        min_volume: int = 10,
        min_days_to_expiry: int = 20,
        max_days_to_expiry: int = 60,
        iv_rank_lookback_days: int = 252
    ):
        """
        Args:
            target_delta_min: Minimum delta for option selection
            target_delta_max: Maximum delta for option selection
            min_open_interest: Minimum open interest filter
            min_volume: Minimum daily volume filter
            min_days_to_expiry: Minimum DTE for trades
            max_days_to_expiry: Maximum DTE for trades
            iv_rank_lookback_days: Lookback for IV rank calculation (default: 1 year)
        """
        self.target_delta_min = target_delta_min
        self.target_delta_max = target_delta_max
        self.min_open_interest = min_open_interest
        self.min_volume = min_volume
        self.min_days_to_expiry = min_days_to_expiry
        self.max_days_to_expiry = max_days_to_expiry
        self.iv_rank_lookback_days = iv_rank_lookback_days
    
    def calculate_iv_rank(
        self,
        current_iv: float,
        iv_history: pd.Series,
        lookback_days: Optional[int] = None
    ) -> float:
        """
        Calculate IV Rank (percentile rank of current IV over historical period)
        
        Args:
            current_iv: Current implied volatility (as decimal, e.g., 0.35 for 35%)
            iv_history: Historical IV series
            lookback_days: Days to look back (if None, uses class default)
            
        Returns:
            IV Rank (0-100)
        """
        if lookback_days is None:
            lookback_days = self.iv_rank_lookback_days
        
        # Get recent history
        if len(iv_history) > lookback_days:
            recent_iv = iv_history.iloc[-lookback_days:]
        else:
            recent_iv = iv_history
        
        if len(recent_iv) < 20:
            return 50.0  # Default if insufficient data
        
        # Calculate percentile
        iv_rank = (recent_iv < current_iv).sum() / len(recent_iv) * 100
        return iv_rank
    
    def calculate_expected_move(
        self,
        price: float,
        iv: float,
        days_to_expiry: int
    ) -> Tuple[float, float]:
        """
        Calculate expected move based on implied volatility
        
        Args:
            price: Current stock price
            iv: Implied volatility (as decimal)
            days_to_expiry: Days until expiration
            
        Returns:
            (lower_bound, upper_bound) for 1 standard deviation move
        """
        years = days_to_expiry / 365.0
        move = price * iv * np.sqrt(years)
        
        return (price - move, price + move)
    
    def compare_expected_move_to_atr(
        self,
        price: float,
        iv: float,
        days_to_expiry: int,
        atr: float
    ) -> Dict:
        """
        Compare options implied move to ATR-based expected move
        
        Returns:
            Dict with comparison metrics and trading signal
        """
        lower, upper = self.calculate_expected_move(price, iv, days_to_expiry)
        em_range = upper - lower
        em_pct = em_range / price
        
        # ATR-based expected move over the period
        # Approximate: ATR * sqrt(days) for random walk
        atr_move = atr * np.sqrt(days_to_expiry)
        atr_pct = atr_move / price
        
        # Ratio > 1 means options are pricing in MORE movement than ATR suggests
        ratio = em_pct / atr_pct if atr_pct > 0 else 1.0
        
        # Trading signal
        if ratio > 1.2:
            signal = "sell_premium"  # IV is rich, sell options
        elif ratio < 0.8:
            signal = "buy_options"   # IV is cheap, buy options
        else:
            signal = "neutral"
        
        return {
            "expected_move_lower": lower,
            "expected_move_upper": upper,
            "expected_move_pct": em_pct,
            "atr_expected_move": atr_move,
            "atr_expected_pct": atr_pct,
            "em_to_atr_ratio": ratio,
            "signal": signal
        }
    
    def filter_options_chain(
        self,
        chain: pd.DataFrame,
        option_type: str = "call",
        min_delta: Optional[float] = None,
        max_delta: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Filter options chain based on liquidity and delta criteria
        
        Args:
            chain: Options chain DataFrame with columns:
                   expiration, strike, option_type, delta, volume, open_interest, etc.
            option_type: "call" or "put"
            min_delta: Minimum delta (if None, uses class default)
            max_delta: Maximum delta (if None, uses class default)
            
        Returns:
            Filtered DataFrame
        """
        if min_delta is None:
            min_delta = self.target_delta_min
        if max_delta is None:
            max_delta = self.target_delta_max
        
        # Start with option type filter
        filtered = chain[chain["option_type"] == option_type].copy()
        
        # Liquidity filters
        filtered = filtered[
            (filtered["open_interest"] >= self.min_open_interest) &
            (filtered["volume"] >= self.min_volume)
        ]
        
        # Calculate days to expiry
        filtered["expiration_date"] = pd.to_datetime(filtered["expiration"])
        filtered["days_to_expiry"] = (
            filtered["expiration_date"] - datetime.now()
        ).dt.days
        
        # DTE filter
        filtered = filtered[
            (filtered["days_to_expiry"] >= self.min_days_to_expiry) &
            (filtered["days_to_expiry"] <= self.max_days_to_expiry)
        ]
        
        # Delta filter (absolute value for puts)
        filtered["abs_delta"] = filtered["delta"].abs()
        filtered = filtered[
            (filtered["abs_delta"] >= min_delta) &
            (filtered["abs_delta"] <= max_delta)
        ]
        
        return filtered.sort_values("days_to_expiry")
    
    def find_vertical_spread(
        self,
        chain: pd.DataFrame,
        stock_price: float,
        option_type: str = "call",
        direction: str = "debit",  # "debit" for long, "credit" for short
        width: float = 5.0
    ) -> Optional[Dict]:
        """
        Find optimal vertical spread
        
        Args:
            chain: Filtered options chain
            stock_price: Current stock price
            option_type: "call" or "put"
            direction: "debit" (long spread) or "credit" (short spread)
            width: Strike width for spread
            
        Returns:
            Dict with spread details or None if no suitable spread found
        """
        filtered = self.filter_options_chain(chain, option_type)
        
        if len(filtered) < 2:
            return None
        
        # Group by expiration
        best_spread = None
        best_score = -np.inf
        
        for exp_date in filtered["expiration"].unique():
            exp_chain = filtered[filtered["expiration"] == exp_date].copy()
            exp_chain = exp_chain.sort_values("strike")
            
            for i in range(len(exp_chain) - 1):
                long_leg = exp_chain.iloc[i]
                
                # Find short leg at approximately width away
                target_strike = long_leg["strike"] + width
                short_candidates = exp_chain[
                    abs(exp_chain["strike"] - target_strike) < width * 0.2
                ]
                
                if len(short_candidates) == 0:
                    continue
                
                short_leg = short_candidates.iloc[0]
                
                # Calculate spread metrics
                if direction == "debit":
                    # Long spread: buy lower strike, sell higher strike (calls)
                    # Or buy higher strike, sell lower strike (puts)
                    if option_type == "call":
                        net_debit = long_leg["ask"] - short_leg["bid"]
                        max_profit = (short_leg["strike"] - long_leg["strike"]) - net_debit
                    else:  # put
                        net_debit = long_leg["ask"] - short_leg["bid"]
                        max_profit = (long_leg["strike"] - short_leg["strike"]) - net_debit
                    
                    max_loss = net_debit
                    
                    if max_profit <= 0 or max_loss <= 0:
                        continue
                    
                    reward_risk = max_profit / max_loss
                    pop = long_leg.get("probability_otm", 0.5)  # Probability of profit
                    
                    # Score: reward/risk * probability
                    score = reward_risk * pop
                    
                else:  # credit spread
                    if option_type == "call":
                        net_credit = short_leg["bid"] - long_leg["ask"]
                        max_profit = net_credit
                        max_loss = (long_leg["strike"] - short_leg["strike"]) - net_credit
                    else:
                        net_credit = short_leg["bid"] - long_leg["ask"]
                        max_profit = net_credit
                        max_loss = (short_leg["strike"] - long_leg["strike"]) - net_credit
                    
                    if max_profit <= 0 or max_loss <= 0:
                        continue
                    
                    reward_risk = max_profit / max_loss
                    pop = short_leg.get("probability_itm", 0.5)
                    
                    score = reward_risk * (1 - pop)
                
                if score > best_score:
                    best_score = score
                    best_spread = {
                        "type": f"{direction}_{option_type}_spread",
                        "expiration": exp_date,
                        "days_to_expiry": long_leg["days_to_expiry"],
                        "long_strike": long_leg["strike"],
                        "short_strike": short_leg["strike"],
                        "long_delta": long_leg["delta"],
                        "short_delta": short_leg["delta"],
                        "net_delta": long_leg["delta"] - short_leg["delta"],
                        "net_cost": net_debit if direction == "debit" else -net_credit,
                        "max_profit": max_profit,
                        "max_loss": max_loss,
                        "reward_risk": reward_risk,
                        "score": score,
                        "long_iv": long_leg["implied_volatility"],
                        "short_iv": short_leg["implied_volatility"]
                    }
        
        return best_spread
    
    def find_calendar_spread(
        self,
        chain: pd.DataFrame,
        stock_price: float,
        option_type: str = "call",
        strike: Optional[float] = None
    ) -> Optional[Dict]:
        """
        Find optimal calendar spread (sell near-term, buy far-term)
        
        Args:
            chain: Options chain
            stock_price: Current stock price
            option_type: "call" or "put"
            strike: Target strike (if None, uses ATM)
            
        Returns:
            Calendar spread details or None
        """
        if strike is None:
            strike = stock_price
        
        # Find options near the target strike
        near_strike = chain[
            (abs(chain["strike"] - strike) < strike * 0.03) &
            (chain["option_type"] == option_type)
        ]
        
        if len(near_strike) < 2:
            return None
        
        # Group by expiration
        expirations = near_strike.groupby("expiration")["days_to_expiry"].first().sort_values()
        
        if len(expirations) < 2:
            return None
        
        # Get near-term (sell) and far-term (buy) expirations
        near_term_exp = expirations.index[0]
        far_term_exp = expirations.index[1]
        
        near_term = near_strike[near_strike["expiration"] == near_term_exp].iloc[0]
        far_term = near_strike[near_strike["expiration"] == far_term_exp].iloc[0]
        
        # Calendar spread: sell near-term, buy far-term
        net_debit = far_term["ask"] - near_term["bid"]
        
        if net_debit <= 0:
            return None
        
        # Theta decay advantage
        theta_advantage = abs(near_term.get("theta", 0)) - abs(far_term.get("theta", 0))
        
        return {
            "type": f"calendar_{option_type}",
            "strike": strike,
            "near_expiration": near_term_exp,
            "far_expiration": far_term_exp,
            "near_dte": near_term["days_to_expiry"],
            "far_dte": far_term["days_to_expiry"],
            "net_debit": net_debit,
            "near_iv": near_term["implied_volatility"],
            "far_iv": far_term["implied_volatility"],
            "iv_skew": far_term["implied_volatility"] - near_term["implied_volatility"],
            "theta_advantage": theta_advantage,
            "vega_exposure": far_term.get("vega", 0) - near_term.get("vega", 0)
        }
    
    def rank_trade_candidates(
        self,
        stock_price: float,
        atr: float,
        iv_current: float,
        iv_rank: float,
        chain: pd.DataFrame
    ) -> List[Dict]:
        """
        Rank all possible trade candidates based on regime and metrics
        
        Returns:
            List of trade candidates sorted by score
        """
        candidates = []
        
        # Expected move analysis
        em_analysis = self.compare_expected_move_to_atr(
            stock_price,
            iv_current,
            30,  # Use 30-day expectation as baseline
            atr
        )
        
        # Strategy selection based on IV rank and expected move
        if iv_rank > 70 or em_analysis["signal"] == "sell_premium":
            # High IV: sell premium strategies
            
            # Credit spreads
            call_credit = self.find_vertical_spread(
                chain, stock_price, "call", "credit", width=stock_price * 0.05
            )
            if call_credit:
                call_credit["strategy_type"] = "credit_spread"
                call_credit["iv_rank"] = iv_rank
                candidates.append(call_credit)
            
            put_credit = self.find_vertical_spread(
                chain, stock_price, "put", "credit", width=stock_price * 0.05
            )
            if put_credit:
                put_credit["strategy_type"] = "credit_spread"
                put_credit["iv_rank"] = iv_rank
                candidates.append(put_credit)
        
        elif iv_rank < 30 or em_analysis["signal"] == "buy_options":
            # Low IV: buy options or debit spreads
            
            call_debit = self.find_vertical_spread(
                chain, stock_price, "call", "debit", width=stock_price * 0.05
            )
            if call_debit:
                call_debit["strategy_type"] = "debit_spread"
                call_debit["iv_rank"] = iv_rank
                candidates.append(call_debit)
            
            put_debit = self.find_vertical_spread(
                chain, stock_price, "put", "debit", width=stock_price * 0.05
            )
            if put_debit:
                put_debit["strategy_type"] = "debit_spread"
                put_debit["iv_rank"] = iv_rank
                candidates.append(put_debit)
        
        else:
            # Neutral IV: calendar spreads (benefit from theta decay)
            
            call_calendar = self.find_calendar_spread(chain, stock_price, "call")
            if call_calendar:
                call_calendar["strategy_type"] = "calendar"
                call_calendar["iv_rank"] = iv_rank
                candidates.append(call_calendar)
        
        # Sort by score (if available) or reward/risk
        candidates.sort(
            key=lambda x: x.get("score", x.get("reward_risk", 0)),
            reverse=True
        )
        
        return candidates
    
    def calculate_position_greeks(
        self,
        positions: List[Dict]
    ) -> Dict:
        """
        Calculate aggregate greeks for a portfolio of options positions
        
        Args:
            positions: List of position dicts with delta, gamma, theta, vega
            
        Returns:
            Dict with net greeks
        """
        net_delta = sum(p.get("delta", 0) * p.get("quantity", 1) for p in positions)
        net_gamma = sum(p.get("gamma", 0) * p.get("quantity", 1) for p in positions)
        net_theta = sum(p.get("theta", 0) * p.get("quantity", 1) for p in positions)
        net_vega = sum(p.get("vega", 0) * p.get("quantity", 1) for p in positions)
        
        return {
            "net_delta": net_delta,
            "net_gamma": net_gamma,
            "net_theta": net_theta,
            "net_vega": net_vega,
            "delta_dollars": net_delta * positions[0].get("underlying_price", 100) if positions else 0
        }


def create_sample_chain() -> pd.DataFrame:
    """Create sample options chain for testing"""
    np.random.seed(42)
    
    stock_price = 175.0
    expirations = [
        (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d"),
        (datetime.now() + timedelta(days=60)).strftime("%Y-%m-%d")
    ]
    
    chain_data = []
    for exp in expirations:
        dte = (pd.to_datetime(exp) - datetime.now()).days
        
        for strike in np.arange(160, 190, 2.5):
            for opt_type in ["call", "put"]:
                # Simple Black-Scholes approximations
                moneyness = strike / stock_price
                
                if opt_type == "call":
                    delta = norm.cdf((np.log(stock_price/strike) + 0.5*0.3**2*dte/365) / (0.3*np.sqrt(dte/365)))
                    itm = stock_price > strike
                else:
                    delta = -norm.cdf(-(np.log(stock_price/strike) + 0.5*0.3**2*dte/365) / (0.3*np.sqrt(dte/365)))
                    itm = stock_price < strike
                
                iv = 0.30 + (abs(moneyness - 1) * 0.1) + np.random.normal(0, 0.02)
                
                chain_data.append({
                    "expiration": exp,
                    "strike": strike,
                    "option_type": opt_type,
                    "bid": max(0.1, abs(delta) * stock_price * 0.1),
                    "ask": max(0.15, abs(delta) * stock_price * 0.12),
                    "last_price": max(0.12, abs(delta) * stock_price * 0.11),
                    "volume": int(np.random.uniform(50, 500)),
                    "open_interest": int(np.random.uniform(200, 2000)),
                    "implied_volatility": iv,
                    "delta": delta,
                    "gamma": 0.01,
                    "theta": -0.05 * (60 - dte) / 60,
                    "vega": 0.10
                })
    
    return pd.DataFrame(chain_data)


if __name__ == "__main__":
    # Example usage
    analyzer = OptionsAnalyzer()
    
    print("=" * 70)
    print("OPTIONS ANALYTICS EXAMPLE")
    print("=" * 70)
    
    # Create sample chain
    chain = create_sample_chain()
    stock_price = 175.0
    atr = 4.25
    iv_current = 0.32
    
    # Calculate IV rank (using sample history)
    iv_history = pd.Series(np.random.uniform(0.15, 0.45, 252))
    iv_rank = analyzer.calculate_iv_rank(iv_current, iv_history)
    
    print(f"\nStock Price: ${stock_price:.2f}")
    print(f"ATR: ${atr:.2f}")
    print(f"Current IV: {iv_current:.1%}")
    print(f"IV Rank: {iv_rank:.1f}")
    
    # Expected move analysis
    em = analyzer.compare_expected_move_to_atr(stock_price, iv_current, 30, atr)
    print(f"\nExpected Move (30d): ${em['expected_move_lower']:.2f} - ${em['expected_move_upper']:.2f}")
    print(f"EM vs ATR Ratio: {em['em_to_atr_ratio']:.2f}")
    print(f"Signal: {em['signal']}")
    
    # Find trade candidates
    candidates = analyzer.rank_trade_candidates(
        stock_price, atr, iv_current, iv_rank, chain
    )
    
    print(f"\n{'='*70}")
    print("TOP TRADE CANDIDATES")
    print(f"{'='*70}")
    
    for i, trade in enumerate(candidates[:3], 1):
        print(f"\n{i}. {trade['strategy_type'].upper()}")
        print(f"   Type: {trade.get('type', 'N/A')}")
        if 'long_strike' in trade:
            print(f"   Strikes: {trade['long_strike']} / {trade['short_strike']}")
        elif 'strike' in trade:
            print(f"   Strike: {trade['strike']}")
        print(f"   Expiration: {trade.get('expiration', trade.get('near_expiration', 'N/A'))}")
        print(f"   Net Cost: ${trade.get('net_cost', trade.get('net_debit', 0)):.2f}")
        if 'reward_risk' in trade:
            print(f"   Reward/Risk: {trade['reward_risk']:.2f}")
        if 'score' in trade:
            print(f"   Score: {trade['score']:.3f}")
    
    print("\n" + "=" * 70)
