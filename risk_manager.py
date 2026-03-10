"""
Advanced Risk Management Module
=================================
Implements sophisticated position sizing and risk controls:

  1. Per-trade risk: Max 2% capital risk per position
  2. ATR-based position sizing: Size inversely to volatility
  3. Aggregate ATR risk: Max 10% portfolio ATR exposure
  4. Sector constraints: Max 3 positions per sector
  5. Drawdown circuit breaker: Stop trading after 8% drawdown
  6. Confidence-based sizing: Larger positions for high-probability setups

Usage:
    from risk_manager import RiskManager
    
    rm = RiskManager(capital=100000, max_risk_per_trade=0.02, max_atr_risk=0.10)
    position = rm.calculate_position_size(
        ticker="AAPL",
        price=175.50,
        atr=4.25,
        confidence=0.85,
        sector="Technology"
    )
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("risk_manager")


class Position:
    """Represents an open trading position"""
    
    def __init__(
        self,
        ticker: str,
        entry_price: float,
        shares: int,
        atr: float,
        sector: str,
        entry_date: datetime,
        confidence: float,
        stop_loss: Optional[float] = None
    ):
        self.ticker = ticker
        self.entry_price = entry_price
        self.shares = shares
        self.atr = atr
        self.sector = sector
        self.entry_date = entry_date
        self.confidence = confidence
        self.stop_loss = stop_loss or (entry_price - 2 * atr)
        self.current_price = entry_price
        self.pnl = 0.0
        
    def update_price(self, price: float):
        """Update current price and P&L"""
        self.current_price = price
        self.pnl = (price - self.entry_price) * self.shares
        
    def get_value(self) -> float:
        """Get current position value"""
        return self.current_price * self.shares
    
    def get_atr_risk(self) -> float:
        """Get position risk in dollars (2 x ATR x shares)"""
        return 2 * self.atr * self.shares
    
    def is_stopped_out(self) -> bool:
        """Check if current price hit stop loss"""
        return self.current_price <= self.stop_loss
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "ticker": self.ticker,
            "entry_price": self.entry_price,
            "current_price": self.current_price,
            "shares": self.shares,
            "atr": self.atr,
            "sector": self.sector,
            "entry_date": self.entry_date.isoformat(),
            "confidence": self.confidence,
            "stop_loss": self.stop_loss,
            "pnl": self.pnl,
            "value": self.get_value(),
            "atr_risk": self.get_atr_risk()
        }


class RiskManager:
    """
    Advanced risk management with multiple constraints
    """
    
    def __init__(
        self,
        capital: float = 100000,
        max_risk_per_trade: float = 0.02,  # 2% per trade
        max_atr_risk: float = 0.10,         # 10% aggregate ATR risk
        max_positions_per_sector: int = 3,
        max_drawdown: float = 0.08,         # 8% circuit breaker
        min_confidence: float = 0.55,       # Minimum confidence to trade
        atr_multiplier: float = 2.0         # Stop loss = entry - (atr_multiplier * ATR)
    ):
        self.initial_capital = capital
        self.capital = capital
        self.max_risk_per_trade = max_risk_per_trade
        self.max_atr_risk = max_atr_risk
        self.max_positions_per_sector = max_positions_per_sector
        self.max_drawdown = max_drawdown
        self.min_confidence = min_confidence
        self.atr_multiplier = atr_multiplier
        
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Position] = []
        self.peak_capital = capital
        self.current_drawdown = 0.0
        self.is_trading_halted = False
        
        self.trade_history: List[Dict] = []
        self.sector_map: Dict[str, str] = {}  # ticker -> sector
        
    def update_sector_map(self, sector_map: Dict[str, str]):
        """Update ticker -> sector mapping"""
        self.sector_map.update(sector_map)
    
    def get_sector(self, ticker: str) -> str:
        """Get sector for ticker, default to 'Unknown'"""
        return self.sector_map.get(ticker, "Unknown")
    
    def update_capital(self, prices: Dict[str, float]):
        """
        Update all positions with current prices and recalculate capital
        
        Args:
            prices: Dict of {ticker: current_price}
        """
        for ticker, position in self.positions.items():
            if ticker in prices:
                position.update_price(prices[ticker])
        
        # Calculate total equity
        positions_value = sum(p.get_value() for p in self.positions.values())
        cash = self.capital - sum(p.entry_price * p.shares for p in self.positions.values())
        total_equity = cash + positions_value
        
        self.capital = total_equity
        
        # Update drawdown
        if total_equity > self.peak_capital:
            self.peak_capital = total_equity
        
        self.current_drawdown = (self.peak_capital - total_equity) / self.peak_capital
        
        # Check circuit breaker
        if self.current_drawdown >= self.max_drawdown and not self.is_trading_halted:
            self.is_trading_halted = True
            log.warning(
                f"TRADING HALTED: Drawdown {self.current_drawdown:.2%} >= "
                f"max {self.max_drawdown:.2%}"
            )
    
    def get_aggregate_atr_risk(self) -> float:
        """Calculate total ATR risk across all positions"""
        return sum(p.get_atr_risk() for p in self.positions.values())
    
    def get_sector_counts(self) -> Dict[str, int]:
        """Get number of positions per sector"""
        sector_counts = defaultdict(int)
        for position in self.positions.values():
            sector_counts[position.sector] += 1
        return dict(sector_counts)
    
    def can_add_position(
        self,
        ticker: str,
        sector: str,
        confidence: float
    ) -> Tuple[bool, str]:
        """
        Check if a new position can be added based on all constraints
        
        Returns:
            (can_add: bool, reason: str)
        """
        # Check if already in position
        if ticker in self.positions:
            return False, f"Already in position: {ticker}"
        
        # Check trading halt
        if self.is_trading_halted:
            return False, f"Trading halted due to {self.current_drawdown:.2%} drawdown"
        
        # Check minimum confidence
        if confidence < self.min_confidence:
            return False, f"Confidence {confidence:.2%} < minimum {self.min_confidence:.2%}"
        
        # Check sector limit
        sector_counts = self.get_sector_counts()
        if sector_counts.get(sector, 0) >= self.max_positions_per_sector:
            return False, f"Sector {sector} at max positions ({self.max_positions_per_sector})"
        
        return True, "OK"
    
    def calculate_position_size(
        self,
        ticker: str,
        price: float,
        atr: float,
        confidence: float,
        sector: Optional[str] = None
    ) -> Dict:
        """
        Calculate optimal position size based on risk constraints
        
        Args:
            ticker: Stock ticker
            price: Current price
            atr: ATR value
            confidence: Model confidence (0-1)
            sector: Sector (if None, uses sector_map)
            
        Returns:
            Dict with shares, dollar_size, risk_dollars, stop_loss, and sizing rationale
        """
        if sector is None:
            sector = self.get_sector(ticker)
        
        # Check if can add position
        can_add, reason = self.can_add_position(ticker, sector, confidence)
        if not can_add:
            return {
                "ticker": ticker,
                "shares": 0,
                "dollar_size": 0,
                "risk_dollars": 0,
                "stop_loss": price - (self.atr_multiplier * atr),
                "reason": reason,
                "can_trade": False
            }
        
        # Calculate stop loss
        stop_loss = price - (self.atr_multiplier * atr)
        risk_per_share = price - stop_loss
        
        if risk_per_share <= 0:
            return {
                "ticker": ticker,
                "shares": 0,
                "dollar_size": 0,
                "risk_dollars": 0,
                "stop_loss": stop_loss,
                "reason": "Invalid stop loss (too tight)",
                "can_trade": False
            }
        
        # Size based on 2% risk per trade
        max_risk_dollars = self.capital * self.max_risk_per_trade
        
        # Adjust for confidence (higher confidence = larger size, up to 1.5x)
        confidence_multiplier = 0.5 + confidence  # Range: 0.5 to 1.5
        adjusted_risk = max_risk_dollars * confidence_multiplier
        
        shares_from_risk = int(adjusted_risk / risk_per_share)
        
        # Check ATR aggregate limit
        current_atr_risk = self.get_aggregate_atr_risk()
        remaining_atr_budget = (self.capital * self.max_atr_risk) - current_atr_risk
        
        if remaining_atr_budget <= 0:
            return {
                "ticker": ticker,
                "shares": 0,
                "dollar_size": 0,
                "risk_dollars": 0,
                "stop_loss": stop_loss,
                "reason": "ATR risk budget exhausted",
                "can_trade": False
            }
        
        # ATR risk per position = 2 * ATR * shares
        max_shares_from_atr = int(remaining_atr_budget / (2 * atr))
        
        # Take the minimum of the two constraints
        shares = min(shares_from_risk, max_shares_from_atr)
        
        # Ensure we don't exceed available capital
        max_shares_from_capital = int(self.capital * 0.95 / price)  # Keep 5% cash
        shares = min(shares, max_shares_from_capital)
        
        if shares <= 0:
            return {
                "ticker": ticker,
                "shares": 0,
                "dollar_size": 0,
                "risk_dollars": 0,
                "stop_loss": stop_loss,
                "reason": "Position size too small after constraints",
                "can_trade": False
            }
        
        dollar_size = shares * price
        actual_risk = shares * risk_per_share
        atr_risk = 2 * atr * shares
        
        return {
            "ticker": ticker,
            "shares": shares,
            "dollar_size": dollar_size,
            "risk_dollars": actual_risk,
            "atr_risk": atr_risk,
            "stop_loss": stop_loss,
            "price": price,
            "atr": atr,
            "confidence": confidence,
            "sector": sector,
            "confidence_multiplier": confidence_multiplier,
            "constraint": "risk" if shares == shares_from_risk else "atr",
            "can_trade": True,
            "reason": "Position sized successfully"
        }
    
    def add_position(
        self,
        ticker: str,
        price: float,
        shares: int,
        atr: float,
        confidence: float,
        sector: Optional[str] = None,
        entry_date: Optional[datetime] = None
    ) -> bool:
        """
        Add a new position to the portfolio
        
        Returns:
            True if position added, False otherwise
        """
        if sector is None:
            sector = self.get_sector(ticker)
        
        if entry_date is None:
            entry_date = datetime.now()
        
        can_add, reason = self.can_add_position(ticker, sector, confidence)
        if not can_add:
            log.warning(f"Cannot add {ticker}: {reason}")
            return False
        
        stop_loss = price - (self.atr_multiplier * atr)
        
        position = Position(
            ticker=ticker,
            entry_price=price,
            shares=shares,
            atr=atr,
            sector=sector,
            entry_date=entry_date,
            confidence=confidence,
            stop_loss=stop_loss
        )
        
        self.positions[ticker] = position
        
        self.trade_history.append({
            "timestamp": entry_date.isoformat(),
            "action": "OPEN",
            "ticker": ticker,
            "price": price,
            "shares": shares,
            "atr": atr,
            "confidence": confidence,
            "sector": sector
        })
        
        log.info(
            f"Position added: {ticker} | {shares} shares @ ${price:.2f} | "
            f"Stop: ${stop_loss:.2f} | Confidence: {confidence:.1%}"
        )
        
        return True
    
    def close_position(
        self,
        ticker: str,
        price: float,
        reason: str = "Normal exit",
        exit_date: Optional[datetime] = None
    ) -> Optional[Position]:
        """
        Close an existing position
        
        Returns:
            The closed Position object, or None if ticker not in positions
        """
        if ticker not in self.positions:
            log.warning(f"Cannot close {ticker}: not in positions")
            return None
        
        if exit_date is None:
            exit_date = datetime.now()
        
        position = self.positions.pop(ticker)
        position.update_price(price)
        
        self.closed_positions.append(position)
        
        self.trade_history.append({
            "timestamp": exit_date.isoformat(),
            "action": "CLOSE",
            "ticker": ticker,
            "price": price,
            "shares": position.shares,
            "pnl": position.pnl,
            "return_pct": (price - position.entry_price) / position.entry_price,
            "reason": reason
        })
        
        log.info(
            f"Position closed: {ticker} | {position.shares} shares @ ${price:.2f} | "
            f"P&L: ${position.pnl:+,.2f} | {reason}"
        )
        
        return position
    
    def check_stops(self, prices: Dict[str, float]) -> List[str]:
        """
        Check all positions for stop loss hits
        
        Args:
            prices: Dict of {ticker: current_price}
            
        Returns:
            List of tickers that were stopped out
        """
        stopped_out = []
        
        for ticker, position in list(self.positions.items()):
            if ticker in prices:
                if prices[ticker] <= position.stop_loss:
                    self.close_position(
                        ticker,
                        prices[ticker],
                        reason=f"Stop loss hit (${position.stop_loss:.2f})"
                    )
                    stopped_out.append(ticker)
        
        return stopped_out
    
    def get_portfolio_status(self) -> Dict:
        """Get current portfolio status and risk metrics"""
        positions_list = [p.to_dict() for p in self.positions.values()]
        
        total_value = sum(p.get_value() for p in self.positions.values())
        total_atr_risk = self.get_aggregate_atr_risk()
        
        return {
            "capital": self.capital,
            "initial_capital": self.initial_capital,
            "total_return": (self.capital - self.initial_capital) / self.initial_capital,
            "peak_capital": self.peak_capital,
            "current_drawdown": self.current_drawdown,
            "is_trading_halted": self.is_trading_halted,
            "num_positions": len(self.positions),
            "positions_value": total_value,
            "total_atr_risk": total_atr_risk,
            "atr_risk_pct": total_atr_risk / self.capital,
            "sector_counts": self.get_sector_counts(),
            "positions": positions_list,
            "max_risk_per_trade": self.max_risk_per_trade,
            "max_atr_risk": self.max_atr_risk,
            "max_drawdown": self.max_drawdown,
            "trades_count": len(self.trade_history)
        }
    
    def reset_halt(self):
        """Manually reset trading halt (use with caution)"""
        self.is_trading_halted = False
        log.info("Trading halt manually reset")


if __name__ == "__main__":
    # Example usage
    rm = RiskManager(capital=100000, max_risk_per_trade=0.02, max_atr_risk=0.10)
    
    # Update sector map
    rm.update_sector_map({
        "AAPL": "Technology",
        "MSFT": "Technology",
        "NVDA": "Technology",
        "JPM": "Financials",
        "BAC": "Financials"
    })
    
    # Calculate position sizes
    print("=" * 70)
    print("POSITION SIZING EXAMPLES")
    print("=" * 70)
    
    candidates = [
        {"ticker": "AAPL", "price": 175.50, "atr": 4.25, "confidence": 0.85},
        {"ticker": "MSFT", "price": 380.20, "atr": 8.50, "confidence": 0.78},
        {"ticker": "NVDA", "price": 880.00, "atr": 28.00, "confidence": 0.92},
        {"ticker": "JPM", "price": 145.00, "atr": 3.80, "confidence": 0.72},
    ]
    
    for c in candidates:
        sizing = rm.calculate_position_size(**c)
        
        print(f"\n{c['ticker']} @ ${c['price']:.2f} | ATR: ${c['atr']:.2f} | "
              f"Confidence: {c['confidence']:.0%}")
        print(f"  Shares: {sizing['shares']:,}")
        print(f"  Dollar Size: ${sizing['dollar_size']:,.2f}")
        print(f"  Risk: ${sizing['risk_dollars']:,.2f}")
        print(f"  Stop Loss: ${sizing['stop_loss']:.2f}")
        print(f"  Can Trade: {sizing['can_trade']}")
        print(f"  Reason: {sizing['reason']}")
    
    print("\n" + "=" * 70)
