"""
Risk Manager Module
Position sizing, Kelly Criterion, daily loss limits, and streak detection
"""

import os
import json
from datetime import datetime, date, timedelta
from typing import Dict, Any, List, Optional
import math

DATA_DIR = 'data'
SETTINGS_FILE = os.path.join(DATA_DIR, 'settings.json')


class RiskManager:
    """
    Implements professional risk management rules:
    - Position sizing using Kelly Criterion
    - Daily loss limits
    - Streak detection
    - Time-based risk adjustments
    """

    def __init__(self, capital: float = 100000, risk_per_trade: float = 0.01):
        self.capital = capital
        self.risk_per_trade = risk_per_trade  # 1% default
        self.daily_loss_limit = 0.02  # 2% daily loss limit
        self.trading_halted = False
        self.halt_reason = None

        # Load saved settings
        self._load_settings()

        # Trading session data
        self.today_pnl = 0.0
        self.today_trades = []
        self.loss_streak = 0
        self.win_streak = 0

        os.makedirs(DATA_DIR, exist_ok=True)

    def _load_settings(self):
        """Load saved settings"""
        try:
            if os.path.exists(SETTINGS_FILE):
                with open(SETTINGS_FILE, 'r') as f:
                    settings = json.load(f)
                    self.capital = settings.get('capital', self.capital)
                    self.risk_per_trade = settings.get('risk_per_trade', self.risk_per_trade)
                    self.daily_loss_limit = settings.get('daily_loss_limit', self.daily_loss_limit)
        except Exception as e:
            print(f"Error loading settings: {e}")

    def save_settings(self):
        """Save current settings"""
        try:
            settings = {
                'capital': self.capital,
                'risk_per_trade': self.risk_per_trade,
                'daily_loss_limit': self.daily_loss_limit
            }
            with open(SETTINGS_FILE, 'w') as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            print(f"Error saving settings: {e}")

    def update_settings(self, capital: float = None, risk_per_trade: float = None,
                        daily_loss_limit: float = None):
        """Update risk settings"""
        if capital is not None:
            self.capital = capital
        if risk_per_trade is not None:
            self.risk_per_trade = min(0.05, max(0.001, risk_per_trade))  # Cap at 5%
        if daily_loss_limit is not None:
            self.daily_loss_limit = min(0.10, max(0.01, daily_loss_limit))  # Cap at 10%
        self.save_settings()

    def calculate_kelly_position(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """
        Calculate optimal position size using Kelly Criterion.
        Kelly % = W - [(1-W)/R]
        Where W = win rate, R = win/loss ratio
        """
        try:
            if avg_loss == 0 or win_rate == 0:
                return 0.25  # Default to quarter Kelly

            win_loss_ratio = avg_win / abs(avg_loss)
            kelly = win_rate - ((1 - win_rate) / win_loss_ratio)

            # Use half Kelly for safety
            half_kelly = kelly / 2

            # Cap between 5% and 25% of capital
            return max(0.05, min(0.25, half_kelly))

        except Exception as e:
            print(f"Error calculating Kelly: {e}")
            return 0.1  # Default 10%

    def calculate_position_size(self, entry_price: float, stop_loss: float,
                                 win_rate: float = 0.5, avg_win: float = 1,
                                 avg_loss: float = 1,
                                 regime_modifier: float = 1.0) -> Dict[str, Any]:
        """
        Calculate exact position size (shares/lots) based on risk parameters.
        """
        try:
            # Check if trading is halted
            if self.trading_halted:
                return {
                    'quantity': 0,
                    'risk_amount': 0,
                    'position_value': 0,
                    'warning': self.halt_reason,
                    'can_trade': False
                }

            # Calculate risk per share
            risk_per_share = abs(entry_price - stop_loss)
            if risk_per_share == 0:
                risk_per_share = entry_price * 0.01  # Default 1% if no SL given

            # Calculate base risk amount (1% of capital by default)
            base_risk = self.capital * self.risk_per_trade

            # Apply Kelly sizing if we have history
            if win_rate > 0 and avg_win > 0 and avg_loss > 0:
                kelly_fraction = self.calculate_kelly_position(win_rate, avg_win, avg_loss)
                risk_amount = self.capital * kelly_fraction * self.risk_per_trade
            else:
                risk_amount = base_risk

            # Apply regime modifier
            risk_amount *= regime_modifier

            # Apply streak adjustment
            streak_modifier = self._get_streak_modifier()
            risk_amount *= streak_modifier

            # Calculate quantity
            quantity = int(risk_amount / risk_per_share)

            # Ensure minimum of 1
            quantity = max(1, quantity)

            # Calculate position value
            position_value = quantity * entry_price

            # Check position doesn't exceed capital
            max_position = self.capital * 0.5  # Max 50% in single position
            if position_value > max_position:
                quantity = int(max_position / entry_price)
                position_value = quantity * entry_price

            warnings = []

            # Streak warnings
            if self.loss_streak >= 3:
                warnings.append(f"Warning: {self.loss_streak} consecutive losses. Consider taking a break.")

            if self.win_streak >= 5:
                warnings.append(f"Caution: {self.win_streak} consecutive wins. Don't get overconfident.")

            # Daily limit warning
            daily_loss_pct = abs(self.today_pnl) / self.capital if self.today_pnl < 0 else 0
            if daily_loss_pct > self.daily_loss_limit * 0.75:
                warnings.append(f"Approaching daily loss limit ({daily_loss_pct*100:.1f}% of {self.daily_loss_limit*100}% limit)")

            return {
                'quantity': quantity,
                'risk_per_share': round(risk_per_share, 2),
                'risk_amount': round(risk_amount, 2),
                'position_value': round(position_value, 2),
                'position_pct': round((position_value / self.capital) * 100, 1),
                'kelly_fraction': round(self.calculate_kelly_position(win_rate, avg_win, avg_loss), 4),
                'streak_modifier': round(streak_modifier, 2),
                'regime_modifier': regime_modifier,
                'can_trade': True,
                'warnings': warnings
            }

        except Exception as e:
            print(f"Error calculating position size: {e}")
            return {
                'quantity': 0,
                'risk_amount': 0,
                'position_value': 0,
                'warning': f'Error: {str(e)}',
                'can_trade': False
            }

    def _get_streak_modifier(self) -> float:
        """Adjust position size based on win/loss streaks"""
        if self.loss_streak >= 5:
            return 0.25  # 25% of normal after 5 losses
        elif self.loss_streak >= 3:
            return 0.5  # 50% of normal after 3 losses
        elif self.win_streak >= 7:
            return 0.75  # Reduce after big win streak (overconfidence protection)
        elif self.win_streak >= 5:
            return 0.9
        return 1.0

    def record_trade_result(self, pnl: float, is_win: bool):
        """Record a trade result and update streaks"""
        self.today_pnl += pnl
        self.today_trades.append({
            'pnl': pnl,
            'is_win': is_win,
            'time': datetime.now().isoformat()
        })

        # Update streaks
        if is_win:
            self.win_streak += 1
            self.loss_streak = 0
        else:
            self.loss_streak += 1
            self.win_streak = 0

        # Check daily loss limit
        self._check_daily_limit()

    def _check_daily_limit(self):
        """Check if daily loss limit is reached"""
        daily_loss = abs(self.today_pnl) if self.today_pnl < 0 else 0
        limit_amount = self.capital * self.daily_loss_limit

        if daily_loss >= limit_amount:
            self.trading_halted = True
            self.halt_reason = f"Daily loss limit reached: ₹{daily_loss:,.0f} (limit: ₹{limit_amount:,.0f})"

    def reset_daily(self):
        """Reset daily counters (call at market open)"""
        self.today_pnl = 0.0
        self.today_trades = []
        self.trading_halted = False
        self.halt_reason = None
        # Don't reset streaks - they carry over

    def get_time_risk(self, current_time: datetime = None) -> Dict[str, Any]:
        """
        Assess time-based risk.
        High risk zones: first 15 mins (9:15-9:30) and last 15 mins (3:15-3:30)
        """
        if current_time is None:
            current_time = datetime.now()

        hour = current_time.hour
        minute = current_time.minute
        time_minutes = hour * 60 + minute

        # Market times in minutes (9:15 AM to 3:30 PM IST)
        market_open = 9 * 60 + 15  # 9:15 AM = 555
        market_close = 15 * 60 + 30  # 3:30 PM = 930

        result = {
            'is_market_hours': market_open <= time_minutes <= market_close,
            'risk_level': 'NORMAL',
            'recommendation': 'Normal trading allowed',
            'time_warning': None
        }

        # Pre-market
        if time_minutes < market_open:
            result['is_market_hours'] = False
            result['risk_level'] = 'CLOSED'
            result['recommendation'] = 'Market not open yet'

        # Post-market
        elif time_minutes > market_close:
            result['is_market_hours'] = False
            result['risk_level'] = 'CLOSED'
            result['recommendation'] = 'Market closed'

        # First 15 minutes
        elif time_minutes < market_open + 15:
            result['risk_level'] = 'HIGH'
            result['recommendation'] = 'Opening volatility - wait for stability'
            result['time_warning'] = 'First 15 minutes: Higher risk zone'

        # Last 15 minutes
        elif time_minutes > market_close - 15:
            result['risk_level'] = 'HIGH'
            result['recommendation'] = 'Close positions, avoid new entries'
            result['time_warning'] = 'Last 15 minutes: Closing volatility'

        # First hour generally more volatile
        elif time_minutes < market_open + 60:
            result['risk_level'] = 'ELEVATED'
            result['recommendation'] = 'Trade with caution, smaller size'

        return result

    def get_best_trading_times(self, trade_history: List[Dict]) -> Dict[str, Any]:
        """Analyze trade history to find best trading times"""
        try:
            if not trade_history or len(trade_history) < 10:
                return {
                    'best_time': '10:30-11:30',
                    'worst_time': '9:15-9:30',
                    'message': 'Default recommendation (insufficient history)'
                }

            # Group trades by hour
            hourly_stats = {}

            for trade in trade_history:
                try:
                    time_str = trade.get('entry_time', '')
                    if not time_str:
                        continue

                    hour = datetime.fromisoformat(time_str).hour
                    if hour not in hourly_stats:
                        hourly_stats[hour] = {'wins': 0, 'losses': 0, 'total_pnl': 0}

                    if trade.get('pnl', 0) > 0:
                        hourly_stats[hour]['wins'] += 1
                    else:
                        hourly_stats[hour]['losses'] += 1
                    hourly_stats[hour]['total_pnl'] += trade.get('pnl', 0)

                except:
                    continue

            if not hourly_stats:
                return {
                    'best_time': '10:30-11:30',
                    'worst_time': '9:15-9:30',
                    'message': 'Could not analyze trading times'
                }

            # Find best and worst hours
            best_hour = max(hourly_stats.keys(),
                           key=lambda h: hourly_stats[h]['total_pnl'])
            worst_hour = min(hourly_stats.keys(),
                            key=lambda h: hourly_stats[h]['total_pnl'])

            return {
                'best_time': f'{best_hour}:00-{best_hour+1}:00',
                'best_stats': hourly_stats[best_hour],
                'worst_time': f'{worst_hour}:00-{worst_hour+1}:00',
                'worst_stats': hourly_stats[worst_hour],
                'hourly_breakdown': hourly_stats,
                'message': 'Based on your trading history'
            }

        except Exception as e:
            print(f"Error analyzing trading times: {e}")
            return {
                'best_time': '10:30-11:30',
                'worst_time': '9:15-9:30',
                'message': 'Error in analysis'
            }

    def get_status(self) -> Dict[str, Any]:
        """Get current risk management status"""
        daily_loss_pct = abs(self.today_pnl) / self.capital if self.today_pnl < 0 else 0
        remaining_risk = self.capital * self.daily_loss_limit - abs(min(0, self.today_pnl))

        return {
            'capital': self.capital,
            'risk_per_trade': self.risk_per_trade,
            'risk_per_trade_amount': round(self.capital * self.risk_per_trade, 2),
            'daily_loss_limit': self.daily_loss_limit,
            'daily_loss_limit_amount': round(self.capital * self.daily_loss_limit, 2),
            'today_pnl': round(self.today_pnl, 2),
            'today_pnl_pct': round((self.today_pnl / self.capital) * 100, 2),
            'today_trades': len(self.today_trades),
            'remaining_daily_risk': round(max(0, remaining_risk), 2),
            'trading_halted': self.trading_halted,
            'halt_reason': self.halt_reason,
            'loss_streak': self.loss_streak,
            'win_streak': self.win_streak,
            'streak_modifier': self._get_streak_modifier(),
            'time_risk': self.get_time_risk()
        }

    def get_streak_warning(self) -> Optional[str]:
        """Get warning message based on current streak"""
        if self.loss_streak >= 5:
            return f"CRITICAL: {self.loss_streak} losses in a row. Your next trade has historically 40% lower win rate. Take a break."
        elif self.loss_streak >= 3:
            return f"Warning: {self.loss_streak} consecutive losses. Consider waiting for a clearer setup."
        elif self.win_streak >= 7:
            return f"Caution: {self.win_streak} wins in a row! Don't let overconfidence lead to careless trades."
        elif self.win_streak >= 5:
            return f"Nice streak of {self.win_streak} wins! Stay disciplined and don't increase risk."
        return None


# Global instance
risk_manager = RiskManager()
