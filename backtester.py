"""
Backtester Module
Tests trading strategies on historical data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import yfinance as yf
import time

from engine import TechnicalEngine
from ai_brain import ai_manager
from pattern_memory import pattern_memory
from market_regime import regime_classifier


class Backtester:
    """
    Simple backtester for trading strategies.
    Simulates trades based on signals and calculates performance metrics.
    """

    def __init__(self):
        self.engine = TechnicalEngine()

    def fetch_data(self, symbol: str, days: int, interval: str = '5m') -> pd.DataFrame:
        """Fetch historical data for backtesting"""
        try:
            ticker = yf.Ticker(symbol)

            # yfinance limits for intraday data
            if interval in ['1m', '2m', '5m']:
                days = min(days, 60)

            df = ticker.history(period=f'{days}d', interval=interval)

            if df.empty:
                return pd.DataFrame()

            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            return df

        except Exception as e:
            print(f"Error fetching data: {e}")
            return pd.DataFrame()

    def run_backtest(self, symbol: str, days: int = 30,
                     initial_capital: float = 100000,
                     risk_per_trade: float = 0.01,
                     use_ml: bool = True) -> Dict[str, Any]:
        """
        Run backtest on historical data.

        Args:
            symbol: Stock symbol
            days: Number of days to backtest
            initial_capital: Starting capital
            risk_per_trade: Fraction of capital to risk per trade
            use_ml: Whether to use ML signals (if available)

        Returns:
            Backtest results with metrics
        """
        try:
            # Fetch data
            df = self.fetch_data(symbol, days)

            if df.empty or len(df) < 100:
                return {
                    'success': False,
                    'error': 'Insufficient data for backtesting'
                }

            # Calculate indicators
            df = self.engine.calculate_all_indicators(df)

            # Get AI brain if using ML
            brain = None
            if use_ml:
                brain = ai_manager.get_brain(symbol)
                if not brain.is_trained:
                    use_ml = False

            # Initialize backtest state
            capital = initial_capital
            position = None  # {'type': 'LONG/SHORT', 'entry': price, 'qty': n, 'sl': price, 'target': price}
            trades = []
            equity_curve = [initial_capital]

            # Skip first 50 candles for indicator warmup
            for i in range(50, len(df)):
                current = df.iloc[i]
                window = df.iloc[:i+1]

                # Check if we have an open position
                if position:
                    # Check stop loss
                    if position['type'] == 'LONG':
                        if current['Low'] <= position['sl']:
                            # Stop loss hit
                            exit_price = position['sl']
                            pnl = (exit_price - position['entry']) * position['qty']
                            capital += pnl
                            trades.append({
                                'type': 'LONG',
                                'entry': position['entry'],
                                'exit': exit_price,
                                'qty': position['qty'],
                                'pnl': pnl,
                                'exit_reason': 'SL',
                                'entry_time': position['entry_time'],
                                'exit_time': current.name
                            })
                            position = None

                        elif current['High'] >= position['target']:
                            # Target hit
                            exit_price = position['target']
                            pnl = (exit_price - position['entry']) * position['qty']
                            capital += pnl
                            trades.append({
                                'type': 'LONG',
                                'entry': position['entry'],
                                'exit': exit_price,
                                'qty': position['qty'],
                                'pnl': pnl,
                                'exit_reason': 'TARGET',
                                'entry_time': position['entry_time'],
                                'exit_time': current.name
                            })
                            position = None

                    elif position['type'] == 'SHORT':
                        if current['High'] >= position['sl']:
                            exit_price = position['sl']
                            pnl = (position['entry'] - exit_price) * position['qty']
                            capital += pnl
                            trades.append({
                                'type': 'SHORT',
                                'entry': position['entry'],
                                'exit': exit_price,
                                'qty': position['qty'],
                                'pnl': pnl,
                                'exit_reason': 'SL',
                                'entry_time': position['entry_time'],
                                'exit_time': current.name
                            })
                            position = None

                        elif current['Low'] <= position['target']:
                            exit_price = position['target']
                            pnl = (position['entry'] - exit_price) * position['qty']
                            capital += pnl
                            trades.append({
                                'type': 'SHORT',
                                'entry': position['entry'],
                                'exit': exit_price,
                                'qty': position['qty'],
                                'pnl': pnl,
                                'exit_reason': 'TARGET',
                                'entry_time': position['entry_time'],
                                'exit_time': current.name
                            })
                            position = None

                # Generate signal if no position
                if not position:
                    signal = self._get_combined_signal(window, brain, use_ml)

                    if signal['action'] in ['BUY', 'SELL']:
                        # Calculate position size
                        atr = current.get('atr', current['Close'] * 0.01)
                        entry_price = current['Close']

                        if signal['action'] == 'BUY':
                            sl = entry_price - (1.5 * atr)
                            target = entry_price + (2.5 * atr)
                            risk_per_share = entry_price - sl
                        else:  # SELL
                            sl = entry_price + (1.5 * atr)
                            target = entry_price - (2.5 * atr)
                            risk_per_share = sl - entry_price

                        risk_amount = capital * risk_per_trade
                        qty = max(1, int(risk_amount / risk_per_share))

                        # Check if we can afford it
                        if qty * entry_price <= capital * 0.5:  # Max 50% in one position
                            position = {
                                'type': 'LONG' if signal['action'] == 'BUY' else 'SHORT',
                                'entry': entry_price,
                                'qty': qty,
                                'sl': sl,
                                'target': target,
                                'entry_time': current.name
                            }

                equity_curve.append(capital)

            # Close any open position at end
            if position:
                exit_price = df.iloc[-1]['Close']
                if position['type'] == 'LONG':
                    pnl = (exit_price - position['entry']) * position['qty']
                else:
                    pnl = (position['entry'] - exit_price) * position['qty']
                capital += pnl
                trades.append({
                    'type': position['type'],
                    'entry': position['entry'],
                    'exit': exit_price,
                    'qty': position['qty'],
                    'pnl': pnl,
                    'exit_reason': 'END',
                    'entry_time': position['entry_time'],
                    'exit_time': df.index[-1]
                })

            # Calculate metrics
            return self._calculate_metrics(
                symbol, days, initial_capital, capital,
                trades, equity_curve, use_ml
            )

        except Exception as e:
            print(f"Backtest error: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def _get_combined_signal(self, df: pd.DataFrame, brain, use_ml: bool) -> Dict[str, Any]:
        """Get combined signal from all sources"""
        try:
            # Rule-based signal
            rule_signal = self.engine.get_rule_signal(df)

            # ML signal
            ml_signal = {'signal': 'WAIT', 'probability': 0.5}
            if use_ml and brain and brain.is_trained:
                ml_signal = brain.predict(df)

            # Combine signals
            signals = []
            if rule_signal['signal'] in ['BUY', 'WEAK_BUY']:
                signals.append(1)
            elif rule_signal['signal'] in ['SELL', 'WEAK_SELL']:
                signals.append(-1)
            else:
                signals.append(0)

            if use_ml:
                if ml_signal['signal'] in ['BUY', 'WEAK_BUY']:
                    signals.append(1)
                elif ml_signal['signal'] in ['SELL', 'WEAK_SELL']:
                    signals.append(-1)
                else:
                    signals.append(0)

            avg_signal = sum(signals) / len(signals)

            if avg_signal > 0.3:
                action = 'BUY'
            elif avg_signal < -0.3:
                action = 'SELL'
            else:
                action = 'WAIT'

            return {'action': action}

        except Exception as e:
            return {'action': 'WAIT'}

    def _calculate_metrics(self, symbol: str, days: int, initial_capital: float,
                           final_capital: float, trades: List[Dict],
                           equity_curve: List[float], used_ml: bool) -> Dict[str, Any]:
        """Calculate backtest performance metrics"""
        try:
            if not trades:
                return {
                    'success': True,
                    'symbol': symbol,
                    'days': days,
                    'total_trades': 0,
                    'message': 'No trades executed'
                }

            wins = [t for t in trades if t['pnl'] > 0]
            losses = [t for t in trades if t['pnl'] <= 0]

            total_return = ((final_capital - initial_capital) / initial_capital) * 100
            win_rate = len(wins) / len(trades) if trades else 0

            # Calculate max drawdown
            peak = equity_curve[0]
            max_drawdown = 0
            for value in equity_curve:
                if value > peak:
                    peak = value
                drawdown = (peak - value) / peak
                if drawdown > max_drawdown:
                    max_drawdown = drawdown

            # Calculate Sharpe ratio approximation (simplified)
            returns = []
            for i in range(1, len(equity_curve)):
                daily_return = (equity_curve[i] - equity_curve[i-1]) / equity_curve[i-1]
                returns.append(daily_return)

            if returns:
                avg_return = np.mean(returns)
                std_return = np.std(returns) if len(returns) > 1 else 0.01
                sharpe = (avg_return / std_return) * np.sqrt(252) if std_return > 0 else 0
            else:
                sharpe = 0

            # Format trades for output
            formatted_trades = []
            for t in trades:
                formatted_trades.append({
                    'type': t['type'],
                    'entry': round(t['entry'], 2),
                    'exit': round(t['exit'], 2),
                    'qty': t['qty'],
                    'pnl': round(t['pnl'], 2),
                    'exit_reason': t['exit_reason'],
                    'entry_time': str(t['entry_time']),
                    'exit_time': str(t['exit_time'])
                })

            return {
                'success': True,
                'symbol': symbol,
                'period_days': days,
                'used_ml': used_ml,
                'initial_capital': initial_capital,
                'final_capital': round(final_capital, 2),
                'total_return': round(total_return, 2),
                'total_return_pct': f"{total_return:.2f}%",
                'total_trades': len(trades),
                'wins': len(wins),
                'losses': len(losses),
                'win_rate': round(win_rate, 4),
                'win_rate_pct': f"{win_rate*100:.1f}%",
                'max_drawdown': round(max_drawdown * 100, 2),
                'max_drawdown_pct': f"{max_drawdown*100:.2f}%",
                'sharpe_ratio': round(sharpe, 2),
                'best_trade': round(max(t['pnl'] for t in trades), 2) if trades else 0,
                'worst_trade': round(min(t['pnl'] for t in trades), 2) if trades else 0,
                'avg_win': round(np.mean([t['pnl'] for t in wins]), 2) if wins else 0,
                'avg_loss': round(np.mean([t['pnl'] for t in losses]), 2) if losses else 0,
                'profit_factor': round(abs(sum(t['pnl'] for t in wins) / sum(t['pnl'] for t in losses)), 2) if losses and sum(t['pnl'] for t in losses) != 0 else 0,
                'trades': formatted_trades[-20:],  # Last 20 trades
                'equity_curve': equity_curve[::max(1, len(equity_curve)//100)]  # Downsample to ~100 points
            }

        except Exception as e:
            return {
                'success': False,
                'error': f'Error calculating metrics: {str(e)}'
            }

    def quick_test(self, symbol: str) -> Dict[str, Any]:
        """Quick 7-day backtest for validation"""
        return self.run_backtest(symbol, days=7, use_ml=False)


# Global instance
backtester = Backtester()
