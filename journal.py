"""
Trade Journal Module
Tracks trades, psychology patterns, and generates performance analytics
"""

import os
import json
from datetime import datetime, date, timedelta
from typing import Dict, Any, List, Optional
from collections import defaultdict
import statistics

TRADES_FILE = 'trades.json'
DATA_DIR = 'data'


class TradeJournal:
    """
    Professional trade journal with psychology tracking.
    Detects emotional trading patterns and calculates discipline scores.
    """

    def __init__(self):
        self.trades = self._load_trades()
        os.makedirs(DATA_DIR, exist_ok=True)

    def _load_trades(self) -> List[Dict]:
        """Load trades from file"""
        try:
            if os.path.exists(TRADES_FILE):
                with open(TRADES_FILE, 'r') as f:
                    return json.load(f)
        except Exception as e:
            print(f"Error loading trades: {e}")
        return []

    def _save_trades(self):
        """Save trades to file"""
        try:
            with open(TRADES_FILE, 'w') as f:
                json.dump(self.trades, f, indent=2)
        except Exception as e:
            print(f"Error saving trades: {e}")

    def add_trade(self, trade_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add a new trade to the journal.
        Required fields: symbol, direction, entry_price, quantity
        Optional: exit_price, stop_loss, target, signal_type, followed_signal
        """
        try:
            trade = {
                'id': len(self.trades) + 1,
                'timestamp': datetime.now().isoformat(),
                'date': date.today().isoformat(),
                'symbol': trade_data.get('symbol', ''),
                'direction': trade_data.get('direction', 'LONG'),  # LONG or SHORT
                'entry_price': trade_data.get('entry_price', 0),
                'exit_price': trade_data.get('exit_price'),
                'quantity': trade_data.get('quantity', 0),
                'stop_loss': trade_data.get('stop_loss'),
                'target': trade_data.get('target'),
                'signal_price': trade_data.get('signal_price'),  # For slippage calculation
                'signal_type': trade_data.get('signal_type', 'manual'),  # ai, rule, pattern, manual
                'followed_signal': trade_data.get('followed_signal', True),
                'notes': trade_data.get('notes', ''),
                'entry_time': trade_data.get('entry_time', datetime.now().isoformat()),
                'exit_time': trade_data.get('exit_time'),
                'status': 'OPEN',
                'pnl': None,
                'pnl_percent': None,
                'psychology_flags': []
            }

            # Calculate slippage if signal price provided
            if trade['signal_price'] and trade['entry_price']:
                slippage = abs(trade['entry_price'] - trade['signal_price'])
                slippage_pct = (slippage / trade['signal_price']) * 100
                trade['slippage'] = round(slippage, 2)
                trade['slippage_pct'] = round(slippage_pct, 4)

                # Flag FOMO if slippage > 0.5%
                if slippage_pct > 0.5:
                    trade['psychology_flags'].append('FOMO_ENTRY')

            self.trades.append(trade)
            self._save_trades()

            return {'success': True, 'trade_id': trade['id'], 'trade': trade}

        except Exception as e:
            print(f"Error adding trade: {e}")
            return {'success': False, 'error': str(e)}

    def close_trade(self, trade_id: int, exit_price: float, exit_time: str = None,
                    notes: str = '') -> Dict[str, Any]:
        """Close an open trade and calculate P&L"""
        try:
            trade = self._find_trade(trade_id)
            if not trade:
                return {'success': False, 'error': 'Trade not found'}

            if trade['status'] != 'OPEN':
                return {'success': False, 'error': 'Trade already closed'}

            trade['exit_price'] = exit_price
            trade['exit_time'] = exit_time or datetime.now().isoformat()
            trade['status'] = 'CLOSED'

            # Calculate P&L
            if trade['direction'] == 'LONG':
                pnl = (exit_price - trade['entry_price']) * trade['quantity']
            else:  # SHORT
                pnl = (trade['entry_price'] - exit_price) * trade['quantity']

            trade['pnl'] = round(pnl, 2)
            trade['pnl_percent'] = round((pnl / (trade['entry_price'] * trade['quantity'])) * 100, 2)

            # Add notes
            if notes:
                trade['notes'] = (trade.get('notes', '') + ' ' + notes).strip()

            # Detect psychology issues
            self._detect_psychology_patterns(trade)

            self._save_trades()

            return {'success': True, 'trade': trade}

        except Exception as e:
            print(f"Error closing trade: {e}")
            return {'success': False, 'error': str(e)}

    def _find_trade(self, trade_id: int) -> Optional[Dict]:
        """Find a trade by ID"""
        for trade in self.trades:
            if trade['id'] == trade_id:
                return trade
        return None

    def _detect_psychology_patterns(self, trade: Dict):
        """Detect psychological trading patterns"""
        flags = trade.get('psychology_flags', [])

        # Check for EARLY_EXIT
        if trade['target'] and trade['exit_price']:
            if trade['direction'] == 'LONG':
                target_reached = trade['exit_price'] >= trade['target']
                exited_early = trade['exit_price'] < trade['target'] and trade['pnl'] > 0
            else:
                target_reached = trade['exit_price'] <= trade['target']
                exited_early = trade['exit_price'] > trade['target'] and trade['pnl'] > 0

            if exited_early:
                flags.append('EARLY_EXIT')

        # Check for LATE_EXIT (held past stop loss)
        if trade['stop_loss'] and trade['exit_price']:
            if trade['direction'] == 'LONG':
                held_past_sl = trade['exit_price'] < trade['stop_loss']
            else:
                held_past_sl = trade['exit_price'] > trade['stop_loss']

            if held_past_sl and trade['pnl'] < 0:
                flags.append('LATE_EXIT')

        # Check for REVENGE_TRADING (loss followed by quick re-entry)
        recent_trades = self._get_recent_trades(5)
        if len(recent_trades) >= 2:
            prev_trade = recent_trades[-2]
            if (prev_trade.get('pnl', 0) < 0 and
                prev_trade.get('symbol') == trade['symbol']):
                try:
                    prev_time = datetime.fromisoformat(prev_trade.get('exit_time', ''))
                    curr_time = datetime.fromisoformat(trade.get('entry_time', ''))
                    if (curr_time - prev_time).total_seconds() < 300:  # 5 minutes
                        flags.append('REVENGE_TRADING')
                except:
                    pass

        # Check for OVERTRADING (more than 5 trades today)
        today_trades = self.get_trades_by_date(date.today().isoformat())
        if len(today_trades) > 5:
            flags.append('OVERTRADING')

        # Check for OVERCONFIDENCE (increased position after 3 wins)
        if len(recent_trades) >= 4:
            last_3_wins = all(t.get('pnl', 0) > 0 for t in recent_trades[-4:-1])
            if last_3_wins:
                avg_prev_qty = statistics.mean([t.get('quantity', 0) for t in recent_trades[-4:-1]])
                if trade['quantity'] > avg_prev_qty * 1.3:
                    flags.append('OVERCONFIDENCE')

        trade['psychology_flags'] = list(set(flags))

    def _get_recent_trades(self, n: int) -> List[Dict]:
        """Get n most recent trades"""
        closed_trades = [t for t in self.trades if t['status'] == 'CLOSED']
        return closed_trades[-n:] if len(closed_trades) >= n else closed_trades

    def get_trades_by_date(self, date_str: str) -> List[Dict]:
        """Get all trades for a specific date"""
        return [t for t in self.trades if t.get('date') == date_str]

    def get_open_trades(self) -> List[Dict]:
        """Get all open trades"""
        return [t for t in self.trades if t['status'] == 'OPEN']

    def get_trade_stats(self, days: int = 30) -> Dict[str, Any]:
        """Calculate trading statistics for the last n days"""
        try:
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            recent_trades = [t for t in self.trades
                           if t.get('status') == 'CLOSED' and
                           t.get('timestamp', '') >= cutoff]

            if not recent_trades:
                return {
                    'total_trades': 0,
                    'message': 'No closed trades in this period'
                }

            wins = [t for t in recent_trades if t.get('pnl', 0) > 0]
            losses = [t for t in recent_trades if t.get('pnl', 0) < 0]

            total_pnl = sum(t.get('pnl', 0) for t in recent_trades)
            win_pnls = [t['pnl'] for t in wins]
            loss_pnls = [t['pnl'] for t in losses]

            avg_win = statistics.mean(win_pnls) if win_pnls else 0
            avg_loss = statistics.mean(loss_pnls) if loss_pnls else 0

            return {
                'period_days': days,
                'total_trades': len(recent_trades),
                'wins': len(wins),
                'losses': len(losses),
                'win_rate': round(len(wins) / len(recent_trades), 4) if recent_trades else 0,
                'win_rate_pct': f"{(len(wins) / len(recent_trades) * 100):.1f}%" if recent_trades else "0%",
                'total_pnl': round(total_pnl, 2),
                'avg_win': round(avg_win, 2),
                'avg_loss': round(avg_loss, 2),
                'profit_factor': round(abs(sum(win_pnls) / sum(loss_pnls)), 2) if loss_pnls and sum(loss_pnls) != 0 else 0,
                'best_trade': round(max(win_pnls), 2) if win_pnls else 0,
                'worst_trade': round(min(loss_pnls), 2) if loss_pnls else 0,
                'avg_trade': round(total_pnl / len(recent_trades), 2),
                'expectancy': round((len(wins)/len(recent_trades) * avg_win +
                                    len(losses)/len(recent_trades) * avg_loss), 2) if recent_trades else 0
            }

        except Exception as e:
            print(f"Error calculating stats: {e}")
            return {'error': str(e)}

    def get_psychology_analysis(self, days: int = 30) -> Dict[str, Any]:
        """Analyze psychological patterns in trading"""
        try:
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            recent_trades = [t for t in self.trades
                           if t.get('timestamp', '') >= cutoff]

            if not recent_trades:
                return {'message': 'No trades to analyze'}

            # Count psychology flags
            flag_counts = defaultdict(int)
            for trade in recent_trades:
                for flag in trade.get('psychology_flags', []):
                    flag_counts[flag] += 1

            # Analyze signal following
            followed = [t for t in recent_trades if t.get('followed_signal', True)]
            overridden = [t for t in recent_trades if not t.get('followed_signal', True)]

            followed_pnl = sum(t.get('pnl', 0) for t in followed if t.get('pnl'))
            overridden_pnl = sum(t.get('pnl', 0) for t in overridden if t.get('pnl'))

            # Calculate discipline scores by date
            daily_scores = self._calculate_daily_discipline_scores(recent_trades)

            return {
                'period_days': days,
                'total_analyzed': len(recent_trades),
                'psychology_issues': dict(flag_counts),
                'most_common_issue': max(flag_counts.keys(), key=lambda k: flag_counts[k]) if flag_counts else None,
                'signal_analysis': {
                    'followed_count': len(followed),
                    'followed_pnl': round(followed_pnl, 2),
                    'overridden_count': len(overridden),
                    'overridden_pnl': round(overridden_pnl, 2),
                    'should_follow_more': overridden_pnl < followed_pnl
                },
                'daily_discipline_scores': daily_scores,
                'avg_discipline_score': round(statistics.mean(daily_scores.values()), 1) if daily_scores else 0,
                'insights': self._generate_psychology_insights(flag_counts, followed_pnl, overridden_pnl)
            }

        except Exception as e:
            print(f"Error in psychology analysis: {e}")
            return {'error': str(e)}

    def _calculate_daily_discipline_scores(self, trades: List[Dict]) -> Dict[str, float]:
        """Calculate discipline score (0-100) for each trading day"""
        daily_scores = {}

        # Group by date
        by_date = defaultdict(list)
        for trade in trades:
            trade_date = trade.get('date', '')
            if trade_date:
                by_date[trade_date].append(trade)

        for trade_date, day_trades in by_date.items():
            score = 100

            # Deductions
            for trade in day_trades:
                flags = trade.get('psychology_flags', [])
                if 'REVENGE_TRADING' in flags:
                    score -= 20
                if 'FOMO_ENTRY' in flags:
                    score -= 15
                if 'EARLY_EXIT' in flags:
                    score -= 10
                if 'LATE_EXIT' in flags:
                    score -= 15
                if 'OVERTRADING' in flags:
                    score -= 10
                if 'OVERCONFIDENCE' in flags:
                    score -= 10

                # Bonus for following signals
                if trade.get('followed_signal', True) and trade.get('pnl', 0) > 0:
                    score += 2

            daily_scores[trade_date] = max(0, min(100, score))

        return daily_scores

    def _generate_psychology_insights(self, flags: Dict, followed_pnl: float,
                                       overridden_pnl: float) -> List[str]:
        """Generate personalized psychology insights"""
        insights = []

        if flags.get('REVENGE_TRADING', 0) >= 2:
            insights.append("You tend to revenge trade after losses. Take a 15-minute break after any loss.")

        if flags.get('FOMO_ENTRY', 0) >= 2:
            insights.append("You're entering trades too late. Wait for price to come to you, not chase it.")

        if flags.get('EARLY_EXIT', 0) >= 3:
            insights.append("You're cutting winners too early. Consider using trailing stops instead.")

        if flags.get('LATE_EXIT', 0) >= 2:
            insights.append("You're holding losers past your stop loss. Honor your stops - they protect capital.")

        if flags.get('OVERTRADING', 0) >= 1:
            insights.append("You're overtrading. Quality over quantity - fewer, better setups.")

        if overridden_pnl < followed_pnl and abs(followed_pnl) > 0:
            insights.append("When you override the AI signal, you perform worse. Trust the system more.")

        if not insights:
            insights.append("Good discipline! Keep following your rules.")

        return insights

    def get_weekly_report(self) -> Dict[str, Any]:
        """Generate weekly performance report"""
        return self.get_trade_stats(days=7)

    def get_monthly_report(self) -> Dict[str, Any]:
        """Generate monthly performance report"""
        stats = self.get_trade_stats(days=30)
        psychology = self.get_psychology_analysis(days=30)

        return {
            'performance': stats,
            'psychology': psychology,
            'generated_at': datetime.now().isoformat()
        }

    def get_pnl_by_regime(self, days: int = 30) -> Dict[str, Any]:
        """Analyze P&L by market regime"""
        try:
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            recent_trades = [t for t in self.trades
                           if t.get('status') == 'CLOSED' and
                           t.get('timestamp', '') >= cutoff]

            regime_stats = defaultdict(lambda: {'trades': 0, 'pnl': 0, 'wins': 0})

            for trade in recent_trades:
                regime = trade.get('regime', 'UNKNOWN')
                regime_stats[regime]['trades'] += 1
                regime_stats[regime]['pnl'] += trade.get('pnl', 0)
                if trade.get('pnl', 0) > 0:
                    regime_stats[regime]['wins'] += 1

            return dict(regime_stats)

        except Exception as e:
            return {'error': str(e)}

    def get_all_trades(self, limit: int = 100) -> List[Dict]:
        """Get all trades, most recent first"""
        return sorted(self.trades, key=lambda x: x.get('timestamp', ''), reverse=True)[:limit]


# Global instance
trade_journal = TradeJournal()
