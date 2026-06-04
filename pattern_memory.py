"""
Pattern Memory Module
Remembers which candlestick patterns worked in the past
and provides historical win rates for specific conditions
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from collections import defaultdict

DATA_DIR = 'data'
PATTERN_MEMORY_FILE = os.path.join(DATA_DIR, 'pattern_memory.json')


class PatternDetector:
    """Detects candlestick patterns"""

    @staticmethod
    def is_doji(row: pd.Series, threshold: float = 0.1) -> bool:
        """Doji: very small body relative to range"""
        try:
            body = abs(row['Close'] - row['Open'])
            range_ = row['High'] - row['Low']
            if range_ == 0:
                return False
            return body / range_ < threshold
        except:
            return False

    @staticmethod
    def is_hammer(row: pd.Series) -> bool:
        """Hammer: small body at top, long lower shadow"""
        try:
            body = abs(row['Close'] - row['Open'])
            range_ = row['High'] - row['Low']
            if range_ == 0:
                return False

            upper_shadow = row['High'] - max(row['Open'], row['Close'])
            lower_shadow = min(row['Open'], row['Close']) - row['Low']

            return (lower_shadow > 2 * body and
                    upper_shadow < body and
                    body / range_ < 0.3)
        except:
            return False

    @staticmethod
    def is_shooting_star(row: pd.Series) -> bool:
        """Shooting Star: small body at bottom, long upper shadow"""
        try:
            body = abs(row['Close'] - row['Open'])
            range_ = row['High'] - row['Low']
            if range_ == 0:
                return False

            upper_shadow = row['High'] - max(row['Open'], row['Close'])
            lower_shadow = min(row['Open'], row['Close']) - row['Low']

            return (upper_shadow > 2 * body and
                    lower_shadow < body and
                    body / range_ < 0.3)
        except:
            return False

    @staticmethod
    def is_bullish_engulfing(current: pd.Series, prev: pd.Series) -> bool:
        """Bullish Engulfing: green candle completely engulfs previous red"""
        try:
            prev_is_red = prev['Close'] < prev['Open']
            current_is_green = current['Close'] > current['Open']

            return (prev_is_red and current_is_green and
                    current['Open'] < prev['Close'] and
                    current['Close'] > prev['Open'])
        except:
            return False

    @staticmethod
    def is_bearish_engulfing(current: pd.Series, prev: pd.Series) -> bool:
        """Bearish Engulfing: red candle completely engulfs previous green"""
        try:
            prev_is_green = prev['Close'] > prev['Open']
            current_is_red = current['Close'] < current['Open']

            return (prev_is_green and current_is_red and
                    current['Open'] > prev['Close'] and
                    current['Close'] < prev['Open'])
        except:
            return False

    @staticmethod
    def is_morning_star(candles: List[pd.Series]) -> bool:
        """Morning Star: 3-candle bullish reversal"""
        try:
            if len(candles) < 3:
                return False

            first, second, third = candles[-3], candles[-2], candles[-1]

            first_is_red = first['Close'] < first['Open']
            first_is_big = abs(first['Close'] - first['Open']) > (first['High'] - first['Low']) * 0.5

            second_is_small = abs(second['Close'] - second['Open']) < (first['High'] - first['Low']) * 0.3
            second_gaps_down = second['High'] < first['Low']

            third_is_green = third['Close'] > third['Open']
            third_closes_above = third['Close'] > (first['Open'] + first['Close']) / 2

            return first_is_red and first_is_big and second_is_small and third_is_green and third_closes_above
        except:
            return False

    @staticmethod
    def is_evening_star(candles: List[pd.Series]) -> bool:
        """Evening Star: 3-candle bearish reversal"""
        try:
            if len(candles) < 3:
                return False

            first, second, third = candles[-3], candles[-2], candles[-1]

            first_is_green = first['Close'] > first['Open']
            first_is_big = abs(first['Close'] - first['Open']) > (first['High'] - first['Low']) * 0.5

            second_is_small = abs(second['Close'] - second['Open']) < (first['High'] - first['Low']) * 0.3
            second_gaps_up = second['Low'] > first['High']

            third_is_red = third['Close'] < third['Open']
            third_closes_below = third['Close'] < (first['Open'] + first['Close']) / 2

            return first_is_green and first_is_big and second_is_small and third_is_red and third_closes_below
        except:
            return False

    @staticmethod
    def is_three_white_soldiers(candles: List[pd.Series]) -> bool:
        """Three White Soldiers: 3 consecutive strong green candles"""
        try:
            if len(candles) < 3:
                return False

            for i in range(-3, 0):
                if candles[i]['Close'] <= candles[i]['Open']:  # Must be green
                    return False
                body = abs(candles[i]['Close'] - candles[i]['Open'])
                range_ = candles[i]['High'] - candles[i]['Low']
                if range_ > 0 and body / range_ < 0.5:  # Strong body
                    return False
                if i > -3 and candles[i]['Close'] <= candles[i-1]['Close']:  # Higher close
                    return False

            return True
        except:
            return False

    @staticmethod
    def is_three_black_crows(candles: List[pd.Series]) -> bool:
        """Three Black Crows: 3 consecutive strong red candles"""
        try:
            if len(candles) < 3:
                return False

            for i in range(-3, 0):
                if candles[i]['Close'] >= candles[i]['Open']:  # Must be red
                    return False
                body = abs(candles[i]['Close'] - candles[i]['Open'])
                range_ = candles[i]['High'] - candles[i]['Low']
                if range_ > 0 and body / range_ < 0.5:  # Strong body
                    return False
                if i > -3 and candles[i]['Close'] >= candles[i-1]['Close']:  # Lower close
                    return False

            return True
        except:
            return False

    @staticmethod
    def is_pin_bar(row: pd.Series) -> str:
        """Pin Bar: long wick, small body - returns 'bullish', 'bearish', or ''"""
        try:
            body = abs(row['Close'] - row['Open'])
            range_ = row['High'] - row['Low']
            if range_ == 0:
                return ''

            upper_shadow = row['High'] - max(row['Open'], row['Close'])
            lower_shadow = min(row['Open'], row['Close']) - row['Low']

            if lower_shadow > 2.5 * body and lower_shadow > upper_shadow * 2:
                return 'bullish_pin_bar'
            elif upper_shadow > 2.5 * body and upper_shadow > lower_shadow * 2:
                return 'bearish_pin_bar'
            return ''
        except:
            return ''

    @staticmethod
    def is_inside_bar(current: pd.Series, prev: pd.Series) -> bool:
        """Inside Bar: current candle completely inside previous"""
        try:
            return (current['High'] < prev['High'] and
                    current['Low'] > prev['Low'])
        except:
            return False


class PatternMemory:
    """
    Stores and retrieves pattern performance history.
    Learns which patterns work under which conditions.
    """

    def __init__(self):
        self.detector = PatternDetector()
        self.memory = self._load_memory()
        os.makedirs(DATA_DIR, exist_ok=True)

    def _load_memory(self) -> Dict:
        """Load pattern memory from file"""
        try:
            if os.path.exists(PATTERN_MEMORY_FILE):
                with open(PATTERN_MEMORY_FILE, 'r') as f:
                    return json.load(f)
        except Exception as e:
            print(f"Error loading pattern memory: {e}")
        return {}

    def _save_memory(self):
        """Save pattern memory to file"""
        try:
            with open(PATTERN_MEMORY_FILE, 'w') as f:
                json.dump(self.memory, f, indent=2)
        except Exception as e:
            print(f"Error saving pattern memory: {e}")

    def _get_time_bucket(self, timestamp) -> str:
        """Convert timestamp to time bucket (e.g., '09:30', '10:00')"""
        try:
            if isinstance(timestamp, pd.Timestamp):
                hour = timestamp.hour
                minute = (timestamp.minute // 30) * 30  # 30-min buckets
                return f"{hour:02d}:{minute:02d}"
        except:
            pass
        return "unknown"

    def detect_patterns(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect all patterns on the latest candle"""
        try:
            if len(df) < 5:
                return []

            patterns = []
            current = df.iloc[-1]
            prev = df.iloc[-2]
            candles = [df.iloc[i] for i in range(-5, 0)]

            timestamp = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else None
            time_bucket = self._get_time_bucket(timestamp) if timestamp else "unknown"

            # Single candle patterns
            if self.detector.is_doji(current):
                patterns.append({'name': 'doji', 'type': 'neutral'})

            if self.detector.is_hammer(current):
                patterns.append({'name': 'hammer', 'type': 'bullish'})

            if self.detector.is_shooting_star(current):
                patterns.append({'name': 'shooting_star', 'type': 'bearish'})

            pin = self.detector.is_pin_bar(current)
            if pin:
                patterns.append({'name': pin, 'type': 'bullish' if 'bullish' in pin else 'bearish'})

            # Two candle patterns
            if self.detector.is_bullish_engulfing(current, prev):
                patterns.append({'name': 'bullish_engulfing', 'type': 'bullish'})

            if self.detector.is_bearish_engulfing(current, prev):
                patterns.append({'name': 'bearish_engulfing', 'type': 'bearish'})

            if self.detector.is_inside_bar(current, prev):
                patterns.append({'name': 'inside_bar', 'type': 'neutral'})

            # Three candle patterns
            if self.detector.is_morning_star(candles):
                patterns.append({'name': 'morning_star', 'type': 'bullish'})

            if self.detector.is_evening_star(candles):
                patterns.append({'name': 'evening_star', 'type': 'bearish'})

            if self.detector.is_three_white_soldiers(candles):
                patterns.append({'name': 'three_white_soldiers', 'type': 'bullish'})

            if self.detector.is_three_black_crows(candles):
                patterns.append({'name': 'three_black_crows', 'type': 'bearish'})

            # Add metadata
            for p in patterns:
                p['time_bucket'] = time_bucket
                p['timestamp'] = timestamp.isoformat() if timestamp else None

            return patterns

        except Exception as e:
            print(f"Error detecting patterns: {e}")
            return []

    def record_pattern_outcome(self, symbol: str, pattern_name: str, time_bucket: str,
                                regime: str, outcome: str, price_change: float):
        """Record a pattern occurrence and its outcome"""
        try:
            key = f"{symbol}|{pattern_name}|{time_bucket}|{regime}"

            if key not in self.memory:
                self.memory[key] = {
                    'symbol': symbol,
                    'pattern': pattern_name,
                    'time_bucket': time_bucket,
                    'regime': regime,
                    'occurrences': [],
                    'stats': {'total': 0, 'wins': 0, 'losses': 0}
                }

            self.memory[key]['occurrences'].append({
                'date': datetime.now().isoformat(),
                'outcome': outcome,
                'price_change': price_change
            })

            # Keep last 100 occurrences
            self.memory[key]['occurrences'] = self.memory[key]['occurrences'][-100:]

            # Update stats
            self.memory[key]['stats']['total'] += 1
            if outcome == 'win':
                self.memory[key]['stats']['wins'] += 1
            elif outcome == 'loss':
                self.memory[key]['stats']['losses'] += 1

            self._save_memory()

        except Exception as e:
            print(f"Error recording pattern outcome: {e}")

    def get_pattern_reliability(self, pattern_name: str, symbol: str,
                                 time_bucket: str = None, regime: str = None) -> Dict[str, Any]:
        """
        Get historical win rate of a pattern under specific conditions.
        Returns 'insufficient data' if less than 10 occurrences.
        """
        try:
            matching_keys = []

            for key in self.memory:
                parts = key.split('|')
                if len(parts) != 4:
                    continue

                k_symbol, k_pattern, k_time, k_regime = parts

                if k_symbol == symbol and k_pattern == pattern_name:
                    # Match with optional time and regime filters
                    if time_bucket and k_time != time_bucket:
                        continue
                    if regime and k_regime != regime:
                        continue
                    matching_keys.append(key)

            if not matching_keys:
                # Try just pattern and symbol
                matching_keys = [k for k in self.memory
                                 if k.startswith(f"{symbol}|{pattern_name}|")]

            if not matching_keys:
                return {
                    'pattern': pattern_name,
                    'symbol': symbol,
                    'status': 'no_data',
                    'message': 'No historical data for this pattern'
                }

            # Aggregate stats
            total_wins = 0
            total_losses = 0
            total_count = 0
            all_changes = []

            for key in matching_keys:
                data = self.memory[key]
                total_wins += data['stats']['wins']
                total_losses += data['stats']['losses']
                total_count += data['stats']['total']
                all_changes.extend([o['price_change'] for o in data['occurrences']])

            if total_count < 10:
                return {
                    'pattern': pattern_name,
                    'symbol': symbol,
                    'status': 'insufficient_data',
                    'occurrences': total_count,
                    'message': f'Only {total_count} occurrences (need 10+ for reliability)'
                }

            win_rate = total_wins / total_count if total_count > 0 else 0
            avg_change = np.mean(all_changes) if all_changes else 0

            return {
                'pattern': pattern_name,
                'symbol': symbol,
                'time_bucket': time_bucket,
                'regime': regime,
                'status': 'reliable',
                'win_rate': round(win_rate, 4),
                'win_rate_pct': f"{win_rate*100:.1f}%",
                'total_occurrences': total_count,
                'wins': total_wins,
                'losses': total_losses,
                'avg_price_change': round(avg_change, 4),
                'confidence': 'high' if total_count >= 30 else 'medium' if total_count >= 15 else 'low'
            }

        except Exception as e:
            print(f"Error getting pattern reliability: {e}")
            return {
                'pattern': pattern_name,
                'symbol': symbol,
                'status': 'error',
                'message': str(e)
            }

    def get_all_pattern_stats(self, symbol: str) -> Dict[str, Any]:
        """Get reliability stats for all patterns on a symbol"""
        try:
            pattern_names = [
                'doji', 'hammer', 'shooting_star', 'bullish_engulfing',
                'bearish_engulfing', 'morning_star', 'evening_star',
                'three_white_soldiers', 'three_black_crows',
                'bullish_pin_bar', 'bearish_pin_bar', 'inside_bar'
            ]

            stats = {}
            for pattern in pattern_names:
                stats[pattern] = self.get_pattern_reliability(pattern, symbol)

            return stats

        except Exception as e:
            print(f"Error getting all pattern stats: {e}")
            return {}

    def update_from_historical(self, symbol: str, df: pd.DataFrame, regime_func=None):
        """
        Update pattern memory from historical data.
        Processes the dataframe and records outcomes.
        """
        try:
            if len(df) < 10:
                return

            lookahead = 5  # Check outcome over next 5 candles

            for i in range(5, len(df) - lookahead):
                window = df.iloc[i-4:i+1]
                current = df.iloc[i]

                # Detect patterns at this point
                patterns = self.detect_patterns(window)

                if not patterns:
                    continue

                # Calculate outcome
                current_price = current['Close']
                future_prices = df.iloc[i+1:i+lookahead+1]['Close']

                if len(future_prices) == 0:
                    continue

                max_future = future_prices.max()
                min_future = future_prices.min()

                up_change = (max_future - current_price) / current_price
                down_change = (current_price - min_future) / current_price

                # Get time bucket
                timestamp = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else None
                time_bucket = self._get_time_bucket(timestamp) if timestamp else "unknown"

                # Get regime
                regime = "unknown"
                if regime_func:
                    try:
                        regime = regime_func(df.iloc[:i+1])
                    except:
                        pass

                for pattern in patterns:
                    pattern_name = pattern['name']
                    pattern_type = pattern['type']

                    # Determine outcome based on pattern type
                    if pattern_type == 'bullish':
                        outcome = 'win' if up_change > 0.003 else 'loss'
                        price_change = up_change
                    elif pattern_type == 'bearish':
                        outcome = 'win' if down_change > 0.003 else 'loss'
                        price_change = -down_change
                    else:  # neutral
                        outcome = 'win' if max(up_change, down_change) > 0.003 else 'loss'
                        price_change = up_change if up_change > down_change else -down_change

                    self.record_pattern_outcome(
                        symbol, pattern_name, time_bucket, regime, outcome, price_change
                    )

            print(f"Updated pattern memory for {symbol} with {len(df)} candles")

        except Exception as e:
            print(f"Error updating from historical: {e}")

    def get_pattern_signal(self, patterns: List[Dict], symbol: str, regime: str = None) -> Dict[str, Any]:
        """
        Get combined signal from detected patterns with reliability info.
        """
        try:
            if not patterns:
                return {
                    'signal': 'WAIT',
                    'patterns': [],
                    'reasoning': ['No patterns detected']
                }

            bullish_score = 0
            bearish_score = 0
            pattern_details = []

            for pattern in patterns:
                name = pattern['name']
                ptype = pattern['type']
                time_bucket = pattern.get('time_bucket')

                reliability = self.get_pattern_reliability(name, symbol, time_bucket, regime)

                detail = {
                    'name': name,
                    'type': ptype,
                    'reliability': reliability
                }

                if reliability.get('status') == 'reliable':
                    win_rate = reliability['win_rate']
                    weight = win_rate * (1 + reliability['total_occurrences'] / 100)  # More data = more weight

                    if ptype == 'bullish':
                        bullish_score += weight
                    elif ptype == 'bearish':
                        bearish_score += weight

                    detail['win_rate'] = reliability['win_rate_pct']
                    detail['occurrences'] = reliability['total_occurrences']

                pattern_details.append(detail)

            # Determine signal
            reasoning = []
            net_score = bullish_score - bearish_score

            if net_score > 0.5:
                signal = 'BUY'
                reasoning.append(f"Bullish patterns detected (score: {bullish_score:.2f})")
            elif net_score < -0.5:
                signal = 'SELL'
                reasoning.append(f"Bearish patterns detected (score: {bearish_score:.2f})")
            else:
                signal = 'WAIT'
                reasoning.append("Mixed or weak pattern signals")

            for p in pattern_details:
                if p.get('win_rate'):
                    reasoning.append(f"{p['name']}: {p['win_rate']} win rate ({p['occurrences']} occurrences)")

            return {
                'signal': signal,
                'bullish_score': round(bullish_score, 2),
                'bearish_score': round(bearish_score, 2),
                'patterns': pattern_details,
                'reasoning': reasoning
            }

        except Exception as e:
            print(f"Error getting pattern signal: {e}")
            return {
                'signal': 'WAIT',
                'patterns': [],
                'reasoning': [f'Error: {str(e)}']
            }


# Global instance
pattern_memory = PatternMemory()
