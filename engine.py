"""
Technical Indicator Engine
Calculates all technical indicators for trading signals
"""

import pandas as pd
import numpy as np
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice
from typing import Dict, Any, Optional
import warnings

warnings.filterwarnings('ignore')


class TechnicalEngine:
    """
    Rule-based technical indicator engine.
    Always runs, never wrong in calculation.
    """

    def __init__(self):
        self.indicators_cache = {}

    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators on OHLCV dataframe"""
        try:
            if len(df) < 50:
                return df

            df = df.copy()

            # EMAs
            df['ema9'] = EMAIndicator(close=df['Close'], window=9).ema_indicator()
            df['ema21'] = EMAIndicator(close=df['Close'], window=21).ema_indicator()
            df['ema50'] = EMAIndicator(close=df['Close'], window=50).ema_indicator()

            # RSI
            rsi_indicator = RSIIndicator(close=df['Close'], window=14)
            df['rsi'] = rsi_indicator.rsi()
            df['rsi_slope'] = df['rsi'].diff(3)  # RSI direction over 3 periods

            # MACD
            macd = MACD(close=df['Close'], window_slow=26, window_fast=12, window_sign=9)
            df['macd'] = macd.macd()
            df['macd_signal'] = macd.macd_signal()
            df['macd_histogram'] = macd.macd_diff()
            df['macd_histogram_direction'] = df['macd_histogram'].diff()

            # Bollinger Bands
            bb = BollingerBands(close=df['Close'], window=20, window_dev=2)
            df['bb_upper'] = bb.bollinger_hband()
            df['bb_middle'] = bb.bollinger_mavg()
            df['bb_lower'] = bb.bollinger_lband()
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']

            # Bollinger Band position (0 to 1, where price is within bands)
            df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            df['bb_position'] = df['bb_position'].clip(0, 1)

            # ATR
            atr = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14)
            df['atr'] = atr.average_true_range()
            df['atr_percent'] = (df['atr'] / df['Close']) * 100

            # Volume analysis
            df['volume_sma20'] = df['Volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['Volume'] / df['volume_sma20']

            # Distance from EMAs (as percentage)
            df['dist_ema9'] = ((df['Close'] - df['ema9']) / df['ema9']) * 100
            df['dist_ema21'] = ((df['Close'] - df['ema21']) / df['ema21']) * 100
            df['dist_ema50'] = ((df['Close'] - df['ema50']) / df['ema50']) * 100

            # Candle analysis
            df['candle_body'] = df['Close'] - df['Open']
            df['candle_range'] = df['High'] - df['Low']
            df['candle_color'] = (df['Close'] > df['Open']).astype(int)
            df['body_percent'] = np.abs(df['candle_body']) / df['candle_range'].replace(0, np.nan)
            df['body_percent'] = df['body_percent'].fillna(0)

            # Previous candle info
            for i in range(1, 4):
                df[f'prev_{i}_color'] = df['candle_color'].shift(i)
                df[f'prev_{i}_body_pct'] = df['body_percent'].shift(i)

            # Consecutive candle count
            df['consecutive_green'] = self._count_consecutive(df['candle_color'], 1)
            df['consecutive_red'] = self._count_consecutive(df['candle_color'], 0)

            # Support and Resistance from pivot points
            df['pivot_high'] = df['High'].rolling(window=10, center=True).max() == df['High']
            df['pivot_low'] = df['Low'].rolling(window=10, center=True).min() == df['Low']

            return df

        except Exception as e:
            print(f"Error calculating indicators: {e}")
            return df

    def _count_consecutive(self, series: pd.Series, value: int) -> pd.Series:
        """Count consecutive occurrences of a value"""
        result = []
        count = 0
        for v in series:
            if v == value:
                count += 1
            else:
                count = 0
            result.append(count)
        return pd.Series(result, index=series.index)

    def get_rule_signal(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate trading signal based on classic technical rules.
        Returns signal with reasoning.
        """
        try:
            if len(df) < 50:
                return {
                    'signal': 'WAIT',
                    'strength': 0,
                    'reasoning': ['Insufficient data for analysis']
                }

            # Get latest values
            latest = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else latest

            buy_score = 0
            sell_score = 0
            reasoning = []

            # RSI Analysis
            rsi = latest.get('rsi', 50)
            if pd.notna(rsi):
                if rsi < 30:
                    buy_score += 2
                    reasoning.append(f"RSI oversold at {rsi:.1f}")
                elif rsi < 40:
                    buy_score += 1
                    reasoning.append(f"RSI approaching oversold at {rsi:.1f}")
                elif rsi > 70:
                    sell_score += 2
                    reasoning.append(f"RSI overbought at {rsi:.1f}")
                elif rsi > 60:
                    sell_score += 1
                    reasoning.append(f"RSI approaching overbought at {rsi:.1f}")

            # RSI Slope
            rsi_slope = latest.get('rsi_slope', 0)
            if pd.notna(rsi_slope):
                if rsi_slope > 5:
                    buy_score += 1
                    reasoning.append("RSI momentum rising")
                elif rsi_slope < -5:
                    sell_score += 1
                    reasoning.append("RSI momentum falling")

            # MACD Analysis
            macd_hist = latest.get('macd_histogram', 0)
            macd_dir = latest.get('macd_histogram_direction', 0)
            if pd.notna(macd_hist) and pd.notna(macd_dir):
                if macd_hist > 0 and macd_dir > 0:
                    buy_score += 2
                    reasoning.append("MACD positive and rising")
                elif macd_hist > 0:
                    buy_score += 1
                    reasoning.append("MACD positive")
                elif macd_hist < 0 and macd_dir < 0:
                    sell_score += 2
                    reasoning.append("MACD negative and falling")
                elif macd_hist < 0:
                    sell_score += 1
                    reasoning.append("MACD negative")

            # EMA Analysis
            close = latest['Close']
            ema9 = latest.get('ema9', close)
            ema21 = latest.get('ema21', close)
            ema50 = latest.get('ema50', close)

            if pd.notna(ema9) and pd.notna(ema21) and pd.notna(ema50):
                # Price above all EMAs
                if close > ema9 > ema21 > ema50:
                    buy_score += 3
                    reasoning.append("Price above all EMAs, bullish alignment")
                elif close < ema9 < ema21 < ema50:
                    sell_score += 3
                    reasoning.append("Price below all EMAs, bearish alignment")
                elif close > ema21:
                    buy_score += 1
                    reasoning.append("Price above EMA21")
                elif close < ema21:
                    sell_score += 1
                    reasoning.append("Price below EMA21")

            # Bollinger Band Analysis
            bb_pos = latest.get('bb_position', 0.5)
            if pd.notna(bb_pos):
                if bb_pos < 0.1:
                    buy_score += 2
                    reasoning.append("Price at lower Bollinger Band")
                elif bb_pos < 0.3:
                    buy_score += 1
                    reasoning.append("Price near lower Bollinger Band")
                elif bb_pos > 0.9:
                    sell_score += 2
                    reasoning.append("Price at upper Bollinger Band")
                elif bb_pos > 0.7:
                    sell_score += 1
                    reasoning.append("Price near upper Bollinger Band")

            # Volume confirmation
            vol_ratio = latest.get('volume_ratio', 1)
            if pd.notna(vol_ratio) and vol_ratio > 1.5:
                reasoning.append(f"Volume {vol_ratio:.1f}x average (confirmation)")

            # Determine final signal
            net_score = buy_score - sell_score

            if net_score >= 4:
                signal = 'BUY'
                strength = min(100, 50 + net_score * 10)
            elif net_score <= -4:
                signal = 'SELL'
                strength = min(100, 50 + abs(net_score) * 10)
            elif net_score >= 2:
                signal = 'WEAK_BUY'
                strength = 30 + net_score * 10
            elif net_score <= -2:
                signal = 'WEAK_SELL'
                strength = 30 + abs(net_score) * 10
            else:
                signal = 'WAIT'
                strength = 50
                reasoning.append("Mixed signals, no clear direction")

            return {
                'signal': signal,
                'strength': strength,
                'buy_score': buy_score,
                'sell_score': sell_score,
                'net_score': net_score,
                'reasoning': reasoning
            }

        except Exception as e:
            print(f"Error generating rule signal: {e}")
            return {
                'signal': 'WAIT',
                'strength': 0,
                'reasoning': [f'Error in analysis: {str(e)}']
            }

    def calculate_support_resistance(self, df: pd.DataFrame, lookback: int = 20) -> Dict[str, list]:
        """Calculate support and resistance levels from recent pivot points"""
        try:
            if len(df) < lookback:
                return {'support': [], 'resistance': []}

            recent = df.tail(lookback)
            current_price = df.iloc[-1]['Close']

            # Find pivot highs (resistance) and lows (support)
            supports = []
            resistances = []

            for i in range(2, len(recent) - 2):
                # Pivot high
                if (recent.iloc[i]['High'] > recent.iloc[i-1]['High'] and
                    recent.iloc[i]['High'] > recent.iloc[i-2]['High'] and
                    recent.iloc[i]['High'] > recent.iloc[i+1]['High'] and
                    recent.iloc[i]['High'] > recent.iloc[i+2]['High']):
                    resistances.append(recent.iloc[i]['High'])

                # Pivot low
                if (recent.iloc[i]['Low'] < recent.iloc[i-1]['Low'] and
                    recent.iloc[i]['Low'] < recent.iloc[i-2]['Low'] and
                    recent.iloc[i]['Low'] < recent.iloc[i+1]['Low'] and
                    recent.iloc[i]['Low'] < recent.iloc[i+2]['Low']):
                    supports.append(recent.iloc[i]['Low'])

            # Filter and sort
            supports = sorted([s for s in supports if s < current_price], reverse=True)[:3]
            resistances = sorted([r for r in resistances if r > current_price])[:3]

            return {
                'support': supports,
                'resistance': resistances,
                'current_price': current_price
            }

        except Exception as e:
            print(f"Error calculating support/resistance: {e}")
            return {'support': [], 'resistance': []}

    def calculate_entry_exit(self, df: pd.DataFrame, signal: str) -> Dict[str, float]:
        """Calculate entry, stop loss, and target prices"""
        try:
            latest = df.iloc[-1]
            atr = latest.get('atr', latest['Close'] * 0.01)
            if pd.isna(atr) or atr == 0:
                atr = latest['Close'] * 0.01  # Default 1% ATR
            current_price = latest['Close']

            if signal in ['BUY', 'WEAK_BUY']:
                entry = current_price
                stop_loss = current_price - (1.5 * atr)
                target1 = current_price + (2 * atr)  # 1:1.33 risk:reward
                target2 = current_price + (3 * atr)  # 1:2 risk:reward
                direction = 'LONG'
            elif signal in ['SELL', 'WEAK_SELL']:
                entry = current_price
                stop_loss = current_price + (1.5 * atr)
                target1 = current_price - (2 * atr)
                target2 = current_price - (3 * atr)
                direction = 'SHORT'
            else:
                # For WAIT, show potential LONG levels (most common for intraday)
                entry = current_price
                stop_loss = current_price - (1.5 * atr)
                target1 = current_price + (2 * atr)
                target2 = current_price + (3 * atr)
                direction = 'NEUTRAL'

            risk = abs(entry - stop_loss)
            reward = abs(target1 - entry)
            risk_reward = reward / risk if risk > 0 else 0

            return {
                'entry': round(entry, 2),
                'stop_loss': round(stop_loss, 2),
                'target1': round(target1, 2),
                'target2': round(target2, 2),
                'risk': round(risk, 2),
                'reward': round(reward, 2),
                'risk_reward_ratio': round(risk_reward, 2),
                'direction': direction,
                'atr': round(atr, 2)
            }

        except Exception as e:
            print(f"Error calculating entry/exit: {e}")
            return {
                'entry': 0, 'stop_loss': 0, 'target1': 0,
                'target2': 0, 'risk': 0, 'reward': 0, 'risk_reward_ratio': 0
            }

    def get_indicator_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get summary of all indicators for display"""
        try:
            if len(df) < 2:
                return {}

            latest = df.iloc[-1]
            prev = df.iloc[-2]

            return {
                'rsi': {
                    'value': round(latest.get('rsi', 50), 2),
                    'slope': 'rising' if latest.get('rsi_slope', 0) > 0 else 'falling',
                    'condition': 'oversold' if latest.get('rsi', 50) < 30 else
                                'overbought' if latest.get('rsi', 50) > 70 else 'neutral'
                },
                'macd': {
                    'value': round(latest.get('macd', 0), 4),
                    'signal': round(latest.get('macd_signal', 0), 4),
                    'histogram': round(latest.get('macd_histogram', 0), 4),
                    'direction': 'rising' if latest.get('macd_histogram_direction', 0) > 0 else 'falling'
                },
                'ema': {
                    'ema9': round(latest.get('ema9', 0), 2),
                    'ema21': round(latest.get('ema21', 0), 2),
                    'ema50': round(latest.get('ema50', 0), 2),
                    'alignment': self._get_ema_alignment(latest)
                },
                'bollinger': {
                    'upper': round(latest.get('bb_upper', 0), 2),
                    'middle': round(latest.get('bb_middle', 0), 2),
                    'lower': round(latest.get('bb_lower', 0), 2),
                    'position': round(latest.get('bb_position', 0.5), 2),
                    'width': round(latest.get('bb_width', 0), 4)
                },
                'atr': {
                    'value': round(latest.get('atr', 0), 2),
                    'percent': round(latest.get('atr_percent', 0), 2)
                },
                'volume': {
                    'current': int(latest.get('Volume', 0)),
                    'average': int(latest.get('volume_sma20', 0)),
                    'ratio': round(latest.get('volume_ratio', 1), 2)
                },
                'price': {
                    'open': round(latest['Open'], 2),
                    'high': round(latest['High'], 2),
                    'low': round(latest['Low'], 2),
                    'close': round(latest['Close'], 2),
                    'change': round(((latest['Close'] - prev['Close']) / prev['Close']) * 100, 2)
                }
            }

        except Exception as e:
            print(f"Error getting indicator summary: {e}")
            return {}

    def _get_ema_alignment(self, row: pd.Series) -> str:
        """Determine EMA alignment"""
        try:
            close = row['Close']
            ema9 = row.get('ema9', close)
            ema21 = row.get('ema21', close)
            ema50 = row.get('ema50', close)

            if close > ema9 > ema21 > ema50:
                return 'bullish'
            elif close < ema9 < ema21 < ema50:
                return 'bearish'
            else:
                return 'mixed'
        except:
            return 'unknown'
