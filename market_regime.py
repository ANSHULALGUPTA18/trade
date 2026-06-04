"""
Market Regime Classifier
Classifies market conditions into regimes and recommends strategies
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from enum import Enum


class MarketRegime(Enum):
    STRONG_TREND_UP = "STRONG_TREND_UP"
    STRONG_TREND_DOWN = "STRONG_TREND_DOWN"
    WEAK_TREND = "WEAK_TREND"
    SIDEWAYS_RANGE = "SIDEWAYS_RANGE"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"


REGIME_STRATEGIES = {
    MarketRegime.STRONG_TREND_UP: {
        'strategy': 'Follow momentum, wider stop loss, ride the trend',
        'action': 'TRADE_LONG',
        'sl_multiplier': 1.5,  # ATR multiplier for stop loss
        'position_modifier': 1.0,  # Full position
        'description': 'Strong bullish momentum - price above all EMAs, aligned upward'
    },
    MarketRegime.STRONG_TREND_DOWN: {
        'strategy': 'Follow momentum, wider stop loss, ride the trend',
        'action': 'TRADE_SHORT',
        'sl_multiplier': 1.5,
        'position_modifier': 1.0,
        'description': 'Strong bearish momentum - price below all EMAs, aligned downward'
    },
    MarketRegime.WEAK_TREND: {
        'strategy': 'WAIT - mixed signals, do not trade',
        'action': 'WAIT',
        'sl_multiplier': 1.0,
        'position_modifier': 0.5,
        'description': 'Unclear direction - mixed EMA signals, low momentum'
    },
    MarketRegime.SIDEWAYS_RANGE: {
        'strategy': 'Only mean reversion trades at extremes, or avoid',
        'action': 'RANGE_TRADE',
        'sl_multiplier': 1.0,
        'position_modifier': 0.75,
        'description': 'Price oscillating in range - trade support/resistance or wait'
    },
    MarketRegime.HIGH_VOLATILITY: {
        'strategy': 'Reduce position size 50%, tighter stops, quick exits',
        'action': 'CAUTIOUS',
        'sl_multiplier': 0.75,
        'position_modifier': 0.5,
        'description': 'High volatility spike - unpredictable moves, reduce risk'
    }
}


class MarketRegimeClassifier:
    """
    Classifies market into regimes and provides trading recommendations.
    """

    def __init__(self):
        self.current_regime = None
        self.regime_history = []

    def classify(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Classify current market regime based on indicators.
        Returns regime info with strategy recommendations.
        """
        try:
            if len(df) < 50:
                return self._create_response(MarketRegime.WEAK_TREND, 0.5)

            latest = df.iloc[-1]
            recent = df.tail(20)

            # Get required values
            close = latest['Close']
            ema9 = latest.get('ema9', close)
            ema21 = latest.get('ema21', close)
            ema50 = latest.get('ema50', close)
            atr = latest.get('atr', 0)
            atr_pct = latest.get('atr_percent', 0)

            # Calculate regime scores
            trend_score = self._calculate_trend_score(df, close, ema9, ema21, ema50)
            volatility_score = self._calculate_volatility_score(df, atr_pct)
            range_score = self._calculate_range_score(recent)

            # Determine regime
            regime, confidence = self._determine_regime(
                trend_score, volatility_score, range_score
            )

            self.current_regime = regime
            self.regime_history.append({
                'regime': regime.value,
                'timestamp': df.index[-1].isoformat() if hasattr(df.index[-1], 'isoformat') else str(df.index[-1])
            })

            return self._create_response(regime, confidence, {
                'trend_score': trend_score,
                'volatility_score': volatility_score,
                'range_score': range_score
            })

        except Exception as e:
            print(f"Error classifying regime: {e}")
            return self._create_response(MarketRegime.WEAK_TREND, 0.5)

    def _calculate_trend_score(self, df: pd.DataFrame, close: float,
                                ema9: float, ema21: float, ema50: float) -> float:
        """
        Calculate trend strength score from -1 (strong down) to +1 (strong up).
        """
        score = 0

        # Price vs EMAs
        if close > ema9:
            score += 0.2
        else:
            score -= 0.2

        if close > ema21:
            score += 0.2
        else:
            score -= 0.2

        if close > ema50:
            score += 0.2
        else:
            score -= 0.2

        # EMA alignment
        if ema9 > ema21 > ema50:
            score += 0.2  # Bullish alignment
        elif ema9 < ema21 < ema50:
            score -= 0.2  # Bearish alignment

        # Price momentum (last 5 candles)
        if len(df) >= 5:
            momentum = (df.iloc[-1]['Close'] - df.iloc[-5]['Close']) / df.iloc[-5]['Close']
            score += max(-0.2, min(0.2, momentum * 10))  # Cap at ±0.2

        return max(-1, min(1, score))

    def _calculate_volatility_score(self, df: pd.DataFrame, current_atr_pct: float) -> float:
        """
        Calculate volatility score from 0 (low) to 1 (high).
        """
        try:
            if 'atr_percent' not in df.columns:
                return 0.5

            atr_history = df['atr_percent'].dropna()
            if len(atr_history) < 20:
                return 0.5

            avg_atr = atr_history.tail(20).mean()
            std_atr = atr_history.tail(20).std()

            if std_atr == 0:
                return 0.5

            # How many standard deviations above average
            z_score = (current_atr_pct - avg_atr) / std_atr

            # Convert to 0-1 score
            score = 0.5 + (z_score * 0.2)
            return max(0, min(1, score))

        except:
            return 0.5

    def _calculate_range_score(self, recent: pd.DataFrame) -> float:
        """
        Calculate range-bound score from 0 (trending) to 1 (tight range).
        """
        try:
            if len(recent) < 10:
                return 0.5

            high = recent['High'].max()
            low = recent['Low'].min()
            mid = (high + low) / 2
            range_pct = (high - low) / mid

            # Count how many closes are within middle 50% of range
            middle_upper = low + (high - low) * 0.75
            middle_lower = low + (high - low) * 0.25
            in_middle = ((recent['Close'] >= middle_lower) &
                        (recent['Close'] <= middle_upper)).sum()

            middle_ratio = in_middle / len(recent)

            # Small range + lots of time in middle = high range score
            if range_pct < 0.02:  # Less than 2% range
                return 0.7 + (middle_ratio * 0.3)
            elif range_pct < 0.04:
                return 0.4 + (middle_ratio * 0.3)
            else:
                return 0.1 + (middle_ratio * 0.2)

        except:
            return 0.5

    def _determine_regime(self, trend_score: float, volatility_score: float,
                          range_score: float) -> Tuple[MarketRegime, float]:
        """
        Determine market regime from scores.
        """
        # High volatility overrides other regimes
        if volatility_score > 0.75:
            return MarketRegime.HIGH_VOLATILITY, volatility_score

        # Strong trends
        if trend_score > 0.6:
            confidence = (trend_score + (1 - range_score)) / 2
            return MarketRegime.STRONG_TREND_UP, confidence

        if trend_score < -0.6:
            confidence = (abs(trend_score) + (1 - range_score)) / 2
            return MarketRegime.STRONG_TREND_DOWN, confidence

        # Sideways range
        if range_score > 0.6 and abs(trend_score) < 0.3:
            return MarketRegime.SIDEWAYS_RANGE, range_score

        # Default to weak trend
        return MarketRegime.WEAK_TREND, 1 - max(abs(trend_score), range_score)

    def _create_response(self, regime: MarketRegime, confidence: float,
                         scores: Dict = None) -> Dict[str, Any]:
        """Create standardized response"""
        strategy = REGIME_STRATEGIES[regime]

        return {
            'regime': regime.value,
            'confidence': round(confidence, 2),
            'strategy': strategy['strategy'],
            'action': strategy['action'],
            'sl_multiplier': strategy['sl_multiplier'],
            'position_modifier': strategy['position_modifier'],
            'description': strategy['description'],
            'scores': scores or {},
            'should_trade': regime not in [MarketRegime.WEAK_TREND],
            'reduce_size': regime in [MarketRegime.HIGH_VOLATILITY, MarketRegime.SIDEWAYS_RANGE]
        }

    def get_support_resistance(self, df: pd.DataFrame, lookback: int = 20) -> Dict[str, Any]:
        """
        Calculate support and resistance levels from pivot points.
        Flag if current price is within 0.2% of a key level.
        """
        try:
            if len(df) < lookback + 4:
                return {'support': [], 'resistance': [], 'near_level': False}

            recent = df.tail(lookback + 4)
            current_price = df.iloc[-1]['Close']

            supports = []
            resistances = []

            # Find pivot highs and lows
            for i in range(2, len(recent) - 2):
                row = recent.iloc[i]
                prev2 = recent.iloc[i-2:i]
                next2 = recent.iloc[i+1:i+3]

                # Pivot high (resistance)
                if (row['High'] >= prev2['High'].max() and
                    row['High'] >= next2['High'].max()):
                    resistances.append({
                        'price': round(row['High'], 2),
                        'strength': 1
                    })

                # Pivot low (support)
                if (row['Low'] <= prev2['Low'].min() and
                    row['Low'] <= next2['Low'].min()):
                    supports.append({
                        'price': round(row['Low'], 2),
                        'strength': 1
                    })

            # Consolidate nearby levels (within 0.3%)
            supports = self._consolidate_levels(supports)
            resistances = self._consolidate_levels(resistances)

            # Filter to levels relevant to current price
            supports = [s for s in supports if s['price'] < current_price]
            resistances = [r for r in resistances if r['price'] > current_price]

            # Sort by proximity to current price
            supports = sorted(supports, key=lambda x: current_price - x['price'])[:3]
            resistances = sorted(resistances, key=lambda x: x['price'] - current_price)[:3]

            # Check if near a level
            near_level = False
            nearest_level = None
            threshold = current_price * 0.002  # 0.2%

            for s in supports:
                if abs(current_price - s['price']) <= threshold:
                    near_level = True
                    nearest_level = {'type': 'support', 'price': s['price']}
                    break

            for r in resistances:
                if abs(current_price - r['price']) <= threshold:
                    near_level = True
                    nearest_level = {'type': 'resistance', 'price': r['price']}
                    break

            return {
                'support': [s['price'] for s in supports],
                'resistance': [r['price'] for r in resistances],
                'near_level': near_level,
                'nearest_level': nearest_level,
                'current_price': round(current_price, 2)
            }

        except Exception as e:
            print(f"Error calculating S/R: {e}")
            return {'support': [], 'resistance': [], 'near_level': False}

    def _consolidate_levels(self, levels: List[Dict]) -> List[Dict]:
        """Consolidate nearby price levels"""
        if not levels:
            return []

        sorted_levels = sorted(levels, key=lambda x: x['price'])
        consolidated = []

        for level in sorted_levels:
            # Check if close to existing level
            merged = False
            for existing in consolidated:
                if abs(existing['price'] - level['price']) / existing['price'] < 0.003:
                    existing['strength'] += 1
                    existing['price'] = (existing['price'] + level['price']) / 2
                    merged = True
                    break

            if not merged:
                consolidated.append(level.copy())

        return sorted(consolidated, key=lambda x: -x['strength'])

    def get_regime_string(self, df: pd.DataFrame) -> str:
        """Get just the regime name as string for pattern memory"""
        result = self.classify(df)
        return result['regime']


# Global instance
regime_classifier = MarketRegimeClassifier()
