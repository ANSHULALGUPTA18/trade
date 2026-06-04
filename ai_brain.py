"""
AI Brain Module
RandomForest + XGBoost ensemble that learns from market data daily
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

# Constants
MODELS_DIR = 'models'
DATA_DIR = 'data'
ACCURACY_LOG_FILE = os.path.join(MODELS_DIR, 'accuracy_log.json')


class AIBrain:
    """
    ML-based trading signal generator.
    Uses RandomForest + XGBoost ensemble trained on historical data.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.model_path = os.path.join(MODELS_DIR, f'model_{symbol.replace(".", "_")}.pkl')
        self.rf_model = None
        self.xgb_model = None
        self.is_trained = False
        self.last_trained = None
        self.accuracy = 0.0
        self.training_samples = 0
        self._ensure_dirs()
        self._load_model()

    def _ensure_dirs(self):
        """Create necessary directories"""
        os.makedirs(MODELS_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)

    def _load_model(self):
        """Load saved model if exists"""
        try:
            if os.path.exists(self.model_path):
                data = joblib.load(self.model_path)
                self.rf_model = data.get('rf_model')
                self.xgb_model = data.get('xgb_model')
                self.is_trained = True
                self.last_trained = data.get('last_trained')
                self.accuracy = data.get('accuracy', 0)
                self.training_samples = data.get('training_samples', 0)
                print(f"Loaded model for {self.symbol}, accuracy: {self.accuracy:.2%}")
        except Exception as e:
            print(f"Error loading model for {self.symbol}: {e}")

    def _save_model(self):
        """Save trained model"""
        try:
            data = {
                'rf_model': self.rf_model,
                'xgb_model': self.xgb_model,
                'last_trained': datetime.now().isoformat(),
                'accuracy': self.accuracy,
                'training_samples': self.training_samples
            }
            joblib.dump(data, self.model_path)
            self._log_accuracy()
        except Exception as e:
            print(f"Error saving model: {e}")

    def _log_accuracy(self):
        """Log accuracy history"""
        try:
            log = {}
            if os.path.exists(ACCURACY_LOG_FILE):
                with open(ACCURACY_LOG_FILE, 'r') as f:
                    log = json.load(f)

            if self.symbol not in log:
                log[self.symbol] = []

            log[self.symbol].append({
                'date': datetime.now().isoformat(),
                'accuracy': self.accuracy,
                'samples': self.training_samples
            })

            # Keep last 90 days
            log[self.symbol] = log[self.symbol][-90:]

            with open(ACCURACY_LOG_FILE, 'w') as f:
                json.dump(log, f, indent=2)

        except Exception as e:
            print(f"Error logging accuracy: {e}")

    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, list]:
        """
        Prepare feature vector for ML model.
        Returns features array and feature names.
        """
        feature_cols = []
        features_df = pd.DataFrame(index=df.index)

        try:
            # RSI features
            if 'rsi' in df.columns:
                features_df['rsi'] = df['rsi']
                features_df['rsi_slope'] = df.get('rsi_slope', df['rsi'].diff(3))
                feature_cols.extend(['rsi', 'rsi_slope'])

            # MACD features
            if 'macd_histogram' in df.columns:
                features_df['macd_hist'] = df['macd_histogram']
                features_df['macd_dir'] = df.get('macd_histogram_direction', df['macd_histogram'].diff())
                feature_cols.extend(['macd_hist', 'macd_dir'])

            # EMA distance features
            for ema in ['ema9', 'ema21', 'ema50']:
                if ema in df.columns:
                    col_name = f'dist_{ema}'
                    if col_name in df.columns:
                        features_df[col_name] = df[col_name]
                    else:
                        features_df[col_name] = ((df['Close'] - df[ema]) / df[ema]) * 100
                    feature_cols.append(col_name)

            # Bollinger Band position
            if 'bb_position' in df.columns:
                features_df['bb_position'] = df['bb_position']
                feature_cols.append('bb_position')

            # Volume ratio
            if 'volume_ratio' in df.columns:
                features_df['volume_ratio'] = df['volume_ratio'].clip(0, 5)  # Cap outliers
                feature_cols.append('volume_ratio')

            # ATR percent
            if 'atr_percent' in df.columns:
                features_df['atr_percent'] = df['atr_percent']
                feature_cols.append('atr_percent')

            # Time features (if datetime index)
            if isinstance(df.index, pd.DatetimeIndex):
                # Minutes since 9:15 AM (market open)
                features_df['time_of_day'] = (df.index.hour * 60 + df.index.minute - 555) / 375  # Normalized
                features_df['day_of_week'] = df.index.dayofweek / 4  # Monday=0 to Friday=1
                feature_cols.extend(['time_of_day', 'day_of_week'])

            # Previous candle colors
            for i in range(1, 4):
                col = f'prev_{i}_color'
                if col in df.columns:
                    features_df[col] = df[col].fillna(0)
                    feature_cols.append(col)

            # Previous candle body sizes
            for i in range(1, 4):
                col = f'prev_{i}_body_pct'
                if col in df.columns:
                    features_df[col] = df[col].fillna(0)
                    feature_cols.append(col)

            # Candle pattern indicators
            if 'is_doji' in df.columns:
                features_df['is_doji'] = df['is_doji'].fillna(False).astype(int)
                feature_cols.append('is_doji')

            if 'is_hammer' in df.columns:
                features_df['is_hammer'] = df['is_hammer'].fillna(False).astype(int)
                feature_cols.append('is_hammer')

            if 'is_engulfing' in df.columns:
                features_df['is_engulfing'] = df['is_engulfing'].fillna(False).astype(int)
                feature_cols.append('is_engulfing')

            # Market regime (if available)
            if 'regime_score' in df.columns:
                features_df['regime_score'] = df['regime_score']
                feature_cols.append('regime_score')

            # Consecutive candles
            if 'consecutive_green' in df.columns:
                features_df['consecutive_green'] = df['consecutive_green'].fillna(0).clip(0, 10)
                feature_cols.append('consecutive_green')

            if 'consecutive_red' in df.columns:
                features_df['consecutive_red'] = df['consecutive_red'].fillna(0).clip(0, 10)
                feature_cols.append('consecutive_red')

            # Fill NaN with 0
            features_df = features_df.fillna(0)

            # Replace infinities
            features_df = features_df.replace([np.inf, -np.inf], 0)

            return features_df.values, feature_cols

        except Exception as e:
            print(f"Error preparing features: {e}")
            return np.array([]), []

    def create_labels(self, df: pd.DataFrame, threshold: float = 0.003, lookahead: int = 3) -> pd.Series:
        """
        Create target labels.
        Label = 1 if price goes up by threshold% or more in next lookahead candles.
        """
        try:
            future_max = df['Close'].shift(-lookahead).rolling(window=lookahead).max()
            current_price = df['Close']
            returns = (future_max - current_price) / current_price
            labels = (returns >= threshold).astype(int)
            return labels
        except Exception as e:
            print(f"Error creating labels: {e}")
            return pd.Series(0, index=df.index)

    def train(self, df: pd.DataFrame, force: bool = False) -> Dict[str, Any]:
        """
        Train the ML model on prepared data.
        Returns training metrics.
        """
        try:
            if len(df) < 500:
                return {'success': False, 'error': 'Insufficient data for training (need 500+ candles)'}

            # Prepare features and labels
            X, feature_names = self.prepare_features(df)
            y = self.create_labels(df)

            if len(X) == 0 or len(feature_names) == 0:
                return {'success': False, 'error': 'Failed to prepare features'}

            # Remove last few rows where labels are NaN
            valid_idx = ~y.isna()
            X = X[valid_idx]
            y = y[valid_idx].values

            if len(X) < 100:
                return {'success': False, 'error': 'Insufficient valid samples'}

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, shuffle=False  # Time series - no shuffle
            )

            # Train RandomForest
            self.rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
            self.rf_model.fit(X_train, y_train)

            # Train XGBoost
            self.xgb_model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            self.xgb_model.fit(X_train, y_train)

            # Evaluate ensemble
            rf_pred = self.rf_model.predict_proba(X_test)[:, 1]
            xgb_pred = self.xgb_model.predict_proba(X_test)[:, 1]
            ensemble_pred = (rf_pred + xgb_pred) / 2
            ensemble_labels = (ensemble_pred >= 0.5).astype(int)

            new_accuracy = accuracy_score(y_test, ensemble_labels)
            precision = precision_score(y_test, ensemble_labels, zero_division=0)
            recall = recall_score(y_test, ensemble_labels, zero_division=0)

            # Keep old model if new one is worse (unless forced)
            if not force and self.is_trained and new_accuracy < self.accuracy - 0.02:
                return {
                    'success': False,
                    'error': f'New model ({new_accuracy:.2%}) worse than current ({self.accuracy:.2%}). Keeping old model.',
                    'new_accuracy': new_accuracy,
                    'old_accuracy': self.accuracy
                }

            # Update model info
            self.accuracy = new_accuracy
            self.training_samples = len(X)
            self.is_trained = True
            self.last_trained = datetime.now().isoformat()

            # Save model
            self._save_model()

            return {
                'success': True,
                'accuracy': new_accuracy,
                'precision': precision,
                'recall': recall,
                'training_samples': len(X_train),
                'test_samples': len(X_test),
                'feature_importance': dict(zip(feature_names, self.rf_model.feature_importances_.tolist()))
            }

        except Exception as e:
            print(f"Error training model: {e}")
            return {'success': False, 'error': str(e)}

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Make prediction on latest data.
        Returns prediction probability and confidence.
        """
        try:
            if not self.is_trained:
                return {
                    'signal': 'WAIT',
                    'probability': 0.5,
                    'confidence': 0,
                    'reasoning': ['Model not trained yet']
                }

            # Prepare features
            X, _ = self.prepare_features(df)
            if len(X) == 0:
                return {
                    'signal': 'WAIT',
                    'probability': 0.5,
                    'confidence': 0,
                    'reasoning': ['Failed to prepare features']
                }

            # Get latest row
            X_latest = X[-1:].reshape(1, -1)

            # Ensemble prediction
            rf_prob = self.rf_model.predict_proba(X_latest)[0][1]
            xgb_prob = self.xgb_model.predict_proba(X_latest)[0][1]
            ensemble_prob = (rf_prob + xgb_prob) / 2

            # Calculate confidence
            agreement = 1 - abs(rf_prob - xgb_prob)
            confidence = int(agreement * self.accuracy * 100)

            # Determine signal
            reasoning = []
            if ensemble_prob >= 0.65:
                signal = 'BUY'
                reasoning.append(f"High probability of upward move ({ensemble_prob:.1%})")
            elif ensemble_prob >= 0.55:
                signal = 'WEAK_BUY'
                reasoning.append(f"Moderate bullish signal ({ensemble_prob:.1%})")
            elif ensemble_prob <= 0.35:
                signal = 'SELL'
                reasoning.append(f"High probability of downward move ({1-ensemble_prob:.1%})")
            elif ensemble_prob <= 0.45:
                signal = 'WEAK_SELL'
                reasoning.append(f"Moderate bearish signal ({1-ensemble_prob:.1%})")
            else:
                signal = 'WAIT'
                reasoning.append("No clear directional signal")

            # Add model agreement info
            if agreement > 0.9:
                reasoning.append("Strong model agreement")
            elif agreement < 0.7:
                reasoning.append("Models show disagreement - lower confidence")

            return {
                'signal': signal,
                'probability': round(ensemble_prob, 4),
                'rf_probability': round(rf_prob, 4),
                'xgb_probability': round(xgb_prob, 4),
                'confidence': confidence,
                'model_accuracy': round(self.accuracy, 4),
                'reasoning': reasoning
            }

        except Exception as e:
            print(f"Error making prediction: {e}")
            return {
                'signal': 'WAIT',
                'probability': 0.5,
                'confidence': 0,
                'reasoning': [f'Prediction error: {str(e)}']
            }

    def get_status(self) -> Dict[str, Any]:
        """Get model status information"""
        accuracy_history = []
        try:
            if os.path.exists(ACCURACY_LOG_FILE):
                with open(ACCURACY_LOG_FILE, 'r') as f:
                    log = json.load(f)
                    accuracy_history = log.get(self.symbol, [])[-30:]
        except:
            pass

        return {
            'symbol': self.symbol,
            'is_trained': self.is_trained,
            'last_trained': self.last_trained,
            'accuracy': round(self.accuracy, 4) if self.accuracy else 0,
            'training_samples': self.training_samples,
            'accuracy_history': accuracy_history
        }


class AIBrainManager:
    """Manages multiple AI brains for different symbols"""

    def __init__(self):
        self.brains = {}

    def get_brain(self, symbol: str) -> AIBrain:
        """Get or create AI brain for symbol"""
        if symbol not in self.brains:
            self.brains[symbol] = AIBrain(symbol)
        return self.brains[symbol]

    def train_all(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Train models for all symbols"""
        results = {}
        for symbol, df in data_dict.items():
            brain = self.get_brain(symbol)
            results[symbol] = brain.train(df)
        return results


# Global manager instance
ai_manager = AIBrainManager()
