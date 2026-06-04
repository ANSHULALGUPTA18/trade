"""
Daily Training Module
Handles scheduled model retraining and end-of-day routines
"""

import os
import json
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, Any, List
import schedule
import yfinance as yf
import pandas as pd

from engine import TechnicalEngine
from ai_brain import ai_manager
from pattern_memory import pattern_memory
from market_regime import regime_classifier
from journal import trade_journal

DATA_DIR = 'data'
DAILY_LOG_FILE = os.path.join(DATA_DIR, 'daily_log.json')
WATCHLIST_FILE = os.path.join(DATA_DIR, 'watchlist.json')

# Default symbols to watch
DEFAULT_WATCHLIST = [
    'RELIANCE.NS',
    'TCS.NS',
    'HDFCBANK.NS',
    'INFY.NS',
    'ICICIBANK.NS',
    '^NSEI',  # Nifty 50
    '^NSEBANK'  # Bank Nifty
]


class DailyTrainer:
    """
    Handles daily model training and data updates.
    Runs automatically at market close (3:45 PM IST).
    """

    def __init__(self):
        self.engine = TechnicalEngine()
        self.watchlist = self._load_watchlist()
        self.is_training = False
        self.last_training = None
        self.training_results = {}
        self.scheduler_running = False
        os.makedirs(DATA_DIR, exist_ok=True)

    def _load_watchlist(self) -> List[str]:
        """Load watchlist from file or use defaults"""
        try:
            if os.path.exists(WATCHLIST_FILE):
                with open(WATCHLIST_FILE, 'r') as f:
                    return json.load(f)
        except:
            pass
        return DEFAULT_WATCHLIST

    def save_watchlist(self, symbols: List[str]):
        """Save watchlist to file"""
        try:
            self.watchlist = symbols
            with open(WATCHLIST_FILE, 'w') as f:
                json.dump(symbols, f, indent=2)
        except Exception as e:
            print(f"Error saving watchlist: {e}")

    def fetch_historical_data(self, symbol: str, days: int = 60,
                               interval: str = '5m') -> pd.DataFrame:
        """
        Fetch historical data from yfinance.
        For 5m interval, max is 60 days.
        """
        try:
            ticker = yf.Ticker(symbol)

            # yfinance limits: 5m data only available for last 60 days
            if interval in ['1m', '2m', '5m']:
                period = f'{min(days, 60)}d'
            else:
                period = f'{days}d'

            df = ticker.history(period=period, interval=interval)

            if df.empty:
                print(f"No data returned for {symbol}")
                return pd.DataFrame()

            # Ensure proper columns
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

            # Add a small delay to avoid rate limiting
            time.sleep(1)

            return df

        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()

    def fetch_and_prepare_data(self, symbol: str, days: int = 60) -> pd.DataFrame:
        """Fetch data and calculate all indicators"""
        try:
            df = self.fetch_historical_data(symbol, days, '5m')

            if df.empty or len(df) < 50:
                print(f"Insufficient data for {symbol}")
                return pd.DataFrame()

            # Calculate indicators
            df = self.engine.calculate_all_indicators(df)

            # Add pattern detection
            for i in range(5, len(df)):
                window = df.iloc[i-4:i+1].copy()
                patterns = pattern_memory.detect_patterns(window)
                df.loc[df.index[i], 'has_pattern'] = len(patterns) > 0
                df.loc[df.index[i], 'is_doji'] = any(p['name'] == 'doji' for p in patterns)
                df.loc[df.index[i], 'is_hammer'] = any(p['name'] == 'hammer' for p in patterns)
                df.loc[df.index[i], 'is_engulfing'] = any('engulfing' in p['name'] for p in patterns)

            # Add regime score
            for i in range(50, len(df)):
                window = df.iloc[:i+1]
                try:
                    regime_result = regime_classifier.classify(window)
                    df.loc[df.index[i], 'regime_score'] = regime_result.get('confidence', 0.5)
                except:
                    df.loc[df.index[i], 'regime_score'] = 0.5

            return df

        except Exception as e:
            print(f"Error preparing data for {symbol}: {e}")
            return pd.DataFrame()

    def train_model(self, symbol: str, force: bool = False) -> Dict[str, Any]:
        """Train AI model for a symbol"""
        try:
            print(f"Training model for {symbol}...")

            # Fetch and prepare data
            df = self.fetch_and_prepare_data(symbol, days=60)

            if df.empty or len(df) < 500:
                return {
                    'success': False,
                    'symbol': symbol,
                    'error': f'Insufficient data ({len(df)} candles, need 500+)'
                }

            # Get AI brain and train
            brain = ai_manager.get_brain(symbol)
            result = brain.train(df, force=force)

            result['symbol'] = symbol
            result['data_points'] = len(df)

            return result

        except Exception as e:
            print(f"Error training {symbol}: {e}")
            return {
                'success': False,
                'symbol': symbol,
                'error': str(e)
            }

    def train_all_models(self, force: bool = False) -> Dict[str, Any]:
        """Train models for all symbols in watchlist"""
        if self.is_training:
            return {'success': False, 'error': 'Training already in progress'}

        self.is_training = True
        results = {}

        try:
            for symbol in self.watchlist:
                print(f"\n--- Training {symbol} ---")
                result = self.train_model(symbol, force)
                results[symbol] = result
                time.sleep(2)  # Rate limiting

            self.training_results = results
            self.last_training = datetime.now().isoformat()

            return {
                'success': True,
                'trained_at': self.last_training,
                'results': results
            }

        except Exception as e:
            return {'success': False, 'error': str(e)}

        finally:
            self.is_training = False

    def update_pattern_memory(self, symbol: str) -> Dict[str, Any]:
        """Update pattern memory with historical data"""
        try:
            df = self.fetch_and_prepare_data(symbol, days=30)

            if df.empty:
                return {'success': False, 'error': 'No data'}

            # Get regime function
            def get_regime(window):
                return regime_classifier.get_regime_string(window)

            pattern_memory.update_from_historical(symbol, df, get_regime)

            return {'success': True, 'symbol': symbol, 'candles_processed': len(df)}

        except Exception as e:
            return {'success': False, 'error': str(e)}

    def end_of_day_routine(self):
        """
        End of day routine - runs at 3:45 PM IST.
        1. Download today's data
        2. Retrain models
        3. Update pattern memory
        4. Generate daily summary
        """
        print(f"\n{'='*50}")
        print(f"END OF DAY ROUTINE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*50}\n")

        results = {
            'timestamp': datetime.now().isoformat(),
            'training': {},
            'pattern_updates': {},
            'daily_summary': {}
        }

        try:
            # Train models
            print("\n[1/3] Training models...")
            training_result = self.train_all_models()
            results['training'] = training_result

            # Update pattern memory
            print("\n[2/3] Updating pattern memory...")
            for symbol in self.watchlist:
                pattern_result = self.update_pattern_memory(symbol)
                results['pattern_updates'][symbol] = pattern_result
                time.sleep(1)

            # Generate daily summary
            print("\n[3/3] Generating daily summary...")
            results['daily_summary'] = self._generate_daily_summary()

            # Save to log
            self._save_daily_log(results)

            print(f"\n{'='*50}")
            print("END OF DAY ROUTINE COMPLETE")
            print(f"{'='*50}\n")

        except Exception as e:
            print(f"Error in end of day routine: {e}")
            results['error'] = str(e)

        return results

    def _generate_daily_summary(self) -> Dict[str, Any]:
        """Generate summary of today's trading"""
        try:
            today = datetime.now().date().isoformat()
            today_trades = trade_journal.get_trades_by_date(today)

            if not today_trades:
                return {'message': 'No trades today'}

            closed_trades = [t for t in today_trades if t['status'] == 'CLOSED']
            total_pnl = sum(t.get('pnl', 0) for t in closed_trades)
            wins = sum(1 for t in closed_trades if t.get('pnl', 0) > 0)

            # Calculate discipline score
            psychology = trade_journal.get_psychology_analysis(days=1)
            discipline_scores = psychology.get('daily_discipline_scores', {})
            today_discipline = discipline_scores.get(today, 100)

            return {
                'date': today,
                'total_trades': len(today_trades),
                'closed_trades': len(closed_trades),
                'open_trades': len(today_trades) - len(closed_trades),
                'wins': wins,
                'losses': len(closed_trades) - wins,
                'total_pnl': round(total_pnl, 2),
                'win_rate': round(wins / len(closed_trades), 2) if closed_trades else 0,
                'discipline_score': today_discipline,
                'psychology_issues': psychology.get('psychology_issues', {}),
                'insights': psychology.get('insights', [])
            }

        except Exception as e:
            return {'error': str(e)}

    def _save_daily_log(self, results: Dict):
        """Save daily log to file"""
        try:
            log = []
            if os.path.exists(DAILY_LOG_FILE):
                with open(DAILY_LOG_FILE, 'r') as f:
                    log = json.load(f)

            log.append(results)

            # Keep last 90 days
            log = log[-90:]

            with open(DAILY_LOG_FILE, 'w') as f:
                json.dump(log, f, indent=2)

        except Exception as e:
            print(f"Error saving daily log: {e}")

    def start_scheduler(self):
        """Start the background scheduler for 3:45 PM training"""
        if self.scheduler_running:
            print("Scheduler already running")
            return

        def run_scheduler():
            # Schedule for 3:45 PM IST (10:15 UTC)
            schedule.every().day.at("15:45").do(self.end_of_day_routine)

            self.scheduler_running = True
            print("Scheduler started - will run end of day routine at 3:45 PM IST")

            while self.scheduler_running:
                schedule.run_pending()
                time.sleep(60)  # Check every minute

        thread = threading.Thread(target=run_scheduler, daemon=True)
        thread.start()

    def stop_scheduler(self):
        """Stop the background scheduler"""
        self.scheduler_running = False
        print("Scheduler stopped")

    def get_status(self) -> Dict[str, Any]:
        """Get trainer status"""
        return {
            'is_training': self.is_training,
            'last_training': self.last_training,
            'scheduler_running': self.scheduler_running,
            'watchlist': self.watchlist,
            'training_results': self.training_results
        }


# Global instance
daily_trainer = DailyTrainer()


def initial_setup():
    """Run on first startup to ensure models are trained"""
    print("\n" + "="*60)
    print("INITIAL SETUP - Training AI Models")
    print("This may take 2-3 minutes...")
    print("="*60 + "\n")

    # Check if models exist
    models_exist = False
    for symbol in daily_trainer.watchlist:
        model_path = f'models/model_{symbol.replace(".", "_")}.pkl'
        if os.path.exists(model_path):
            models_exist = True
            break

    if not models_exist:
        print("No existing models found. Starting initial training...")
        daily_trainer.train_all_models(force=True)
    else:
        print("Existing models found. Skipping initial training.")
        print("Use /api/model/retrain to manually retrain if needed.")

    # Start the scheduler
    daily_trainer.start_scheduler()

    print("\n" + "="*60)
    print("SETUP COMPLETE - Ready for trading!")
    print("="*60 + "\n")
