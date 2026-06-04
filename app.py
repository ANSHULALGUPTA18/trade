"""
AI Intraday Trading Assistant
Flask Backend with WebSocket support
"""

import os
import json
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, Any

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import yfinance as yf
import pandas as pd

# Import modules
from engine import TechnicalEngine
from ai_brain import ai_manager
from pattern_memory import pattern_memory
from market_regime import regime_classifier
from risk_manager import risk_manager
from journal import trade_journal
from trainer import daily_trainer, initial_setup
from backtester import backtester

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'trading-assistant-secret-key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Initialize engine
engine = TechnicalEngine()

# Cache for data
data_cache = {}
CACHE_DURATION = 60  # seconds

# Default settings
DEFAULT_SETTINGS = {
    'capital': 100000,
    'risk_per_trade': 0.01,
    'daily_loss_limit': 0.02,
    'symbols': ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', '^NSEI'],
    'interval': '5m',
    'auto_refresh': 60
}


def get_cached_data(symbol: str, interval: str = '5m', period: str = '5d') -> pd.DataFrame:
    """Get data from cache or fetch new"""
    cache_key = f"{symbol}_{interval}_{period}"
    now = time.time()

    if cache_key in data_cache:
        cached_time, df = data_cache[cache_key]
        if now - cached_time < CACHE_DURATION:
            return df

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)

        if df.empty:
            # Try to return cached data even if stale
            if cache_key in data_cache:
                return data_cache[cache_key][1]
            return pd.DataFrame()

        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        data_cache[cache_key] = (now, df)
        return df

    except Exception as e:
        print(f"Error fetching {symbol}: {e}")
        if cache_key in data_cache:
            return data_cache[cache_key][1]
        return pd.DataFrame()


def get_full_signal(symbol: str, interval: str = '5m') -> Dict[str, Any]:
    """Generate complete trading signal with all layers"""
    try:
        # Fetch data
        df = get_cached_data(symbol, interval)

        if df.empty or len(df) < 50:
            return {
                'symbol': symbol,
                'error': 'Insufficient data',
                'combined_signal': 'WAIT',
                'timestamp': datetime.now().isoformat()
            }

        # Calculate indicators
        df = engine.calculate_all_indicators(df)

        # Layer 1: Rule-based signal
        rule_signal = engine.get_rule_signal(df)

        # Layer 3: Pattern memory signal (do this before ML to add features)
        patterns = pattern_memory.detect_patterns(df)
        regime_result = regime_classifier.classify(df)

        # Add pattern features for ML model (must match training features)
        df['is_doji'] = False
        df['is_hammer'] = False
        df['is_engulfing'] = False
        df['regime_score'] = regime_result.get('confidence', 0.5)

        # Mark patterns on latest candle
        for p in patterns:
            if p['name'] == 'doji':
                df.iloc[-1, df.columns.get_loc('is_doji')] = True
            elif p['name'] == 'hammer':
                df.iloc[-1, df.columns.get_loc('is_hammer')] = True
            elif 'engulfing' in p['name']:
                df.iloc[-1, df.columns.get_loc('is_engulfing')] = True

        # Layer 2: AI/ML signal
        brain = ai_manager.get_brain(symbol)
        ml_signal = brain.predict(df) if brain.is_trained else {
            'signal': 'WAIT',
            'probability': 0.5,
            'confidence': 0,
            'reasoning': ['Model not trained']
        }
        pattern_signal = pattern_memory.get_pattern_signal(
            patterns, symbol, regime_result['regime']
        )

        # Get support/resistance
        sr_levels = regime_classifier.get_support_resistance(df)

        # Calculate entry/exit levels
        combined_signal = _combine_signals(rule_signal, ml_signal, pattern_signal, regime_result)
        entry_exit = engine.calculate_entry_exit(df, combined_signal)

        # Ensure proper entry/exit calculation with ATR
        latest = df.iloc[-1]
        atr_val = latest.get('atr', None)
        print(f"DEBUG: ATR from df = {atr_val}, Close = {latest['Close']}")
        if atr_val is None or pd.isna(atr_val) or atr_val == 0:
            atr = float(latest['Close']) * 0.01
        else:
            atr = float(atr_val)
        current_price = float(latest['Close'])
        print(f"DEBUG: Using ATR = {atr}, Price = {current_price}, Signal = {combined_signal}")

        if combined_signal in ['BUY', 'WEAK_BUY']:
            entry_exit = {
                'entry': round(current_price, 2),
                'stop_loss': round(current_price - 1.5 * atr, 2),
                'target1': round(current_price + 2 * atr, 2),
                'target2': round(current_price + 3 * atr, 2),
                'risk': round(1.5 * atr, 2),
                'reward': round(2 * atr, 2),
                'risk_reward_ratio': round(2 / 1.5, 2),
                'direction': 'LONG',
                'atr': round(atr, 2)
            }
        elif combined_signal in ['SELL', 'WEAK_SELL']:
            entry_exit = {
                'entry': round(current_price, 2),
                'stop_loss': round(current_price + 1.5 * atr, 2),
                'target1': round(current_price - 2 * atr, 2),
                'target2': round(current_price - 3 * atr, 2),
                'risk': round(1.5 * atr, 2),
                'reward': round(2 * atr, 2),
                'risk_reward_ratio': round(2 / 1.5, 2),
                'direction': 'SHORT',
                'atr': round(atr, 2)
            }
        else:  # WAIT - show potential long levels
            entry_exit = {
                'entry': round(current_price, 2),
                'stop_loss': round(current_price - 1.5 * atr, 2),
                'target1': round(current_price + 2 * atr, 2),
                'target2': round(current_price + 3 * atr, 2),
                'risk': round(1.5 * atr, 2),
                'reward': round(2 * atr, 2),
                'risk_reward_ratio': round(2 / 1.5, 2),
                'direction': 'NEUTRAL',
                'atr': round(atr, 2)
            }

        # Get indicator summary
        indicators = engine.get_indicator_summary(df)

        # Risk parameters
        risk_status = risk_manager.get_status()
        position_size = risk_manager.calculate_position_size(
            entry_price=entry_exit['entry'],
            stop_loss=entry_exit['stop_loss'],
            win_rate=0.5,
            avg_win=1,
            avg_loss=1,
            regime_modifier=regime_result.get('position_modifier', 1.0)
        )

        # Build reasoning chain
        reasoning = []
        reasoning.extend(rule_signal.get('reasoning', []))
        reasoning.extend(ml_signal.get('reasoning', []))
        reasoning.extend(pattern_signal.get('reasoning', []))
        if regime_result.get('reduce_size'):
            reasoning.append(f"Position size reduced due to {regime_result['regime']}")

        # Time risk check
        time_risk = risk_manager.get_time_risk()
        if time_risk['risk_level'] == 'HIGH':
            reasoning.append(f"Time Warning: {time_risk['time_warning']}")

        return {
            'symbol': symbol,
            'interval': interval,
            'timestamp': datetime.now().isoformat(),

            # Combined signal
            'combined_signal': combined_signal,
            'reasoning': reasoning,

            # Individual signals
            'rule_signal': {
                'signal': rule_signal['signal'],
                'strength': rule_signal.get('strength', 0),
                'reasoning': rule_signal.get('reasoning', [])
            },
            'ml_signal': {
                'signal': ml_signal['signal'],
                'probability': ml_signal.get('probability', 0.5),
                'confidence': ml_signal.get('confidence', 0),
                'model_accuracy': ml_signal.get('model_accuracy', 0),
                'reasoning': ml_signal.get('reasoning', [])
            },
            'pattern_signal': {
                'signal': pattern_signal['signal'],
                'patterns': pattern_signal.get('patterns', []),
                'reasoning': pattern_signal.get('reasoning', [])
            },

            # Market info
            'regime': regime_result,
            'support_resistance': sr_levels,
            'indicators': indicators,

            # Trading parameters
            'entry_exit': entry_exit,
            'position_size': position_size,
            'risk_status': {
                'trading_halted': risk_status['trading_halted'],
                'today_pnl': risk_status['today_pnl'],
                'streak_warning': risk_manager.get_streak_warning()
            },
            'time_risk': time_risk,

            # Chart data (last 100 candles)
            'chart_data': _prepare_chart_data(df.tail(100))
        }

    except Exception as e:
        print(f"Error generating signal: {e}")
        return {
            'symbol': symbol,
            'error': str(e),
            'combined_signal': 'WAIT',
            'timestamp': datetime.now().isoformat()
        }


def _combine_signals(rule: Dict, ml: Dict, pattern: Dict, regime: Dict) -> str:
    """Combine all signal sources into final signal"""
    # Weighted voting
    scores = {
        'BUY': 0,
        'SELL': 0,
        'WAIT': 0
    }

    # Rule signal (weight: 2)
    rule_sig = rule.get('signal', 'WAIT')
    if rule_sig in ['BUY', 'WEAK_BUY']:
        scores['BUY'] += 2
    elif rule_sig in ['SELL', 'WEAK_SELL']:
        scores['SELL'] += 2
    else:
        scores['WAIT'] += 2

    # ML signal (weight: 3 if high confidence)
    ml_sig = ml.get('signal', 'WAIT')
    ml_conf = ml.get('confidence', 0)
    weight = 3 if ml_conf > 60 else 2 if ml_conf > 40 else 1

    if ml_sig in ['BUY', 'WEAK_BUY']:
        scores['BUY'] += weight
    elif ml_sig in ['SELL', 'WEAK_SELL']:
        scores['SELL'] += weight
    else:
        scores['WAIT'] += weight

    # Pattern signal (weight: 2)
    pattern_sig = pattern.get('signal', 'WAIT')
    if pattern_sig == 'BUY':
        scores['BUY'] += 2
    elif pattern_sig == 'SELL':
        scores['SELL'] += 2
    else:
        scores['WAIT'] += 1

    # Regime adjustment
    if regime.get('action') == 'WAIT':
        scores['WAIT'] += 3  # Strong bias towards waiting

    # Get winner
    max_score = max(scores.values())
    if scores['BUY'] == max_score and scores['BUY'] > scores['WAIT']:
        return 'BUY'
    elif scores['SELL'] == max_score and scores['SELL'] > scores['WAIT']:
        return 'SELL'
    else:
        return 'WAIT'


def _prepare_chart_data(df: pd.DataFrame) -> list:
    """Prepare candlestick data for frontend chart"""
    chart_data = []
    for idx, row in df.iterrows():
        chart_data.append({
            'time': int(idx.timestamp()) if hasattr(idx, 'timestamp') else 0,
            'open': round(row['Open'], 2),
            'high': round(row['High'], 2),
            'low': round(row['Low'], 2),
            'close': round(row['Close'], 2),
            'volume': int(row['Volume'])
        })
    return chart_data


# ============== API ROUTES ==============

@app.route('/')
def index():
    """Serve the main dashboard"""
    return render_template('index.html')


@app.route('/api/signal/full')
def api_full_signal():
    """Get comprehensive trading signal"""
    symbol = request.args.get('symbol', 'RELIANCE.NS')
    interval = request.args.get('interval', '5m')
    result = get_full_signal(symbol, interval)

    # Fix entry/exit calculation with proper ATR
    try:
        ind = result.get('indicators', {})
        price_data = ind.get('price', {})
        current_price = price_data.get('close', 0)

        # Get ATR from indicators or calculate as 1% of price
        atr_data = ind.get('atr', {})
        atr = atr_data.get('value', current_price * 0.01) if isinstance(atr_data, dict) else current_price * 0.01
        if not atr or atr == 0:
            atr = current_price * 0.01

        signal = result.get('combined_signal', 'WAIT')

        if signal in ['BUY', 'WEAK_BUY']:
            direction = 'LONG'
            sl = current_price - 1.5 * atr
            t1 = current_price + 2 * atr
            t2 = current_price + 3 * atr
        elif signal in ['SELL', 'WEAK_SELL']:
            direction = 'SHORT'
            sl = current_price + 1.5 * atr
            t1 = current_price - 2 * atr
            t2 = current_price - 3 * atr
        else:
            direction = 'NEUTRAL'
            sl = current_price - 1.5 * atr
            t1 = current_price + 2 * atr
            t2 = current_price + 3 * atr

        result['entry_exit'] = {
            'entry': round(current_price, 2),
            'stop_loss': round(sl, 2),
            'target1': round(t1, 2),
            'target2': round(t2, 2),
            'risk': round(abs(current_price - sl), 2),
            'reward': round(abs(t1 - current_price), 2),
            'risk_reward_ratio': round(abs(t1 - current_price) / abs(current_price - sl), 2) if abs(current_price - sl) > 0 else 0,
            'direction': direction,
            'atr': round(atr, 2)
        }
    except Exception:
        pass  # Keep original entry_exit if fix fails

    return jsonify(result)


@app.route('/api/signal/quick')
def api_quick_signal():
    """Get quick signal without all details"""
    symbol = request.args.get('symbol', 'RELIANCE.NS')
    result = get_full_signal(symbol)
    return jsonify({
        'symbol': symbol,
        'signal': result.get('combined_signal', 'WAIT'),
        'price': result.get('indicators', {}).get('price', {}).get('close', 0),
        'change': result.get('indicators', {}).get('price', {}).get('change', 0),
        'timestamp': result.get('timestamp')
    })


@app.route('/api/model/status')
def api_model_status():
    """Get AI model status"""
    symbol = request.args.get('symbol', 'RELIANCE.NS')
    brain = ai_manager.get_brain(symbol)
    return jsonify(brain.get_status())


@app.route('/api/model/retrain', methods=['POST'])
def api_model_retrain():
    """Manually trigger model retraining"""
    symbol = request.args.get('symbol')

    if symbol:
        result = daily_trainer.train_model(symbol, force=True)
    else:
        result = daily_trainer.train_all_models(force=True)

    return jsonify(result)


@app.route('/api/backtest')
def api_backtest():
    """Run backtester"""
    symbol = request.args.get('symbol', 'RELIANCE.NS')
    days = int(request.args.get('days', 30))
    use_ml = request.args.get('use_ml', 'true').lower() == 'true'

    result = backtester.run_backtest(symbol, days, use_ml=use_ml)
    return jsonify(result)


@app.route('/api/pattern/stats')
def api_pattern_stats():
    """Get pattern reliability stats"""
    symbol = request.args.get('symbol', 'RELIANCE.NS')
    return jsonify(pattern_memory.get_all_pattern_stats(symbol))


@app.route('/api/risk/status')
def api_risk_status():
    """Get risk management status"""
    return jsonify(risk_manager.get_status())


@app.route('/api/journal/add', methods=['POST'])
def api_journal_add():
    """Add a trade to journal"""
    data = request.json
    result = trade_journal.add_trade(data)
    return jsonify(result)


@app.route('/api/journal/close', methods=['POST'])
def api_journal_close():
    """Close a trade"""
    data = request.json
    result = trade_journal.close_trade(
        trade_id=data.get('trade_id'),
        exit_price=data.get('exit_price'),
        notes=data.get('notes', '')
    )
    return jsonify(result)


@app.route('/api/journal/trades')
def api_journal_trades():
    """Get all trades"""
    limit = int(request.args.get('limit', 100))
    return jsonify(trade_journal.get_all_trades(limit))


@app.route('/api/journal/stats')
def api_journal_stats():
    """Get trading statistics"""
    days = int(request.args.get('days', 30))
    return jsonify(trade_journal.get_trade_stats(days))


@app.route('/api/journal/psychology')
def api_journal_psychology():
    """Get psychology analysis"""
    days = int(request.args.get('days', 30))
    return jsonify(trade_journal.get_psychology_analysis(days))


@app.route('/api/settings', methods=['GET', 'POST'])
def api_settings():
    """Get or save user settings"""
    settings_file = 'data/settings.json'

    if request.method == 'GET':
        try:
            if os.path.exists(settings_file):
                with open(settings_file, 'r') as f:
                    return jsonify(json.load(f))
        except:
            pass
        return jsonify(DEFAULT_SETTINGS)

    elif request.method == 'POST':
        try:
            settings = request.json

            # Update risk manager
            if 'capital' in settings:
                risk_manager.update_settings(
                    capital=settings.get('capital'),
                    risk_per_trade=settings.get('risk_per_trade'),
                    daily_loss_limit=settings.get('daily_loss_limit')
                )

            # Update watchlist
            if 'symbols' in settings:
                daily_trainer.save_watchlist(settings['symbols'])

            # Save to file
            os.makedirs('data', exist_ok=True)
            with open(settings_file, 'w') as f:
                json.dump(settings, f, indent=2)

            return jsonify({'success': True})

        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})


@app.route('/api/market/heatmap')
def api_market_heatmap():
    """Get signal status for all watched symbols"""
    symbols = daily_trainer.watchlist
    results = []

    for symbol in symbols:
        try:
            signal_data = get_full_signal(symbol)
            results.append({
                'symbol': symbol,
                'signal': signal_data.get('combined_signal', 'WAIT'),
                'price': signal_data.get('indicators', {}).get('price', {}).get('close', 0),
                'change': signal_data.get('indicators', {}).get('price', {}).get('change', 0),
                'regime': signal_data.get('regime', {}).get('regime', 'UNKNOWN')
            })
        except Exception as e:
            results.append({
                'symbol': symbol,
                'signal': 'ERROR',
                'error': str(e)
            })

        time.sleep(0.5)  # Rate limiting

    return jsonify(results)


@app.route('/api/trainer/status')
def api_trainer_status():
    """Get trainer status"""
    return jsonify(daily_trainer.get_status())


@app.route('/api/market/status')
def api_market_status():
    """Get market open/closed status"""
    now = datetime.now()
    hour = now.hour
    minute = now.minute
    day = now.weekday()

    is_weekday = day < 5
    time_minutes = hour * 60 + minute
    market_open = 9 * 60 + 15  # 9:15 AM
    market_close = 15 * 60 + 30  # 3:30 PM

    if not is_weekday:
        status = 'CLOSED'
        message = 'Weekend - Market Closed'
    elif time_minutes < market_open:
        status = 'PRE_MARKET'
        message = f'Pre-market. Opens at 9:15 AM'
    elif time_minutes > market_close:
        status = 'CLOSED'
        message = 'Market closed for today'
    else:
        status = 'OPEN'
        remaining = market_close - time_minutes
        hours = remaining // 60
        mins = remaining % 60
        message = f'{hours}h {mins}m until close'

    return jsonify({
        'status': status,
        'message': message,
        'timestamp': now.isoformat(),
        'is_trading_hours': status == 'OPEN'
    })


# ============== WEBSOCKET EVENTS ==============

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f"Client connected: {request.sid}")
    emit('connected', {'status': 'connected', 'timestamp': datetime.now().isoformat()})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f"Client disconnected: {request.sid}")


@socketio.on('subscribe')
def handle_subscribe(data):
    """Subscribe to symbol updates"""
    symbol = data.get('symbol', 'RELIANCE.NS')
    interval = data.get('interval', '5m')

    # Send initial data
    signal_data = get_full_signal(symbol, interval)
    emit('signal_update', signal_data)


def push_updates():
    """Background task to push updates to all clients"""
    while True:
        try:
            time.sleep(60)  # Every 60 seconds

            # Get heatmap data
            symbols = daily_trainer.watchlist[:4]  # Limit to 4 for performance

            updates = []
            for symbol in symbols:
                try:
                    signal_data = get_full_signal(symbol)
                    updates.append({
                        'symbol': symbol,
                        'signal': signal_data.get('combined_signal', 'WAIT'),
                        'price': signal_data.get('indicators', {}).get('price', {}).get('close', 0),
                        'change': signal_data.get('indicators', {}).get('price', {}).get('change', 0),
                        'timestamp': signal_data.get('timestamp')
                    })
                except:
                    pass
                time.sleep(1)

            socketio.emit('bulk_update', {
                'updates': updates,
                'timestamp': datetime.now().isoformat()
            })

        except Exception as e:
            print(f"Error in push_updates: {e}")


# ============== STARTUP ==============

def startup():
    """Run startup tasks"""
    print("\n" + "="*60)
    print("AI INTRADAY TRADING ASSISTANT")
    print("="*60)
    print(f"Starting at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")

    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    # Initialize trades file
    if not os.path.exists('trades.json'):
        with open('trades.json', 'w') as f:
            json.dump([], f)

    # Run initial setup (trains models if needed)
    initial_setup()

    # Start background update thread
    update_thread = threading.Thread(target=push_updates, daemon=True)
    update_thread.start()

    print("\nServer ready! Open http://localhost:5000 in your browser.\n")


if __name__ == '__main__':
    startup()
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
