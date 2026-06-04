# AI Intraday Trading Assistant

A local AI-powered trading assistant that learns from the market every day and improves its predictions over time. This is like having a 10-year experienced trader as your personal assistant - everything runs locally with zero cloud cost and zero API fees.

## Features

### Three Layers of Intelligence

1. **Rule-Based Layer** - Classic technical indicators (RSI, MACD, EMA, Bollinger Bands, etc.) that always run and never fail
2. **ML Layer** - RandomForest + XGBoost ensemble trained on YOUR market data that improves every day
3. **Pattern Memory Layer** - Remembers which candlestick patterns worked in the past on which symbols and at what time of day

All three layers vote. The final signal is the combined weighted decision.

### Key Features

- **Real-time signals** with WebSocket updates
- **AI model** that retrains daily at market close
- **Pattern recognition** with historical win rate tracking
- **Market regime classification** (trending, ranging, volatile)
- **Risk management** with Kelly Criterion position sizing
- **Trade journal** with psychology tracking
- **Backtester** to validate strategies
- **Professional dark theme dashboard**

## Quick Start

### Setup

```bash
cd trader
pip install -r requirements.txt
python app.py
```

Open your browser to **http://localhost:5000**

### First Run

On first run, the app will:
1. Auto-download 60 days of historical data (takes 2-3 minutes)
2. Train the AI model automatically
3. Start the web dashboard
4. Schedule daily retraining at 3:45 PM IST (market close)

## Symbol Format

| Market | Format | Example |
|--------|--------|---------|
| NSE Stocks | SYMBOL.NS | RELIANCE.NS, TCS.NS, HDFCBANK.NS |
| Nifty 50 | ^NSEI | ^NSEI |
| Bank Nifty | ^NSEBANK | ^NSEBANK |

## API Endpoints

### Signals
- `GET /api/signal/full?symbol=X&interval=5m` - Full signal with all details
- `GET /api/signal/quick?symbol=X` - Quick signal

### AI Model
- `GET /api/model/status?symbol=X` - Model accuracy and training info
- `POST /api/model/retrain?symbol=X` - Manually trigger retraining

### Backtesting
- `GET /api/backtest?symbol=X&days=30` - Run backtest

### Pattern Analysis
- `GET /api/pattern/stats?symbol=X` - Pattern reliability stats

### Risk Management
- `GET /api/risk/status` - Today's P&L, limits, position sizing

### Trade Journal
- `POST /api/journal/add` - Log a trade
- `POST /api/journal/close` - Close a trade
- `GET /api/journal/trades` - Get all trades
- `GET /api/journal/stats` - Trading statistics
- `GET /api/journal/psychology` - Psychology analysis

### Settings
- `GET /api/settings` - Get settings
- `POST /api/settings` - Save settings

### Market
- `GET /api/market/status` - Open/Closed status
- `GET /api/market/heatmap` - Signal status for all watched symbols

## Dashboard Features

### Left Panel - Watchlist
- Symbol list with mini signal badges
- Click to load in main view
- Daily loss limit status bar

### Center Panel - Main View
- Candlestick chart with EMA overlays
- Combined signal box (BUY/SELL/WAIT)
- Three sub-signals with reasoning
- Entry, Stop Loss, Target levels
- Risk:Reward ratio

### Right Panel - Indicators
- RSI gauge with condition
- MACD histogram
- Volume ratio
- Bollinger Band position
- Market regime badge
- Support/Resistance levels
- AI model stats

### Bottom Tabs

1. **Trade Journal** - Log and track trades
2. **Analytics** - Win rate, P&L, discipline score
3. **AI Insights** - Personalized advice
4. **Backtester** - Test strategies on historical data
5. **Settings** - Capital, risk parameters, watchlist

## Risk Management Rules

- **Position Sizing**: Kelly Criterion with 50% scaling
- **Max Risk Per Trade**: 1% of capital (configurable)
- **Daily Loss Limit**: 2% of capital (configurable)
- **Streak Detection**: Reduces size after 3 losses
- **Time-Based Rules**: Warns about high-risk zones (first/last 15 minutes)

## Psychology Tracking

The app detects these patterns:
- **REVENGE TRADING** - Loss followed by quick re-entry
- **FOMO ENTRY** - Entered after price moved 0.5%+
- **EARLY EXIT** - Exited before target, target reached later
- **LATE EXIT** - Held past stop loss
- **OVERTRADING** - More than 5 trades in a session
- **OVERCONFIDENCE** - Increased size after winning streak

Each day gets a **Discipline Score** from 0-100.

## Daily Learning Routine

At 3:45 PM IST (market close), the app automatically:
1. Downloads today's data for all watched symbols
2. Labels each candle's outcome
3. Retrains ML model with new data
4. Compares new vs old model accuracy (keeps better one)
5. Updates pattern memory with today's pattern outcomes
6. Generates daily trade summary

## Technical Notes

- Uses `schedule` library for auto-retraining in background thread
- Models saved with `joblib` to `models/` folder
- yfinance rate limits handled with 1-second delays
- WebSocket via Flask-SocketIO for live updates
- All timestamps in IST (UTC+5:30)
- Graceful fallback if internet fails (uses cached data)

## File Structure

```
trader/
├── app.py              # Flask backend + API routes
├── engine.py           # Technical indicator engine
├── ai_brain.py         # ML model (RF + XGBoost)
├── pattern_memory.py   # Candlestick pattern recognition
├── market_regime.py    # Market condition classifier
├── risk_manager.py     # Position sizing + risk rules
├── journal.py          # Trade journal + psychology tracker
├── trainer.py          # Daily model retraining script
├── backtester.py       # Strategy backtester
├── models/             # Saved ML models (auto-created)
├── data/               # Historical data cache (auto-created)
├── trades.json         # Local trade journal
├── requirements.txt
└── templates/
    └── index.html      # Full dashboard UI
```

## Disclaimer

This is an educational tool for learning about algorithmic trading concepts. It is NOT financial advice. Always:
- Paper trade first
- Understand the risks
- Never trade money you can't afford to lose
- Past performance doesn't guarantee future results

## License

MIT License - Use at your own risk.
