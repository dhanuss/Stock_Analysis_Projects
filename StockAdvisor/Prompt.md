# Stock Trading Momentum Analyzer

## Project Overview
A web application that identifies day-trade candidates based on news sentiment and technical indicators, designed to run on Google Cloud Platform.

## High-Level Objective
Identify and rank top-10 tickers expected to show bullish intraday momentum using an **Agentic AI approach** with Google Gemini AI that analyzes:
1. Recent news sentiment (last 48 hours) - AI-powered contextual analysis
2. Short-term technical indicators - AI-powered Pattern recognition and trend analysis
3. Financial health fundamentals - AI-enhanced risk assessment
4. Volume and liquidity metrics - AI-powered Market behavior interpretation
5. Multi-source intelligence synthesis - Cross-referencing multiple data points

## Implementation Strategy
**Phased Approach** - Start with core functionality, then enhance with advanced features.

---

### Phase 1: Core Functionality (MVP)

#### **Features:**
- Basic news ingestion and sentiment analysis using agentic AI.
- Essential technical indicators (RSI, EMA, VWAP).
- Simple ranking algorithm using agentic AI.
- Basic web dashboard with a top-10 list.

#### **Data Sources & Filters:**
- **News Data**:
    - **Source**: Yahoo Finance news API.
    - **Coverage**: stocks with min 5 billion market value and covered by min 3 analysts.
    - **Frequency**: Every 60 minutes.
    - **Requirement**: Minimum 1 relevant article in the last 48 hours per ticker.
- **Market Data**:
    - **Source**: Yahoo Finance API.
    - **Backup**: Alpha Vantage, IEX Cloud.
    - **Frequency**: 5-minute intraday bars, updated every 5-15 minutes.
- **Fundamental Data & Filters**:
    - **Source**: Yahoo Finance API.
    - **Metrics**: Current ratio, total debt, operating cash flow (TTM).
    - **Hard Requirements**: Current ratio ≥ 1.0, OCF TTM > 0, no distress flags.
- **Volume & Liquidity Filter**:
    - Average daily volume > 500,000 shares.
    - Market cap > $5B (configurable).

#### **AI & Ranking:**
- **AI Integration**: Google Gemini Pro for news analysis, risk assessment, and technical interpretation.
- **Agentic Architecture**:
    1.  **News Analysis Agent**: Consumes news, uses Gemini for contextual sentiment.
    2.  **Technical Analysis Agent**: Analyzes patterns in core indicators.
    3.  **Risk Assessment Agent**: Evaluates financial health.
    4.  **Market Intelligence Agent**: Synthesizes insights for a final recommendation.
- **Composite Ranking Formula**:
  ```
  score = 0.50 × news_sentiment + 0.35 × technical_momentum + 0.15 × volume_signal
  ```
- **Technical Indicators**:
    - EMA (5, 20 periods)
    - RSI (14 periods)
    - VWAP (current day)
    - Volume spike vs 20-day median

#### **UI & API:**
- **Main Dashboard**: A simple table showing: `#`, `Ticker`, `currentPrice`, '3 Support-Resistence values' `sentiment`, `Composite`, `Headlines`, `Reasons`.
- **API Endpoint**: `GET /api/v1/top-momentum`

#### **Technical Stack:**
- **Backend**: Python with FastAPI, Pandas, NumPy, VADER, APScheduler.
- **Frontend**: Basic HTML with vanilla JavaScript to display API data.
- **Infrastructure**: Local development environment, with an eye towards future Cloud Run deployment.

---

### Phase 2: Enhanced Features

#### **Features:**
- Advanced indicators (MACD, Fibonacci calculations).
- Chart visualizations (candlestick, RSI, MACD).
- Detailed ticker view pages.
- More sophisticated entry/exit point calculations.

#### **AI & Ranking:**
- **Technical Indicators (Additions)**:
    - MACD (12,26,9)
    - ADX (14 periods)
    - OBV trend
    - ATR (14 periods) for volatility checks.
- **Entry/Exit Calculations (Fibonacci-based)**:
    - Calculate Fibonacci retracement levels.
    - Generate 3 entry and 3 exit price points.
    - Dynamic stop-loss based on VWAP and ATR.

#### **UI & API:**
- **UI Enhancements**:
    - Add columns for Fibonacci-based entry/exit points.
    - Interactive charts (e.g., using Recharts or TradingView).
    - Detailed ticker pages with article links.
- **API Endpoint**: `GET /api/v1/ticker/{symbol}/details`
  - **Query Params**: `include_charts=true`, `timeframe=1d`

#### **Technical Stack (Upgrades):**
- **Frontend**: Migrate to React with TypeScript, AG Grid for the table, and a charting library.
- **Styling**: Material-UI or Tailwind CSS.
- **Caching**: Implement Redis for API responses and AI prompts.

---

### Phase 3: Production Ready

#### **Features:**
- Performance optimization for all components.
- Robust error handling and system monitoring.
- Deployment automation scripts.
- Administrative override capabilities.

#### **Risk Management & Monitoring:**
- Flag rumor-level or unverified news.
- High-volatility warnings (ATR-adjusted threshold).
- Conservative stop-loss recommendations.
- Position sizing guidance (e.g., ≤1% of equity per trade).

#### **Infrastructure & Deployment (Google Cloud):**
- **Compute**: Deploy API to Cloud Run.
- **Database**: Use Cloud SQL for PostgreSQL and TimescaleDB for time-series data.
- **Storage**: Use Cloud Storage for article archives.
- **Monitoring**: Integrate with Cloud Monitoring and Logging.

#### **Success Metrics:**
- **Performance**: API response < 2 seconds.
- **Accuracy**: Manual verification of top picks against market movements.
- **Coverage**: 80%+ of liquid stocks with recent news are processed.
- **Uptime**: 99%+ during market hours.

---

## General Development Notes
- Start with a limited set of 50-100 liquid stocks to manage API rate limits.
- Use free data provider tiers during development and monitor usage.
- Implement proper error handling and fallback logic for external APIs (including Gemini).
- Cache AI responses and prompts to reduce API calls and costs.
- Develop specialized prompts for each agent, including market context and few-shot examples.
- Add chain-of-thought reasoning capabilities to prompts.
- Monitor AI API costs and usage patterns closely.