from __future__ import annotations

import asyncio
import datetime as dt
import os
from typing import Dict, List, Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agents import AgentOrchestrator, GeminiClient
from .config import get_setting
from .data_providers import (
    get_current_price,
    get_daily_data,
    get_intraday_data,
    get_latest_timestamp,
    get_news,
    get_key_financials,
)
from .ranking import calculate_base_profile, enrich_with_agents, calculate_news_sentiment

app = FastAPI()

static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


gemini_client = GeminiClient()
agent_orchestrator = AgentOrchestrator(gemini_client if gemini_client.available else None)


@app.get("/")
async def read_index():
    return FileResponse(os.path.join(static_dir, "index.html"))


def _build_agent_metrics(base_profile: Dict) -> Dict:
    technical = base_profile.get("technical_metrics", {})
    return {
        "news_sentiment": base_profile.get("news_sentiment", 0.0),
        "composite_score": base_profile.get("composite_score", 0.0),
        "technical_momentum": technical.get("technical_momentum"),
        "rsi": technical.get("rsi"),
        "ema_fast": technical.get("ema_fast"),
        "ema_slow": technical.get("ema_slow"),
        "price_vs_vwap": technical.get("price_vs_vwap"),
    }


def _serialize_news(news_items: List[Dict]) -> List[Dict]:
    serialized: List[Dict] = []
    for item in news_items[:5]:
        if not item:
            continue
        published_at = item.get("published_at")
        if isinstance(published_at, dt.datetime):
            published = published_at.isoformat()
        else:
            published = published_at
        serialized.append(
            {
                "title": item.get("title"),
                "publisher": item.get("publisher"),
                "url": item.get("url"),
                "summary": item.get("summary"),
                "published_at": published,
            }
        )
    return serialized


def _extract_headlines(news_items: List[Dict], max_items: int = 5) -> List[Dict]:
    headlines: List[Dict] = []
    for item in news_items:
        if not item:
            continue
        title = item.get("title")
        url = item.get("url")
        if not title:
            continue
        headlines.append({"title": title, "url": url})
        if len(headlines) >= max_items:
            break
    return headlines


def _meets_financial_filters(financials: Dict) -> bool:
    if not financials:
        return False
    current_ratio = financials.get("current_ratio")
    ocf = financials.get("operating_cashflow")
    distress = financials.get("distress_flag", False)
    if current_ratio is None or current_ratio < 1.0:
        return False
    if ocf is None or ocf <= 0:
        return False
    if distress:
        return False
    min_market_cap = get_setting("min_market_cap", 5_000_000_000)
    market_cap = financials.get("market_cap")
    if market_cap is None or market_cap < min_market_cap:
        return False
    min_analyst_opinions = get_setting("min_analyst_opinions", 3)
    analyst_opinions = financials.get("number_of_analyst_opinions")
    if analyst_opinions is None or analyst_opinions < min_analyst_opinions:
        return False
    return True


def _meets_liquidity_filters(base_profile: Dict, financials: Dict) -> bool:
    avg_volume_profile = base_profile.get("avg_volume")
    avg_volume_info = financials.get("avg_daily_volume")
    avg_volume = avg_volume_profile or avg_volume_info
    if avg_volume is None or avg_volume < 500_000:
        return False
    return True


def _build_financial_payload(financials: Dict) -> Dict:
    return {
        "current_ratio": financials.get("current_ratio"),
        "ocf_ttm": financials.get("operating_cashflow"),
        "debt_to_equity": financials.get("debt_to_equity"),
        "market_cap": financials.get("market_cap"),
        "avg_daily_volume": financials.get("avg_daily_volume"),
        "distress_flag": financials.get("distress_flag", False),
    }


async def _evaluate_ticker(
    ticker: str,
    news_items: List[Dict],
    explain: bool,
) -> Optional[Dict]:
    loop = asyncio.get_running_loop()

    print(f"[{ticker}] Fetching intraday and daily data...")
    intraday_data_task = loop.run_in_executor(None, get_intraday_data, ticker)
    daily_data_task = loop.run_in_executor(None, get_daily_data, ticker)
    intraday_data, daily_data = await asyncio.gather(intraday_data_task, daily_data_task)

    if intraday_data is None or intraday_data.empty or daily_data is None or daily_data.empty:
        return None

    current_price = get_current_price(ticker, intraday=intraday_data, daily=daily_data)
    if current_price is None:
        return None

    print(f"[{ticker}] Fetching key financials...")
    financials = await loop.run_in_executor(None, get_key_financials, ticker)
    if not _meets_financial_filters(financials):
        return None

    print(f"[{ticker}] Calculating base profile...")
    base_profile = calculate_base_profile(news_items, intraday_data, daily_data, current_price)

    if not _meets_liquidity_filters(base_profile, financials):
        return None

    print(f"[{ticker}] Evaluating with agents...")
    agent_metrics = _build_agent_metrics(base_profile)
    agent_outputs = agent_orchestrator.evaluate(ticker, news_items, agent_metrics, financials)
    print(f"[{ticker}] Enriching with agent output...")
    enriched_profile = enrich_with_agents(base_profile, agent_outputs)

    payload = {
        "symbol": ticker,
        "current_price": current_price,
        "entry_price": enriched_profile.get("entry_price"),
        "exit_price": enriched_profile.get("exit_price"),
        "stop_loss": enriched_profile.get("stop_loss"),
        "sentiment_score": enriched_profile.get("news_sentiment"),
        "composite_score": enriched_profile.get("composite_score"),
        "volume": enriched_profile.get("last_volume"),
        "avg_volume": enriched_profile.get("avg_volume"),
        "median_volume": enriched_profile.get("median_volume"),
        "reasons": enriched_profile.get("reasons", []),
        "headlines": _extract_headlines(news_items),
        "news": _serialize_news(news_items) if explain else None,
        "financials": _build_financial_payload(financials),
        "timestamp": get_latest_timestamp(intraday_data) or get_latest_timestamp(daily_data),
    }

    if not explain:
        payload.pop("news")
        payload.pop("agents", None)
    else:
        payload["agents"] = enriched_profile.get("agents", agent_outputs)

    print(f"[{ticker}] Evaluation complete.")
    return payload


@app.get("/api/v1/top-momentum")
async def get_top_momentum(
    since: int = Query(48, ge=6, le=168, description="Lookback window in hours"),
    limit: int = Query(10, ge=1, le=25, description="Number of tickers to return"),
    explain: bool = Query(False, description="Include agent insights and news details"),
):
    # Start with a broad list of S&P 500 stocks and filter based on news and financial data.
    tickers = [
        "A", "AAL", "AAPL", "ABBV", "ABNB", "ABT", "ACGL", "ACN", "ADBE", "ADI", "ADM", "ADP", "ADSK", "AEE",
        "AEP", "AES", "AFL", "AIG", "AIZ", "AJG", "AKAM", "ALB", "ALGN", "ALK", "ALL", "ALLE", "AMAT", "AMCR",
        "AMD", "AME", "AMGN", "AMP", "AMT", "AMZN", "ANET", "ANSS", "AON", "AOS", "APA", "APD", "APH", "APO",
        "APP", "APTV", "ARE", "ATO", "AVB", "AVGO", "AVY", "AWK", "AXON", "AXP", "AZO", "BA", "BAC", "BALL",
        "BAX", "BBY", "BDX", "BEN", "BF.B", "BG", "BIIB", "BIO", "BK", "BKNG", "BKR", "BLDR", "BLK", "BMY",
        "BR", "BRK.B", "BRO", "BSX", "BWA", "BXP", "C", "CAG", "CAH", "CARR", "CAT", "CB", "CBOE", "CBRE",
        "CCI", "CCL", "CDAY", "CDNS", "CDW", "CE", "CEG", "CF", "CFG", "CHD", "CHRW", "CHTR", "CI", "CINF",
        "CL", "CLX", "CMA", "CMCSA", "CME", "CMG", "CMI", "CMS", "CNC", "CNP", "COF", "COIN", "COO", "COP",
        "COR", "COST", "CPB", "CPRT", "CPT", "CPAY", "CRWD", "CSGP", "CSX", "CTAS", "CTLT", "CTRA", "CTSH",
        "CTVA", "CVS", "CVX", "CZR", "D", "DAL", "DASH", "DAY", "DD", "DE", "DECK", "DELL", "DG", "DGX",
        "DHI", "DHR", "DIS", "DLR", "DLTR", "DOV", "DOW", "DPZ", "DRI", "DTE", "DUK", "DVA", "DVN", "DXCM",
        "EA", "EBAY", "ECL", "ED", "EEFT", "EFX", "EIX", "EL", "ELV", "EME", "EMN", "EMR", "EOG", "EPAM",
        "EQIX", "EQR", "EQT", "ERIE", "ES", "ESS", "ETN", "ETR", "ETSY", "EVRG", "EW", "EXC", "EXPD", "EXPE",
        "EXR", "F", "FANG", "FAST", "FCX", "FDS", "FDX", "FE", "FFIV", "FI", "FICO", "FIS", "FITB", "FLT",
        "FMC", "FOX", "FOXA", "FRT", "FSLR", "FTNT", "FTV",
        "GD", "GE", "GEHC", "GEV", "GEN", "GILD", "GIS",
        "GL", "GLW", "GM", "GNRC", "GOOG", "GOOGL", "GPC", "GPN", "GRMN", "GS", "GWW", "HAL", "HAS", "HBAN",
        "HCA", "HD", "HES", "HIG", "HII", "HLT", "HOLX", "HON", "HPE", "HPQ", "HRL", "HSIC", "HST", "HSY",
        "HUBB", "HUM", "HWM", "IBM", "ICE", "IDXX", "IEX", "IFF", "ILMN", "INCY", "INTC", "INTU", "INVH",
        "IP", "IPG", "IQV", "IR", "IRM", "ISRG", "IT", "ITW", "IVZ", "J", "JBHT", "JBL", "JCI", "JKHY",
        "JNJ", "JNPR", "JPM", "K", "KDP", "KEY", "KEYS", "KHC", "KIM", "KLAC", "KMB", "KMI", "KMX", "KO",
        "KR", "KVUE", "L", "LDOS", "LEN", "LH", "LHX", "LIN", "LKQ", "LLY", "LMT", "LNT", "LOW", "LRCX",
        "LULU", "LUV", "LVS", "LW", "LYB", "LYV", "MA", "MAA", "MAR", "MAS", "MCD", "MCK", "MCO", "MDLZ",
        "MDT", "MET", "META", "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC", "MMM", "MNST", "MO", "MOH", "MOS",
        "MPC", "MPWR", "MRK", "MRNA", "MRO", "MS", "MSCI", "MSFT", "MSI", "MTB", "MTD", "MU", "NCLH", "NDAQ",
        "NDSN", "NEE", "NEM", "NFLX", "NI", "NKE", "NOC", "NOW", "NRG", "NSC", "NTAP", "NTRS", "NUE", "NVDA",
        "NVR", "NWS", "NWSA", "NXPI", "O", "ODFL", "OGN", "OKE", "OMC", "ON", "ORCL", "ORLY", "OTIS", "OXY",
        "PANW", "PARA", "PAYC", "PAYX", "PCAR", "PCG", "PEAK", "PEG", "PEP", "PFE", "PFG", "PG", "PGR",
        "PH", "PHM", "PKG", "PLD", "PM", "PNC", "PNR", "PNW", "POOL", "PPG", "PPL", "PRU", "PSA", "PSX",
        "PTC", "PWR", "PXD", "PYPL", "QCOM", "QRVO", "RCL", "REG", "REGN", "RF", "RHI", "RJF", "RL", "RMD",
        "ROK", "ROL", "ROP", "ROST", "RSG", "RTX", "SBAC", "SBUX", "SCHW", "SHW", "SJM", "SLB", "SNA",
        "SNPS", "SO", "SPG", "SPGI", "SRE", "STE", "STLD", "STT", "STX", "STZ", "SWK", "SWKS", "SYF",
        "SYK", "SYY", "T", "TAP", "TDG", "TDY", "TECH", "TEL", "TER", "TFC", "TFX", "TGT", "TJX", "TMO",
        "TMUS", "TPR", "TRGP", "TRMB", "TROW", "TRV", "TSCO", "TSLA", "TSN", "TT", "TTWO", "TXN", "TXT",
        "TYL", "UAL", "UDR", "UHS", "ULTA", "UNH", "UNP", "UPS", "URI", "USB", "V", "VFC", "VICI", "VLO",
        "VMC", "VRSK", "VRSN", "VRTX", "VTR", "VTRS", "VZ", "WAB", "WAT", "WBA", "WBD", "WDC", "WEC",
        "WELL", "WFC", "WHR", "WM", "WMB", "WMT", "WRB", "WRK", "WST", "WTW", "WY", "WYNN", "XEL", "XOM",
        "XYL", "YUM", "ZBH", "ZBRA", "ZTS"
    ]
    lookback_hours = since
    loop = asyncio.get_running_loop()

    # 1. Fetch news for all tickers concurrently
    tasks = [loop.run_in_executor(None, get_news, ticker, lookback_hours) for ticker in tickers]
    news_results = await asyncio.gather(*tasks)

    # 2. Filter for positive sentiment
    tickers_with_news = []
    for i, news_items in enumerate(news_results):
        if news_items:
            sentiment = calculate_news_sentiment(news_items)
            if sentiment > 0:
                tickers_with_news.append((tickers[i], news_items))

    # 3. Evaluate tickers with positive sentiment concurrently
    tasks = [_evaluate_ticker(ticker, news_items, explain) for ticker, news_items in tickers_with_news]
    evaluated_results = await asyncio.gather(*tasks)
    
    evaluated = [result for result in evaluated_results if result is not None]

    evaluated.sort(key=lambda item: item.get("composite_score", 0.0), reverse=True)
    limited = evaluated[:limit]

    now = dt.datetime.now(dt.timezone.utc)
    market_status = "open" if 13 <= now.hour <= 20 else "closed"
    response = {
        "tickers": limited,
        "metadata": {
            "total_analyzed": len(tickers),
            "eligible": len(evaluated),
            "returned": len(limited),
            "last_updated": now.isoformat(),
            "market_status": market_status,
        },
    }
    return response