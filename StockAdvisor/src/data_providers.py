from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import yfinance as yf

DEFAULT_NEWS_LOOKBACK_HOURS = 48
INTRADAY_LOOKBACK_DAYS = 5
DAILY_LOOKBACK_DAYS = 90


def _safe_first(series: pd.Series) -> Optional[float]:
    if series is None or series.empty:
        return None
    value = series.iloc[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_number(value) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_iso_datetime(value: str) -> Optional[datetime]:
    try:
        cleaned = value.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    except Exception:
        return None


def _extract_article_node(article: Dict) -> Dict:
    content = article.get("content")
    if isinstance(content, dict):
        return content
    return article


def _extract_article_url(article: Dict, node: Dict) -> Optional[str]:
    for candidate in (
        node.get("canonicalUrl"),
        node.get("clickThroughUrl"),
        article.get("canonicalUrl"),
        article.get("clickThroughUrl"),
        article.get("link"),
        article.get("url"),
    ):
        if not candidate:
            continue
        if isinstance(candidate, dict):
            link = candidate.get("url") or candidate.get("href")
            if link:
                return link
        elif isinstance(candidate, str):
            return candidate
    return None


def _extract_publisher(article: Dict, node: Dict) -> Optional[str]:
    provider = node.get("provider") or article.get("provider")
    if isinstance(provider, dict):
        return provider.get("displayName") or provider.get("name")
    if isinstance(provider, str):
        return provider
    return None


def _extract_summary(node: Dict) -> Optional[str]:
    for key in ("summary", "description", "shortSummary"):
        value = node.get(key)
        if value:
            if isinstance(value, str):
                return value
            return str(value)
    return None


def _extract_publish_time(article: Dict, node: Dict) -> Optional[datetime]:
    timestamp = article.get("providerPublishTime") or node.get("providerPublishTime")
    if timestamp:
        try:
            return datetime.fromtimestamp(timestamp, tz=timezone.utc)
        except Exception:
            pass
    for key in ("pubDate", "published", "publishedAt"):
        value = node.get(key) or article.get(key)
        if isinstance(value, str):
            parsed = _parse_iso_datetime(value)
            if parsed:
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed
    return None


def get_news(ticker: str, lookback_hours: int = DEFAULT_NEWS_LOOKBACK_HOURS) -> List[Dict]:
    """Return deduplicated recent news items with publish timestamps."""
    stock = yf.Ticker(ticker)
    articles = stock.news or []
    if not articles:
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    seen_keys = set()
    curated: List[Dict] = []

    for article in articles:
        if not isinstance(article, dict):
            continue
        node = _extract_article_node(article)
        title = node.get("title") or article.get("title")
        if title is None:
            continue
        title = str(title).strip()
        if not title:
            continue

        url = _extract_article_url(article, node)
        key = url or node.get("id") or article.get("id") or title
        if key and key in seen_keys:
            continue

        published_dt = _extract_publish_time(article, node) or datetime.now(timezone.utc)
        if published_dt < cutoff:
            continue

        publisher = _extract_publisher(article, node)
        summary = _extract_summary(node)

        curated.append(
            {
                "title": title,
                "publisher": publisher,
                "url": url,
                "summary": summary,
                "published_at": published_dt,
            }
        )

        if key:
            seen_keys.add(key)
        if len(curated) >= 5:
            break

    return curated


def get_intraday_data(ticker: str, interval: str = "5m", lookback_days: int = INTRADAY_LOOKBACK_DAYS) -> Optional[pd.DataFrame]:
    stock = yf.Ticker(ticker)
    try:
        history = stock.history(period=f"{lookback_days}d", interval=interval, auto_adjust=False)
    except Exception:
        return None
    if history is None or history.empty:
        return None
    return history


def get_daily_data(ticker: str, lookback_days: int = DAILY_LOOKBACK_DAYS) -> Optional[pd.DataFrame]:
    stock = yf.Ticker(ticker)
    try:
        history = stock.history(period=f"{lookback_days}d", interval="1d", auto_adjust=False)
    except Exception:
        return None
    if history is None or history.empty:
        return None
    return history


def get_current_price(ticker: str, intraday: Optional[pd.DataFrame] = None, daily: Optional[pd.DataFrame] = None) -> Optional[float]:
    ticker_obj = yf.Ticker(ticker)
    info_price = _safe_number(ticker_obj.info.get("currentPrice")) if ticker_obj.info else None
    if info_price:
        return info_price
    if intraday is not None and not intraday.empty:
        return _safe_number(intraday["Close"].iloc[-1])
    if daily is not None and not daily.empty:
        return _safe_number(daily["Close"].iloc[-1])
    return None


def get_key_financials(ticker: str) -> Dict:
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    cashflow = stock.cashflow if hasattr(stock, "cashflow") else pd.DataFrame()
    balance_sheet = stock.balance_sheet if hasattr(stock, "balance_sheet") else pd.DataFrame()

    current_ratio = _safe_number(info.get("currentRatio"))
    operating_cashflow = None
    if isinstance(cashflow, pd.DataFrame) and not cashflow.empty and "Operating Cash Flow" in cashflow.index:
        operating_cashflow = _safe_number(_safe_first(cashflow.loc["Operating Cash Flow"]))

    total_debt = _safe_number(info.get("totalDebt"))
    shareholder_equity = None
    if isinstance(balance_sheet, pd.DataFrame) and not balance_sheet.empty and "Total Stockholder Equity" in balance_sheet.index:
        shareholder_equity = _safe_number(_safe_first(balance_sheet.loc["Total Stockholder Equity"]))

    debt_to_equity = None
    distress_flag = False
    if total_debt is not None and shareholder_equity not in (None, 0):
        debt_to_equity = total_debt / shareholder_equity if shareholder_equity else None
        if debt_to_equity is not None and debt_to_equity > 3:
            distress_flag = True

    short_ratio = _safe_number(info.get("shortRatio"))
    if short_ratio is not None and short_ratio > 10:
        distress_flag = True

    earnings_growth = _safe_number(info.get("earningsQuarterlyGrowth"))
    if earnings_growth is not None and earnings_growth < -0.5:
        distress_flag = True

    return {
        "current_ratio": current_ratio,
        "operating_cashflow": operating_cashflow,
        "total_debt": total_debt,
        "shareholder_equity": shareholder_equity,
        "debt_to_equity": debt_to_equity,
        "market_cap": _safe_number(info.get("marketCap")),
        "avg_daily_volume": _safe_number(info.get("averageDailyVolume10Day")) or _safe_number(info.get("averageVolume")),
        "distress_flag": distress_flag,
        "number_of_analyst_opinions": _safe_number(info.get("numberOfAnalystOpinions")),
    }


def get_liquidity_metrics(daily_data: pd.DataFrame) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if daily_data is None or daily_data.empty:
        return None, None, None
    window = daily_data.tail(20)
    if window.empty:
        return None, None, None
    volumes = window["Volume"].dropna()
    if volumes.empty:
        return None, None, None
    median_volume = float(volumes.median())
    avg_volume = float(volumes.mean())
    last_volume = float(volumes.iloc[-1])
    return avg_volume, median_volume, last_volume


def get_latest_timestamp(frame: Optional[pd.DataFrame]) -> Optional[str]:
    if frame is None or frame.empty:
        return None
    ts = frame.index[-1]
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.isoformat()
    return None


def resolve_universe(default_universe: Sequence[str], custom: Optional[str] = None) -> List[str]:
    if not custom:
        return list(default_universe)
    parts = [p.strip().upper() for p in custom.split(",") if p.strip()]
    return parts or list(default_universe)
