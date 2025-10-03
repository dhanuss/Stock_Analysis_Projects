from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import re
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def _clean_text(text: str) -> str:
    cleaned = re.sub(r'<[^>]+>', ' ', text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def calculate_news_sentiment(news_items: List[Dict]) -> float:
    analyzer = SentimentIntensityAnalyzer()
    if not news_items:
        return 0.0
    scores = []
    for item in news_items:
        snippets: List[str] = []
        if isinstance(item, dict):
            title = item.get('title')
            summary = item.get('summary')
            if title:
                snippets.append(str(title))
            if summary:
                snippets.append(str(summary))
        elif isinstance(item, str):
            snippets.append(item)
        for snippet in snippets:
            cleaned = _clean_text(snippet)
            if not cleaned:
                continue
            polarity = analyzer.polarity_scores(cleaned)
            scores.append(polarity['compound'])
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def _calculate_rsi(close_series: pd.Series, window: int = 14) -> Optional[float]:
    if close_series is None or close_series.empty or len(close_series) < window + 1:
        return None
    delta = close_series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss.replace({0: np.nan})
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty else None


def _calculate_ema(close_series: pd.Series, span: int) -> Optional[float]:
    if close_series is None or close_series.empty:
        return None
    ema = close_series.ewm(span=span, adjust=False).mean()
    return float(ema.iloc[-1]) if not ema.empty else None


def _calculate_session_vwap(data: pd.DataFrame) -> Optional[float]:
    if data is None or data.empty:
        return None
    latest_date = data.index[-1].date()
    session = data[data.index.date == latest_date]
    if session.empty:
        session = data.tail(78)
    typical_price = (session["High"] + session["Low"] + session["Close"]) / 3
    cumulative_volume = session["Volume"].cumsum()
    price_volume = (typical_price * session["Volume"]).cumsum()
    valid = cumulative_volume.replace({0: np.nan})
    vwap_series = (price_volume / valid).dropna()
    if vwap_series.empty:
        return None
    return float(vwap_series.iloc[-1])


def calculate_technical_momentum(intraday_data: Optional[pd.DataFrame]) -> Dict[str, Optional[float]]:
    if intraday_data is None or intraday_data.empty:
        return {
            "rsi": None,
            "ema_fast": None,
            "ema_slow": None,
            "vwap": None,
            "technical_momentum": 0.0,
            "ema_score": 0.0,
            "vwap_score": 0.0,
        }
    close_series = intraday_data["Close"].dropna()
    rsi = _calculate_rsi(close_series)
    ema_fast = _calculate_ema(close_series, 5)
    ema_slow = _calculate_ema(close_series, 20)
    vwap = _calculate_session_vwap(intraday_data)

    rsi_score = 0.5
    if rsi is not None:
        if rsi < 30:
            rsi_score = 1.0
        elif rsi > 70:
            rsi_score = 0.0
        else:
            rsi_score = (70 - rsi) / 40
            rsi_score = max(0.0, min(1.0, rsi_score))

    ema_score = 1.0 if (ema_fast is not None and ema_slow is not None and ema_fast > ema_slow) else 0.0

    latest_close = float(close_series.iloc[-1]) if not close_series.empty else None
    vwap_score = 0.0
    price_vs_vwap = None
    if vwap is not None and latest_close is not None and vwap != 0:
        price_vs_vwap = ((latest_close - vwap) / vwap) * 100
        vwap_score = 1.0 if latest_close > vwap else 0.0

    technical_momentum = (rsi_score + ema_score + vwap_score) / 3
    return {
        "rsi": rsi,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "vwap": vwap,
        "technical_momentum": float(technical_momentum),
        "ema_score": float(ema_score),
        "vwap_score": float(vwap_score),
        "price_vs_vwap": price_vs_vwap,
    }


def calculate_volume_signal(daily_data: Optional[pd.DataFrame]) -> Tuple[float, Optional[float], Optional[float], Optional[float]]:
    if daily_data is None or daily_data.empty:
        return 0.0, None, None, None
    window = daily_data.tail(21)
    if window.empty or "Volume" not in window:
        return 0.0, None, None, None
    volumes = window["Volume"].dropna()
    if volumes.empty:
        return 0.0, None, None, None
    median_volume = float(volumes[:-1].median()) if len(volumes) > 1 else float(volumes.median())
    last_volume = float(volumes.iloc[-1])
    avg_volume = float(volumes[:-1].mean()) if len(volumes) > 1 else float(volumes.mean())
    volume_signal = 0.0
    if median_volume > 0 and last_volume > median_volume:
        volume_signal = min(1.0, (last_volume - median_volume) / median_volume)
    return float(volume_signal), avg_volume, median_volume, last_volume


def calculate_atr(daily_data: Optional[pd.DataFrame], window: int = 14) -> float:
    if daily_data is None or daily_data.empty or len(daily_data) < window + 1:
        return 0.0
    tr = pd.DataFrame(index=daily_data.index)
    tr["h-l"] = daily_data["High"] - daily_data["Low"]
    tr["h-pc"] = (daily_data["High"] - daily_data["Close"].shift()).abs()
    tr["l-pc"] = (daily_data["Low"] - daily_data["Close"].shift()).abs()
    true_range = tr.max(axis=1)
    atr = true_range.ewm(alpha=1 / window, adjust=False).mean()
    return float(atr.iloc[-1])


def _normalize_sentiment(sentiment: float) -> float:
    return max(0.0, min(1.0, (sentiment + 1) / 2))


def generate_reasons(
    news_sentiment: float,
    technical_metrics: Dict,
    volume_signal: float,
    agent_outputs: Dict,
) -> List[str]:
    reasons: List[str] = []
    if agent_outputs.get("news", {}).get("insight"):
        reasons.append(agent_outputs["news"]["insight"])
    else:
        if news_sentiment > 0.5:
            reasons.append("Bullish news flow in the past 48 hours.")
        elif news_sentiment > 0.1:
            reasons.append("Positive recent news sentiment.")

    rsi = technical_metrics.get("rsi")
    if rsi is not None:
        if rsi < 30:
            reasons.append("RSI shows oversold conditions with potential rebound.")
        elif rsi > 70:
            reasons.append("RSI indicates overbought territory; momentum may fade.")

    if technical_metrics.get("ema_score", 0) > 0:
        reasons.append("EMA5 is above EMA20, signalling short-term upside momentum.")
    else:
        reasons.append("EMA5 remains below EMA20, so trend confirmation is pending.")

    if technical_metrics.get("vwap_score", 0) > 0:
        reasons.append("Price trades above session VWAP, showing intraday strength.")

    if volume_signal > 0.5:
        reasons.append("Volume spike exceeds 20-day median, indicating strong interest.")
    elif volume_signal > 0.1:
        reasons.append("Volume is modestly above typical levels.")

    risk_insight = agent_outputs.get("risk", {}).get("insight")
    if risk_insight:
        reasons.append(risk_insight)

    intelligence = agent_outputs.get("intelligence")
    if intelligence:
        reasons.append(intelligence)

    return reasons[:5]


def calculate_support_resistance(daily_data: Optional[pd.DataFrame]) -> Dict[str, Optional[float]]:
    if daily_data is None or daily_data.empty:
        return {}

    last_day = daily_data.iloc[-1]
    high = last_day.get("High")
    low = last_day.get("Low")
    close = last_day.get("Close")

    if high is None or low is None or close is None:
        return {}

    pivot = (high + low + close) / 3
    r1 = (2 * pivot) - low
    s1 = (2 * pivot) - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)

    return {
        "pivot": pivot,
        "r1": r1,
        "s1": s1,
        "r2": r2,
        "s2": s2,
        "r3": r3,
        "s3": s3,
    }


def assemble_trade_levels(current_price: Optional[float], atr: float) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if current_price is None or atr is None:
        return None, None, None
    entry = current_price - 0.5 * atr
    exit_target = entry + 1.5 * atr if entry is not None else None
    stop_loss = entry - 1.0 * atr if entry is not None else None
    return entry, exit_target, stop_loss


def calculate_base_profile(
    news_items: List[Dict],
    intraday_data: Optional[pd.DataFrame],
    daily_data: Optional[pd.DataFrame],
    current_price: Optional[float],
) -> Dict:
    news_sentiment = calculate_news_sentiment(news_items)
    technical_metrics = calculate_technical_momentum(intraday_data)
    volume_signal, avg_volume, median_volume, last_volume = calculate_volume_signal(daily_data)
    atr = calculate_atr(daily_data)
    support_resistance = calculate_support_resistance(daily_data)
    normalized_sentiment = _normalize_sentiment(news_sentiment)
    technical_momentum = technical_metrics.get("technical_momentum", 0.0)
    composite_score = (
        0.50 * normalized_sentiment
        + 0.35 * technical_momentum
        + 0.15 * volume_signal
    ) * 100
    entry_price, exit_price, stop_loss = assemble_trade_levels(current_price, atr)

    return {
        "news_sentiment": news_sentiment,
        "normalized_sentiment": normalized_sentiment,
        "technical_metrics": technical_metrics,
        "volume_signal": volume_signal,
        "avg_volume": avg_volume,
        "median_volume": median_volume,
        "last_volume": last_volume,
        "atr": atr,
        "composite_score": composite_score,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "stop_loss": stop_loss,
        "support_resistance": support_resistance,
    }


def enrich_with_agents(base_profile: Dict, agent_outputs: Dict) -> Dict:
    reasons = generate_reasons(
        base_profile.get("news_sentiment", 0.0),
        base_profile.get("technical_metrics", {}),
        base_profile.get("volume_signal", 0.0),
        agent_outputs,
    )
    enriched = dict(base_profile)
    enriched["reasons"] = reasons
    enriched["agents"] = agent_outputs
    return enriched
