from __future__ import annotations

import os
from .config import get_setting
from typing import Dict, List, Optional

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-pro") -> None:
        self.available = False
        self._model = None
        key = api_key or get_setting("gemini_api_key") or os.getenv("GEMINI_API_KEY")
        if key and genai:
            try:
                genai.configure(api_key=key)
                self._model = genai.GenerativeModel(model_name)
                self.available = True
            except Exception:
                self.available = False

    def generate(self, prompt: str) -> Optional[str]:
        if not self.available or self._model is None:
            return None
        try:
            response = self._model.generate_content(prompt)
        except Exception:
            return None
        if response is None:
            return None
        text = getattr(response, "text", None)
        if text:
            return text.strip()
        parts = getattr(response, "candidates", None)
        if parts:
            combined = "\n".join(str(part) for part in parts if part)
            return combined.strip() or None
        return None


class BaseAgent:
    def __init__(self, gemini_client: Optional[GeminiClient] = None) -> None:
        self._gemini = gemini_client

    def _ask_gemini(self, prompt: str) -> Optional[str]:
        if not prompt or not self._gemini:
            return None
        return self._gemini.generate(prompt)


class NewsAnalysisAgent(BaseAgent):
    def analyze(self, ticker: str, news_items: List[Dict], sentiment_score: float) -> Dict:
        insight = None
        if news_items:
            headline_lines = [
                f"- {item.get('title')} (publisher: {item.get('publisher')})"
                for item in news_items
                if item.get("title")
            ]
            prompt = (
                "You are a market news analyst helping day traders. Summarise the key bullish or "
                "bearish catalysts in under 60 words and highlight risks. Ticker: {ticker}. Headlines:\n"
                + "\n".join(headline_lines)
                + f"\nBaseline sentiment score: {sentiment_score:.2f}."
            )
            insight = self._ask_gemini(prompt.format(ticker=ticker))
        confidence = min(1.0, max(0.0, abs(sentiment_score)))
        return {"insight": insight, "confidence": confidence}


class TechnicalAnalysisAgent(BaseAgent):
    def analyze(self, ticker: str, metrics: Dict) -> Dict:
        prompt = None
        if metrics:
            rsi = metrics.get("rsi")
            ema_fast = metrics.get("ema_fast")
            ema_slow = metrics.get("ema_slow")
            price_vs_vwap = metrics.get("price_vs_vwap")
            parts = [
                f"RSI={rsi:.2f}" if rsi is not None else "RSI=NA",
                f"EMA5={ema_fast:.2f}" if ema_fast is not None else "EMA5=NA",
                f"EMA20={ema_slow:.2f}" if ema_slow is not None else "EMA20=NA",
                f"VWAP delta={price_vs_vwap:.2f}%" if price_vs_vwap is not None else "VWAP delta=NA",
            ]
            prompt = (
                "Evaluate the intraday technical posture for {ticker} using these metrics: "
                + ", ".join(parts)
                + ". Offer a concise (<=40 words) take on momentum and key levels."
            )
        insight = self._ask_gemini(prompt.format(ticker=ticker)) if prompt else None
        return {"insight": insight}


class RiskAssessmentAgent(BaseAgent):
    def analyze(self, ticker: str, financials: Dict) -> Dict:
        if not financials:
            return {"insight": None, "risk_score": 1.0}
        current_ratio = financials.get("current_ratio")
        ocf = financials.get("operating_cashflow")
        debt_to_equity = financials.get("debt_to_equity")
        distress_flag = bool(financials.get("distress_flag"))
        parts = [
            f"Current ratio: {current_ratio:.2f}" if current_ratio is not None else None,
            f"OCF TTM: {ocf:,.0f}" if ocf is not None else None,
            f"Debt/Equity: {debt_to_equity:.2f}" if debt_to_equity is not None else None,
        ]
        summary_base = "; ".join(part for part in parts if part)
        prompt = None
        if summary_base:
            prompt = (
                "Assess fundamental risk posture for {ticker}. Key data: "
                + summary_base
                + f"; Distress flag: {distress_flag}. Summarise risk in <=35 words."
            )
        insight = self._ask_gemini(prompt.format(ticker=ticker)) if prompt else None
        risk_score = 1.0
        if distress_flag:
            risk_score = 0.0
        elif current_ratio is not None and current_ratio < 1.5:
            risk_score = 0.4
        elif debt_to_equity is not None and debt_to_equity > 1.5:
            risk_score = 0.5
        elif ocf is not None and ocf < 0:
            risk_score = 0.2
        return {"insight": insight, "risk_score": risk_score}


class MarketIntelligenceAgent(BaseAgent):
    def synthesize(
        self,
        ticker: str,
        composite_score: float,
        news_agent: Dict,
        technical_agent: Dict,
        risk_agent: Dict,
    ) -> Optional[str]:
        prompt = (
            "Combine these agent perspectives for {ticker}:\n"
            f"- Composite momentum score: {composite_score:.2f}\n"
            f"- News insight: {news_agent.get('insight')}\n"
            f"- Technical insight: {technical_agent.get('insight')}\n"
            f"- Risk insight: {risk_agent.get('insight')}\n"
            "Deliver a final 2-sentence trading takeaway with entry/exit caution."
        )
        return self._ask_gemini(prompt.format(ticker=ticker))


class AgentOrchestrator:
    def __init__(self, gemini_client: Optional[GeminiClient] = None) -> None:
        self.news_agent = NewsAnalysisAgent(gemini_client)
        self.technical_agent = TechnicalAnalysisAgent(gemini_client)
        self.risk_agent = RiskAssessmentAgent(gemini_client)
        self.intel_agent = MarketIntelligenceAgent(gemini_client)

    def evaluate(self, ticker: str, news_items: List[Dict], metrics: Dict, financials: Dict) -> Dict:
        print(f"[{ticker}] Running News Analysis Agent...")
        news_output = self.news_agent.analyze(ticker, news_items, metrics.get("news_sentiment", 0.0))
        print(f"[{ticker}] Running Technical Analysis Agent...")
        technical_output = self.technical_agent.analyze(ticker, metrics)
        print(f"[{ticker}] Running Risk Assessment Agent...")
        risk_output = self.risk_agent.analyze(ticker, financials)
        print(f"[{ticker}] Running Market Intelligence Agent...")
        intelligence = self.intel_agent.synthesize(
            ticker,
            metrics.get("composite_score", 0.0),
            news_output,
            technical_output,
            risk_output,
        )
        return {
            "news": news_output,
            "technical": technical_output,
            "risk": risk_output,
            "intelligence": intelligence,
        }
