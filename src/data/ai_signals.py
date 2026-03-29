"""AI/LLM signal generator using Claude API.

Analyzes markets using Claude to produce structured signals:
  - sentiment: float [-1, 1] from news/context analysis
  - confidence: float [0, 1] model's self-assessed confidence
  - probability: float [0, 1] LLM's probability estimate
  - reasoning_score: float [0, 1] quality of reasoning chain
  - news_volume: int number of relevant factors identified
  - event_novelty: float [0, 1] how unusual/unprecedented the event is

These signals feed into the ML feature pipeline via extract_ai_signal_features()
and the ensemble scorer as a weighted signal source.
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger("kalshi.ai_signals")


class AISignalGenerator:
    """Generate trading signals from Claude API analysis of markets."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1000,
        api_key: Optional[str] = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = None
        self._cache: dict[str, dict] = {}  # ticker -> {signals, timestamp}
        self._cache_ttl = 1800  # 30 minutes

    @property
    def client(self):
        """Lazy-load the Anthropic client."""
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "anthropic package required. Install with: pip install anthropic"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Anthropic client: {e}")
        return self._client

    @property
    def is_available(self) -> bool:
        """Check if AI signals can be generated (API key set)."""
        return bool(self._api_key)

    def analyze_market(
        self,
        market: dict,
        context: Optional[dict] = None,
    ) -> Optional[dict]:
        """Analyze a single market and return structured signals.

        Args:
            market: enriched market dict with ticker, title, category, prices, etc.
            context: optional additional context (weather forecast, sports stats, etc.)

        Returns:
            Signal dict with keys: sentiment, confidence, probability,
            reasoning_score, news_volume, event_novelty
            or None if analysis fails.
        """
        ticker = market.get("ticker", "")

        # Check cache
        cached = self._get_cached(ticker)
        if cached is not None:
            return cached

        if not self.is_available:
            logger.debug("AI signals unavailable: no API key")
            return None

        prompt = self._build_prompt(market, context)

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
                system=SYSTEM_PROMPT,
            )
            text = response.content[0].text
            signals = self._parse_response(text)

            if signals:
                self._cache[ticker] = {
                    "signals": signals,
                    "timestamp": time.time(),
                    "raw_response": text,
                }
                logger.info(
                    f"AI signal for {ticker}: prob={signals['probability']:.2f}, "
                    f"conf={signals['confidence']:.2f}"
                )
            return signals

        except Exception as e:
            logger.warning(f"AI analysis failed for {ticker}: {e}")
            return None

    def analyze_batch(
        self,
        markets: list[dict],
        max_markets: int = 10,
        context_map: Optional[dict[str, dict]] = None,
    ) -> dict[str, dict]:
        """Analyze multiple markets and return {ticker: signals} map.

        Prioritizes markets by edge potential (further from 50/50 = less interesting).
        """
        # Sort by how close to 50/50 (most uncertain = most value from AI)
        sorted_markets = sorted(
            markets,
            key=lambda m: abs((m.get("yes_bid", 0.5)) - 0.5),
        )

        results = {}
        for market in sorted_markets[:max_markets]:
            ticker = market.get("ticker", "")
            ctx = (context_map or {}).get(ticker)
            signals = self.analyze_market(market, context=ctx)
            if signals:
                results[ticker] = signals

        return results

    def _build_prompt(self, market: dict, context: Optional[dict] = None) -> str:
        """Build the analysis prompt for a market."""
        ticker = market.get("ticker", "")
        title = market.get("title", "")
        category = market.get("category", "")
        yes_bid = market.get("yes_bid", 0)
        no_bid = market.get("no_bid", 0)
        volume = market.get("volume", 0)
        hours = market.get("hours_to_close", 0)
        spread = market.get("spread", 0)

        prompt = f"""Analyze this prediction market and estimate the true probability.

**Market:** {title}
**Ticker:** {ticker}
**Category:** {category}
**Current YES price:** ${yes_bid:.2f} (market implied probability: {yes_bid:.0%})
**Current NO price:** ${no_bid:.2f}
**Volume:** {volume:,} contracts
**Hours to close:** {hours:.1f}
**Spread:** ${spread:.2f}
"""

        if context:
            prompt += "\n**Additional context:**\n"
            for key, value in context.items():
                prompt += f"- {key}: {value}\n"

        prompt += """
Based on your knowledge, provide your analysis as a JSON object with these exact keys:
{
  "probability": <float 0-1, your estimate of P(YES)>,
  "confidence": <float 0-1, how confident you are in your estimate>,
  "sentiment": <float -1 to 1, negative=bearish on YES, positive=bullish>,
  "reasoning_score": <float 0-1, how strong your reasoning chain is>,
  "news_volume": <int 0-10, how many relevant data points you considered>,
  "event_novelty": <float 0-1, how unprecedented this event is>,
  "reasoning": "<brief explanation of your analysis>"
}

Be calibrated: if you're unsure, set confidence low and probability near the market price.
Only diverge significantly from market price when you have strong reasoning."""

        return prompt

    def _parse_response(self, text: str) -> Optional[dict]:
        """Parse Claude's response into a structured signal dict."""
        # Try to extract JSON from the response
        json_match = re.search(r'\{[^{}]*"probability"[^{}]*\}', text, re.DOTALL)
        if not json_match:
            # Try finding any JSON block
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                logger.warning("Could not find JSON in AI response")
                return None
        else:
            json_str = json_match.group(0)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse AI response JSON: {json_str[:200]}")
            return None

        # Validate and clamp values
        signals = {
            "probability": _clamp(data.get("probability", 0.5), 0.01, 0.99),
            "confidence": _clamp(data.get("confidence", 0.5), 0.0, 1.0),
            "sentiment": _clamp(data.get("sentiment", 0.0), -1.0, 1.0),
            "reasoning_score": _clamp(data.get("reasoning_score", 0.5), 0.0, 1.0),
            "news_volume": max(0, int(data.get("news_volume", 0))),
            "event_novelty": _clamp(data.get("event_novelty", 0.5), 0.0, 1.0),
        }

        # Store reasoning separately (not a feature, but useful for logging)
        reasoning = data.get("reasoning", "")
        if reasoning:
            signals["_reasoning"] = reasoning

        return signals

    def _get_cached(self, ticker: str) -> Optional[dict]:
        """Return cached signals if still fresh."""
        entry = self._cache.get(ticker)
        if entry is None:
            return None
        age = time.time() - entry["timestamp"]
        if age > self._cache_ttl:
            del self._cache[ticker]
            return None
        return entry["signals"]

    def clear_cache(self):
        """Clear all cached signals."""
        self._cache.clear()

    def get_divergence(self, market: dict, signals: dict) -> float:
        """Compute how much the AI disagrees with the market price.

        Returns absolute difference between AI probability and market price.
        Useful for filtering: only trade when AI strongly disagrees.
        """
        market_price = market.get("yes_bid", 0.5)
        ai_prob = signals.get("probability", market_price)
        return abs(ai_prob - market_price)


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a numeric value to [lo, hi]."""
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return (lo + hi) / 2


# ---------------------------------------------------------------------------
# System prompt for market analysis
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a quantitative analyst evaluating prediction markets on Kalshi.

Your job is to estimate the true probability of binary events based on:
- Your knowledge of the domain (weather, sports, economics, crypto)
- Statistical base rates and historical patterns
- Current conditions and recent data
- Market microstructure (volume, spread, time to close)

Rules:
1. Be CALIBRATED — when you say 70%, events should happen ~70% of the time
2. Express UNCERTAINTY honestly via the confidence field
3. Don't anchor too heavily to the current market price
4. Consider base rates before adjusting for specific conditions
5. Flag when events are unprecedented (high event_novelty)
6. Always respond with valid JSON only — no extra text outside the JSON object"""
