"""External zero-key grounding: Polymarket + Kalshi priors & Google News RSS."""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any


STOPWORDS = {
    "will", "what", "which", "when", "where", "who", "how", "many", "much", "the", "a", "an",
    "in", "on", "at", "by", "for", "to", "of", "and", "or", "is", "are", "be", "been", "being",
    "before", "after", "during", "over", "under", "between", "more", "than", "less", "have",
    "has", "had", "do", "does", "did", "with", "from", "into", "this", "that", "these", "those",
    "percent", "rate", "total", "year", "month", "week", "day", "2026", "2027", "report",
    "officially", "publicly", "resolve", "question", "value", "number", "average", "next",
}


@dataclass
class MarketPriorMatch:
    platform: str
    title: str
    probability: float
    similarity: float
    volume_24h: float
    url: str


@dataclass
class ResearchContext:
    keywords: list[str]
    news_headlines: list[str]
    market_matches: list[MarketPriorMatch]

    @property
    def best_binary_prior(self) -> float | None:
        if not self.market_matches:
            return None
        top = self.market_matches[0]
        if top.similarity >= 0.42 and top.volume_24h >= 100.0:
            return top.probability
        return None

    def format_prompt_block(self) -> str:
        lines: list[str] = []
        if self.market_matches:
            lines.append("Live External Prediction Markets (Crowd Benchmarks):")
            for m in self.market_matches[:3]:
                lines.append(
                    f"- [{m.platform}] {m.title} -> p={m.probability:.3f} "
                    f"(24h_vol=${m.volume_24h:,.0f}, match={m.similarity:.2f}) {m.url}"
                )
        else:
            lines.append("Live External Prediction Markets: No high-overlap liquid contract found.")

        if self.news_headlines:
            lines.append("\nRecent News Headlines (Google News RSS):")
            for h in self.news_headlines[:6]:
                lines.append(f"- {h}")
        else:
            lines.append("\nRecent News Headlines: None retrieved.")
        return "\n".join(lines)


def extract_keywords(title: str, max_terms: int = 6) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.]{1,}", title)
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower().strip(".")
        if len(low) < 3 or low in STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            out.append(tok)
        if len(out) >= max_terms:
            break
    return out


def _token_set(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) >= 3 and t not in STOPWORDS
    }


def _jaccard_and_overlap(q_tokens: set[str], m_tokens: set[str]) -> float:
    if not q_tokens or not m_tokens:
        return 0.0
    inter = len(q_tokens & m_tokens)
    if inter == 0:
        return 0.0
    jaccard = inter / len(q_tokens | m_tokens)
    recall = inter / len(q_tokens)
    return 0.5 * jaccard + 0.5 * recall


def _fetch_json(url: str, timeout_s: float = 10.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "EuroStudyForecaster/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def fetch_polymarket_matches(question_title: str, limit: int = 40) -> list[MarketPriorMatch]:
    q_tokens = _token_set(question_title)
    if not q_tokens:
        return []
    matches: list[MarketPriorMatch] = []
    try:
        rows = _fetch_json(
            f"https://gamma-api.polymarket.com/markets?active=true&closed=false&limit={limit}&order=volume24hr&ascending=false"
        )
    except Exception:
        return []

    for row in rows if isinstance(rows, list) else []:
        mtitle = str(row.get("question") or "")
        if not mtitle:
            continue
        sim = _jaccard_and_overlap(q_tokens, _token_set(mtitle))
        if sim < 0.25:
            continue
        prices_raw = row.get("outcomePrices")
        if isinstance(prices_raw, str):
            try:
                prices = json.loads(prices_raw)
            except Exception:
                prices = []
        elif isinstance(prices_raw, list):
            prices = prices_raw
        else:
            prices = []
        if not prices:
            continue
        try:
            p_yes = float(prices[0])
        except Exception:
            continue
        if not (0.0 <= p_yes <= 1.0):
            continue
        vol = float(row.get("volume24hr") or row.get("volumeNum") or 0.0)
        slug = str(row.get("slug") or "")
        matches.append(
            MarketPriorMatch(
                platform="Polymarket",
                title=mtitle,
                probability=p_yes,
                similarity=round(sim, 3),
                volume_24h=vol,
                url=f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com",
            )
        )
    return matches


def fetch_kalshi_matches(question_title: str, limit: int = 40) -> list[MarketPriorMatch]:
    q_tokens = _token_set(question_title)
    if not q_tokens:
        return []
    matches: list[MarketPriorMatch] = []
    try:
        data = _fetch_json(
            f"https://api.elections.kalshi.com/trade-api/v2/events?status=open&limit={limit}&with_nested_markets=true"
        )
    except Exception:
        return []

    for ev in data.get("events", []):
        ev_title = str(ev.get("title") or "")
        for m in ev.get("markets", [])[:5]:
            sub = str(m.get("subtitle") or m.get("title") or "")
            combined = f"{ev_title} {sub}".strip()
            sim = _jaccard_and_overlap(q_tokens, _token_set(combined))
            if sim < 0.25:
                continue
            bid = m.get("yes_bid_dollars")
            ask = m.get("yes_ask_dollars")
            last = m.get("last_price_dollars")
            try:
                if bid is not None and ask is not None and float(ask) > 0:
                    p_yes = 0.5 * (float(bid) + float(ask))
                elif last is not None:
                    p_yes = float(last)
                else:
                    continue
            except Exception:
                continue
            if not (0.0 <= p_yes <= 1.0):
                continue
            vol = float(m.get("volume_24h_fp") or m.get("volume_24h") or 0.0)
            ticker = str(m.get("ticker") or "")
            matches.append(
                MarketPriorMatch(
                    platform="Kalshi",
                    title=combined,
                    probability=round(p_yes, 4),
                    similarity=round(sim, 3),
                    volume_24h=vol,
                    url=f"https://kalshi.com/markets/{ticker}" if ticker else "https://kalshi.com",
                )
            )
    return matches


def fetch_google_news_rss(query: str, max_items: int = 6, timeout_s: float = 10.0) -> list[str]:
    if not query.strip():
        return []
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EuroStudyForecaster/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            xml_bytes = r.read()
        root = ET.fromstring(xml_bytes)
        out: list[str] = []
        for item in root.findall("./channel/item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                out.append(f"{title} ({pub})" if pub else title)
        return out
    except Exception:
        return []


def gather_research(question_title: str, enable_live: bool = True) -> ResearchContext:
    keywords = extract_keywords(question_title)
    if not enable_live:
        return ResearchContext(keywords=keywords, news_headlines=[], market_matches=[])

    query = " ".join(keywords[:5]) or question_title[:80]
    headlines = fetch_google_news_rss(query)
    pm = fetch_polymarket_matches(question_title)
    km = fetch_kalshi_matches(question_title)
    combined = sorted(pm + km, key=lambda x: (x.similarity, math.log1p(x.volume_24h)), reverse=True)
    return ResearchContext(keywords=keywords, news_headlines=headlines, market_matches=combined[:5])
