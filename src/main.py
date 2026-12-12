"""CLI runner for the EuroStudy FutureEval Metaculus Forecasting Bot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from forecaster import generate_forecast
from metaculus_client import (
    TOURNAMENT_BOT_TESTING,
    TOURNAMENT_FALL_FUTUREEVAL_2026,
    TOURNAMENT_MARKET_PULSE_Q4,
    TOURNAMENT_MINIBENCH,
    MetaculusClient,
)
from research import gather_research


STATE_FILE = Path(__file__).resolve().parent.parent / "state" / "forecasted_ids.json"


def _load_forecasted() -> set[int]:
    if not STATE_FILE.exists():
        return set()
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return {int(x) for x in data.get("question_ids", [])}
    except Exception:
        return set()


def _save_forecasted(qids: set[int]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"question_ids": sorted(qids)}, indent=2) + "\n",
        encoding="utf-8",
    )


def run_bot(
    mode: str,
    publish: bool = False,
    max_questions: int = 10,
    live_research: bool = True,
) -> dict[str, Any]:
    has_llm_key = bool(os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"))
    if publish and mode in ("tournament", "market_pulse") and not has_llm_key:
        return {
            "mode": mode,
            "publish": False,
            "processed": 0,
            "skipped_reason": "OPENROUTER_API_KEY/OPENAI_API_KEY unset; refusing to lock in fallback tournament forecasts.",
            "results": [],
        }

    client = MetaculusClient()
    if mode == "tournament":
        targets = [TOURNAMENT_FALL_FUTUREEVAL_2026, TOURNAMENT_MINIBENCH]
        allow_resubmit = False
    elif mode == "market_pulse":
        targets = [TOURNAMENT_MARKET_PULSE_Q4]
        allow_resubmit = True
    elif mode == "test_questions":
        targets = [TOURNAMENT_BOT_TESTING]
        allow_resubmit = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    seen_qids = _load_forecasted()
    results: list[dict[str, Any]] = []
    processed = 0

    for slug in targets:
        posts = client.list_posts(slug, statuses="open", limit=20)
        for p in posts:
            if processed >= max_questions:
                break
            if p.get("notebook") and not p.get("question") and not p.get("group_of_questions"):
                continue
            detail = client.get_post(int(p["id"]))
            for q in client.extract_forecastable_questions(detail, tournament_slug=slug):
                if q.status != "open":
                    continue
                if not allow_resubmit and (q.already_forecasted or q.question_id in seen_qids):
                    continue
                research = gather_research(q.title, enable_live=live_research)
                decision = generate_forecast(q, research)
                published_ok = False
                if publish:
                    client.post_forecast(q.question_id, decision.payload)
                    client.post_comment(q.post_id, decision.comment, is_private=True, included_forecast=True)
                    seen_qids.add(q.question_id)
                    published_ok = True

                results.append(
                    {
                        "tournament": slug,
                        "post_id": q.post_id,
                        "question_id": q.question_id,
                        "qtype": q.qtype,
                        "title": q.title,
                        "used_llm": decision.used_llm,
                        "published": published_ok,
                        "summary": decision.summary_value,
                        "market_matches": len(research.market_matches),
                        "news_count": len(research.news_headlines),
                    }
                )
                processed += 1
                if processed >= max_questions:
                    break

    if publish:
        _save_forecasted(seen_qids)

    return {"mode": mode, "publish": publish, "processed": processed, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="EuroStudy FutureEval Metaculus Bot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "market_pulse", "test_questions"],
        default="test_questions",
    )
    parser.add_argument("--publish", action="store_true", help="Publish forecasts & comments to Metaculus API")
    parser.add_argument("--max-questions", type=int, default=8)
    parser.add_argument("--no-research", action="store_true")
    args = parser.parse_args()

    out = run_bot(
        mode=args.mode,
        publish=args.publish,
        max_questions=args.max_questions,
        live_research=not args.no_research,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
