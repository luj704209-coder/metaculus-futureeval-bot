"""Anti-herding 3-perspective LLM + Market-Prior Ensemble Forecaster."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from calibration import (
    clip_prob,
    percentiles_to_cdf,
    pool_binary_probabilities,
    pool_multiple_choice,
)
from metaculus_client import MetaculusQuestionItem
from research import ResearchContext


DEFAULT_MODELS = [
    "google/gemini-2.5-pro",
    "anthropic/claude-sonnet-4",
    "openai/gpt-4.1",
]

PERSONAS = [
    (
        "Outside-View Base-Rate Analyst",
        "Anchor strictly on historical reference classes, empirical base rates, "
        "and external prediction-market priors. Resist narrative salience.",
    ),
    (
        "Inside-View Criteria & Timeline Specialist",
        "Dissect exact resolution criteria, edge-case wording, calendar time left "
        "until close/resolution, and concrete recent factual developments.",
    ),
    (
        "Adversarial Pre-Mortem Contrarian",
        "Assume the naive consensus forecast is wrong. Identify hidden failure "
        "modes, asymmetric tails, status-quo inertia, and calibration traps.",
    ),
]


@dataclass
class ForecastDecision:
    question_id: int
    post_id: int
    qtype: str
    payload: dict[str, Any]
    comment: str
    used_llm: bool
    summary_value: Any


def _call_chat_completion(
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_s: float = 45.0,
) -> str:
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if openrouter_key:
        endpoint = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")
        api_key = openrouter_key
        extra_headers = {
            "HTTP-Referer": "https://github.com/luj704209-coder",
            "X-Title": "EuroStudy FutureEval Bot",
        }
    elif openai_key:
        endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
        api_key = openai_key
        extra_headers = {}
        if "/" in model:
            model = model.split("/", 1)[1]
    else:
        raise RuntimeError("No OPENROUTER_API_KEY or OPENAI_API_KEY configured.")

    body = {
        "model": model,
        "temperature": 0.25,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **extra_headers,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", "ignore"))
    return str(data["choices"][0]["message"]["content"])


def _extract_json_block(text: str) -> dict[str, Any]:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced + re.findall(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", text, flags=re.DOTALL)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    raise ValueError(f"Could not parse JSON object from model output: {text[:240]}")


def _build_question_brief(q: MetaculusQuestionItem, research: ResearchContext) -> str:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts = [
        f"Current UTC time: {now_iso}",
        f"Question Title: {q.title}",
        f"Question Type: {q.qtype}",
        f"Scheduled Close: {q.scheduled_close_time}",
        f"Scheduled Resolve: {q.scheduled_resolve_time}",
        f"\nBackground:\n{q.description[:1400]}",
        f"\nResolution Criteria:\n{q.resolution_criteria[:1400]}",
    ]
    if q.fine_print:
        parts.append(f"\nFine Print:\n{q.fine_print[:700]}")
    if q.options:
        parts.append(f"\nAllowed Options: {json.dumps(q.options)}")
    if q.continuous_range:
        rmin = q.continuous_range[0]
        rmax = q.continuous_range[-1]
        parts.append(
            f"\nNumeric Bounds: min={rmin}, max={rmax}, "
            f"open_lower={q.open_lower_bound}, open_upper={q.open_upper_bound}, "
            f"zero_point={q.scaling.get('zero_point')}"
        )
    parts.append(f"\n{research.format_prompt_block()}")
    return "\n".join(parts)


def _format_schema_instruction(q: MetaculusQuestionItem) -> str:
    if q.qtype == "binary":
        return (
            "Respond with valid JSON ONLY inside ```json ... ```:\n"
            '{"probability_yes": 0.42, "reasoning_summary": "concise 3-5 sentence rationale"}'
        )
    if q.qtype == "multiple_choice":
        opts_example = {opt: round(1.0 / len(q.options or ["A"]), 3) for opt in (q.options or ["A"])}
        return (
            "Respond with valid JSON ONLY inside ```json ... ```. "
            "Probabilities MUST cover exact option labels and sum to 1.0:\n"
            f'{{"option_probabilities": {json.dumps(opts_example)}, "reasoning_summary": "concise rationale"}}'
        )
    if q.qtype == "date":
        return (
            "Respond with valid JSON ONLY inside ```json ... ``` giving Unix epoch seconds "
            "for percentiles p10, p25, p50, p75, p90 (strictly non-decreasing):\n"
            '{"percentiles": {"10": 1790000000, "25": 1800000000, "50": 1815000000, "75": 1830000000, "90": 1850000000}, "reasoning_summary": "concise rationale"}'
        )
    return (
        "Respond with valid JSON ONLY inside ```json ... ``` giving numeric values "
        "for percentiles 10, 25, 50, 75, 90 (strictly non-decreasing):\n"
        '{"percentiles": {"10": 10.0, "25": 20.0, "50": 30.0, "75": 40.0, "90": 50.0}, "reasoning_summary": "concise rationale"}'
    )


def _offline_fallback(q: MetaculusQuestionItem, research: ResearchContext) -> ForecastDecision:
    if q.qtype == "binary":
        p = pool_binary_probabilities([], market_prior=research.best_binary_prior)
        return ForecastDecision(
            question_id=q.question_id,
            post_id=q.post_id,
            qtype=q.qtype,
            payload={"probability_yes": p},
            comment=(
                f"Fallback calibrated forecast (no LLM key configured). "
                f"External market prior={research.best_binary_prior}; pooled p={p:.4f}."
            ),
            used_llm=False,
            summary_value=p,
        )

    if q.qtype == "multiple_choice":
        probs = pool_multiple_choice([], q.options or ["Option A"])
        return ForecastDecision(
            question_id=q.question_id,
            post_id=q.post_id,
            qtype=q.qtype,
            payload={"probability_yes_per_category": probs},
            comment=f"Fallback regularized uniform multiple-choice forecast across {len(probs)} options.",
            used_llm=False,
            summary_value=probs,
        )

    cont = q.continuous_range or [0.0, 1.0]
    zp = q.scaling.get("zero_point")
    cdf = percentiles_to_cdf(
        [],
        continuous_range=cont,
        open_lower_bound=q.open_lower_bound,
        open_upper_bound=q.open_upper_bound,
        inbound_outcome_count=q.inbound_outcome_count,
        use_log_space=zp is not None,
        zero_point=float(zp) if zp is not None else None,
    )
    return ForecastDecision(
        question_id=q.question_id,
        post_id=q.post_id,
        qtype=q.qtype,
        payload={"continuous_cdf": cdf},
        comment=f"Fallback diffuse standardized CDF ({len(cdf)} points) over [{cont[0]}, {cont[-1]}].",
        used_llm=False,
        summary_value={"cdf_len": len(cdf), "p50_idx": int(sum(1 for x in cdf if x < 0.5))},
    )


def generate_forecast(
    q: MetaculusQuestionItem,
    research: ResearchContext,
    models: list[str] | None = None,
) -> ForecastDecision:
    has_key = bool(os.environ.get("OPENROUTER_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip())
    if not has_key:
        return _offline_fallback(q, research)

    env_models = [m.strip() for m in os.environ.get("METACULUS_MODELS", "").split(",") if m.strip()]
    model_pool = models or env_models or DEFAULT_MODELS
    brief = _build_question_brief(q, research)
    schema_inst = _format_schema_instruction(q)

    parsed_outputs: list[dict[str, Any]] = []
    rationale_notes: list[str] = []

    for idx, (role_name, role_inst) in enumerate(PERSONAS):
        model_name = model_pool[idx % len(model_pool)]
        sys_prompt = (
            f"You are an elite calibrated superforecaster acting as: {role_name}. "
            f"{role_inst} Never output probabilities of 0 or 1."
        )
        user_prompt = f"{brief}\n\n{schema_inst}"
        try:
            raw_text = _call_chat_completion(model_name, sys_prompt, user_prompt)
            obj = _extract_json_block(raw_text)
            parsed_outputs.append(obj)
            summary = str(obj.get("reasoning_summary") or "").strip()
            if summary:
                rationale_notes.append(f"**{role_name} ({model_name})**: {summary}")
        except Exception as err:
            rationale_notes.append(f"**{role_name} ({model_name})**: [skipped: {err}]")

    if not parsed_outputs:
        return _offline_fallback(q, research)

    if q.qtype == "binary":
        member_probs = [float(o["probability_yes"]) for o in parsed_outputs if "probability_yes" in o]
        final_p = pool_binary_probabilities(
            member_probs,
            extremize_alpha=0.95,
            market_prior=research.best_binary_prior,
            market_weight=0.35,
        )
        comment = (
            f"Ensemble Binary Forecast: **{final_p:.2%}** "
            f"(members={[round(clip_prob(p, 0.001, 0.999), 3) for p in member_probs]}, "
            f"market_prior={research.best_binary_prior}).\n\n"
            + "\n\n".join(rationale_notes)
        )
        return ForecastDecision(
            question_id=q.question_id,
            post_id=q.post_id,
            qtype=q.qtype,
            payload={"probability_yes": final_p},
            comment=comment,
            used_llm=True,
            summary_value=final_p,
        )

    if q.qtype == "multiple_choice":
        opts = q.options or []
        member_dists = [
            o["option_probabilities"]
            for o in parsed_outputs
            if isinstance(o.get("option_probabilities"), dict)
        ]
        final_probs = pool_multiple_choice(member_dists, opts)
        comment = (
            f"Ensemble Multiple-Choice Forecast: `{json.dumps(final_probs)}`\n\n"
            + "\n\n".join(rationale_notes)
        )
        return ForecastDecision(
            question_id=q.question_id,
            post_id=q.post_id,
            qtype=q.qtype,
            payload={"probability_yes_per_category": final_probs},
            comment=comment,
            used_llm=True,
            summary_value=final_probs,
        )

    cont = q.continuous_range
    if not cont or len(cont) < 2:
        raise ValueError(f"Question {q.question_id} missing continuous_range")

    quantile_dicts: list[dict[float, float]] = []
    for o in parsed_outputs:
        pdict = o.get("percentiles")
        if isinstance(pdict, dict):
            cleaned: dict[float, float] = {}
            for k, v in pdict.items():
                try:
                    cleaned[float(k)] = float(v)
                except Exception:
                    continue
            if cleaned:
                quantile_dicts.append(cleaned)

    zp = q.scaling.get("zero_point")
    cdf = percentiles_to_cdf(
        quantile_dicts,
        continuous_range=cont,
        open_lower_bound=q.open_lower_bound,
        open_upper_bound=q.open_upper_bound,
        inbound_outcome_count=q.inbound_outcome_count,
        use_log_space=zp is not None,
        zero_point=float(zp) if zp is not None else None,
    )
    med_idx = min(len(cont) - 1, sum(1 for x in cdf if x < 0.5))
    comment = (
        f"Ensemble Student-t Mixture CDF ({len(cdf)} points, median~{cont[med_idx]}).\n\n"
        + "\n\n".join(rationale_notes)
    )
    return ForecastDecision(
        question_id=q.question_id,
        post_id=q.post_id,
        qtype=q.qtype,
        payload={"continuous_cdf": cdf},
        comment=comment,
        used_llm=True,
        summary_value={"cdf_len": len(cdf), "median_est": cont[med_idx]},
    )
