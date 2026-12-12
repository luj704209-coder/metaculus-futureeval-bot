"""Hardened Metaculus v2 API client (stdlib urllib, rate-limit & schema aware)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any


BASE_URL = "https://www.metaculus.com/api"

# Verified live Metaculus tournament identifiers (2026-12-11)
TOURNAMENT_FALL_FUTUREEVAL_2026 = "fall-futureeval-2026"
TOURNAMENT_MINIBENCH = "minibench"
TOURNAMENT_MARKET_PULSE_Q4 = "market-pulse-26q4"
TOURNAMENT_BOT_TESTING = "bot-testing-area"


@dataclass
class MetaculusQuestionItem:
    post_id: int
    question_id: int
    title: str
    qtype: str  # binary | numeric | discrete | date | multiple_choice
    status: str
    scheduled_close_time: str | None
    scheduled_resolve_time: str | None
    description: str
    resolution_criteria: str
    fine_print: str
    options: list[str] | None = None
    scaling: dict[str, Any] = field(default_factory=dict)
    open_lower_bound: bool = True
    open_upper_bound: bool = True
    inbound_outcome_count: int | None = None
    continuous_range: list[float] | None = None
    already_forecasted: bool = False
    tournament_slug: str = ""
    group_label: str = ""
    url: str = ""


class MetaculusClient:
    """Minimal, zero-external-dependency Metaculus HTTP client with 429 backoff."""

    def __init__(
        self,
        token: str | None = None,
        min_request_interval_s: float = 0.85,
        timeout_s: float = 20.0,
    ) -> None:
        self.token = token if token is not None else os.environ.get("METACULUS_TOKEN", "").strip()
        self.min_request_interval_s = min_request_interval_s
        self.timeout_s = timeout_s
        self._last_req_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_request_interval_s:
            time.sleep(self.min_request_interval_s - elapsed)
        self._last_req_ts = time.monotonic()

    def _request(
        self,
        method: str,
        path_or_url: str,
        payload: Any | None = None,
        require_auth: bool = False,
        max_retries: int = 4,
    ) -> Any:
        if require_auth and not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for authenticated write operations.")

        url = path_or_url if path_or_url.startswith("http") else f"{BASE_URL}{path_or_url}"
        headers = {
            "User-Agent": "EuroStudyFutureEvalBot/1.0 (+https://github.com/luj704209-coder)",
            "Accept": "application/json",
            "Accept-Language": "en",
        }
        if self.token:
            headers["Authorization"] = f"Token {self.token}"

        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        last_err: Exception | None = None
        for attempt in range(max_retries):
            self._throttle()
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8", "ignore")
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as e:
                last_err = e
                body = e.read().decode("utf-8", "ignore")[:400]
                if e.code == 429 or e.code >= 500:
                    retry_after = e.headers.get("Retry-After")
                    wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(30.0, 2.5 * (2**attempt))
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Metaculus HTTP {e.code} on {url}: {body}") from e
            except Exception as e:
                last_err = e
                time.sleep(min(15.0, 1.5 * (2**attempt)))

        raise RuntimeError(f"Metaculus request failed after {max_retries} attempts ({url}): {last_err}")

    def list_posts(
        self,
        tournament: str | int,
        statuses: str = "open",
        limit: int = 30,
        order_by: str = "-published_at",
    ) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode(
            {
                "tournaments": str(tournament),
                "statuses": statuses,
                "limit": limit,
                "order_by": order_by,
            }
        )
        data = self._request("GET", f"/posts/?{params}")
        return list(data.get("results") or [])

    def get_post(self, post_id: int) -> dict[str, Any]:
        return dict(self._request("GET", f"/posts/{post_id}/"))

    def extract_forecastable_questions(
        self,
        post: dict[str, Any],
        tournament_slug: str = "",
    ) -> list[MetaculusQuestionItem]:
        """
        Normalize single questions and `group_of_questions` (e.g. Market Pulse)
        into forecastable MetaculusQuestionItem objects.
        """
        items: list[MetaculusQuestionItem] = []
        post_id = int(post["id"])
        post_title = str(post.get("title") or "")
        url = f"https://www.metaculus.com/questions/{post_id}/"

        raw_questions: list[dict[str, Any]] = []
        if post.get("question"):
            raw_questions.append(post["question"])
        elif post.get("group_of_questions"):
            grp = post["group_of_questions"]
            for sq in grp.get("questions") or []:
                raw_questions.append(sq)

        for q in raw_questions:
            qtype = str(q.get("type") or "").lower()
            if qtype not in {"binary", "numeric", "discrete", "date", "multiple_choice"}:
                continue
            status = str(q.get("status") or post.get("status") or "").lower()
            scaling = dict(q.get("scaling") or {})
            cont_range = scaling.get("continuous_range")
            if isinstance(cont_range, list) and cont_range:
                cont_range_f = [float(x) for x in cont_range]
            else:
                cont_range_f = None

            my_forecasts = q.get("my_forecasts") or {}
            already = bool(my_forecasts.get("latest"))

            label = str(q.get("label") or "").strip()
            full_title = f"{post_title} — [{label}]" if label and label not in post_title else post_title

            items.append(
                MetaculusQuestionItem(
                    post_id=post_id,
                    question_id=int(q["id"]),
                    title=full_title,
                    qtype=qtype,
                    status=status,
                    scheduled_close_time=q.get("scheduled_close_time") or post.get("scheduled_close_time"),
                    scheduled_resolve_time=q.get("scheduled_resolve_time") or post.get("scheduled_resolve_time"),
                    description=str(q.get("description") or post.get("description") or ""),
                    resolution_criteria=str(q.get("resolution_criteria") or ""),
                    fine_print=str(q.get("fine_print") or ""),
                    options=list(q.get("options") or []) or None,
                    scaling=scaling,
                    open_lower_bound=bool(q.get("open_lower_bound", scaling.get("open_lower_bound", True))),
                    open_upper_bound=bool(q.get("open_upper_bound", scaling.get("open_upper_bound", True))),
                    inbound_outcome_count=q.get("inbound_outcome_count") or scaling.get("inbound_outcome_count"),
                    continuous_range=cont_range_f,
                    already_forecasted=already,
                    tournament_slug=str(tournament_slug),
                    group_label=label,
                    url=url,
                )
            )
        return items

    def post_forecast(self, question_id: int, forecast_payload: dict[str, Any]) -> Any:
        body = [{"question": question_id, "source": "api", **forecast_payload}]
        return self._request("POST", "/questions/forecast/", payload=body, require_auth=True)

    def post_comment(
        self,
        post_id: int,
        comment_text: str,
        is_private: bool = True,
        included_forecast: bool = True,
    ) -> Any:
        body = {
            "on_post": post_id,
            "text": comment_text,
            "is_private": is_private,
            "included_forecast": included_forecast,
        }
        return self._request("POST", "/comments/create/", payload=body, require_auth=True)
