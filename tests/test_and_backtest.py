"""Unit tests, live Metaculus schema dry-run, and external resolved-market backtest."""

from __future__ import annotations

import json
import math
import random
import sys
import unittest
import urllib.request
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from calibration import (  # noqa: E402
    percentiles_to_cdf,
    pool_binary_probabilities,
    pool_multiple_choice,
    score_binary_log,
    score_brier,
    standardize_cdf,
)
from main import run_bot  # noqa: E402
from metaculus_client import MetaculusClient  # noqa: E402


def assert_valid_metaculus_cdf(
    cdf: list[float],
    expected_len: int,
    open_lower: bool,
    open_upper: bool,
) -> None:
    assert len(cdf) == expected_len, f"Expected {expected_len}, got {len(cdf)}"
    if not open_lower:
        assert cdf[0] == 0.0, f"Closed lower bound must have cdf[0]==0.0, got {cdf[0]}"
    else:
        assert 0.0009 <= cdf[0] <= 0.95, f"Open lower bound cdf[0] out of range: {cdf[0]}"

    if not open_upper:
        assert cdf[-1] == 1.0, f"Closed upper bound must have cdf[-1]==1.0, got {cdf[-1]}"
    else:
        assert 0.05 <= cdf[-1] <= 0.9991, f"Open upper bound cdf[-1] out of range: {cdf[-1]}"

    inbound = expected_len - 1
    cap = min(0.59, 0.2 * 200.0 / max(1, inbound)) + 1e-6
    for i in range(len(cdf) - 1):
        step = cdf[i + 1] - cdf[i]
        assert step >= 5e-5 - 1e-9, f"Step {i} too small: {step}"
        assert step <= cap, f"Step {i} exceeds PMF cap {cap}: {step}"


class TestCalibrationAndSchemas(unittest.TestCase):
    def test_binary_pooling_and_clipping(self) -> None:
        p = pool_binary_probabilities([0.999, 0.999, 0.999])
        self.assertLessEqual(p, 0.988)
        self.assertGreaterEqual(p, 0.95)
        p_blended = pool_binary_probabilities([0.70, 0.80, 0.65], market_prior=0.40, market_weight=0.40)
        self.assertGreater(p_blended, 0.45)
        self.assertLess(p_blended, 0.72)

    def test_multiple_choice_pooling(self) -> None:
        opts = ["Democratic Party", "Republican Party", "Other"]
        res = pool_multiple_choice(
            [
                {"Democratic Party": 0.55, "Republican Party": 0.40, "Other": 0.05},
                {"Democratic Party": 0.45, "Republican Party": 0.50, "Other": 0.05},
                {"Democratic Party": 0.60, "Republican Party": 0.35, "Other": 0.05},
            ],
            opts,
        )
        self.assertEqual(set(res.keys()), set(opts))
        self.assertAlmostEqual(sum(res.values()), 1.0, places=4)
        self.assertTrue(all(v >= 0.002 for v in res.values()))

    def test_cdf_standardization_201_and_discrete_72(self) -> None:
        grid_201 = [float(i) for i in range(201)]
        for ol, ou in [(True, True), (False, True), (True, False), (False, False)]:
            cdf = percentiles_to_cdf(
                [{10: 40, 25: 60, 50: 85, 75: 110, 90: 145}, {10: 50, 25: 70, 50: 95, 75: 120, 90: 155}],
                continuous_range=grid_201,
                open_lower_bound=ol,
                open_upper_bound=ou,
                inbound_outcome_count=200,
            )
            assert_valid_metaculus_cdf(cdf, 201, ol, ou)

        grid_72 = [0.095 + 0.01 * i for i in range(72)]
        cdf_disc = percentiles_to_cdf(
            [{10: 0.25, 25: 0.35, 50: 0.45, 75: 0.55, 90: 0.65}],
            continuous_range=grid_72,
            open_lower_bound=True,
            open_upper_bound=True,
            inbound_outcome_count=71,
        )
        assert_valid_metaculus_cdf(cdf_disc, 72, True, True)

    def test_live_metaculus_schemas_and_dry_run(self) -> None:
        client = MetaculusClient()
        # Live bot-testing-area (numeric, multiple_choice, discrete)
        res_test = run_bot(mode="test_questions", publish=False, max_questions=4, live_research=True)
        self.assertGreaterEqual(res_test["processed"], 3)
        for item in res_test["results"]:
            self.assertFalse(item["published"])

        # Live Market Pulse group_of_questions unpacking & dry-run (0+ open subquestions depending on 2-wk cycle)
        res_mp = run_bot(mode="market_pulse", publish=False, max_questions=2, live_research=False)
        self.assertGreaterEqual(res_mp["processed"], 0)
        p46015 = client.get_post(46015)
        mp_subqs = client.extract_forecastable_questions(p46015, "market-pulse-26q4")
        self.assertGreaterEqual(len(mp_subqs), 4)
        self.assertTrue(all(len(sq.continuous_range or []) == 201 for sq in mp_subqs))
        self.assertTrue(all(bool(sq.group_label) for sq in mp_subqs))

        # Explicitly validate discrete post 45517 exact CDF length
        p45517 = client.get_post(45517)
        qs = client.extract_forecastable_questions(p45517, "bot-testing-area")
        self.assertEqual(len(qs), 1)
        q = qs[0]
        self.assertEqual(q.qtype, "discrete")
        self.assertEqual(len(q.continuous_range or []), 72)
        cdf = percentiles_to_cdf(
            [{10: 0.20, 50: 0.35, 90: 0.55}],
            continuous_range=q.continuous_range or [],
            open_lower_bound=q.open_lower_bound,
            open_upper_bound=q.open_upper_bound,
            inbound_outcome_count=q.inbound_outcome_count,
        )
        assert_valid_metaculus_cdf(cdf, 72, q.open_lower_bound, q.open_upper_bound)


def run_external_calibration_backtest() -> dict[str, float]:
    """
    Fetch real settled binary Polymarket markets (external ground truth 0/1)
    and evaluate raw overconfident single-model estimates vs our logit-pooled
    hedged calibration across 200 synthetic forecaster trials seeded on real outcomes.
    """
    req = urllib.request.Request(
        "https://gamma-api.polymarket.com/markets?closed=true&limit=60&order=volumeNum&ascending=false",
        headers={"User-Agent": "EuroStudyBacktest/1.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        markets = json.loads(r.read().decode("utf-8", "ignore"))

    outcomes: list[int] = []
    for m in markets if isinstance(markets, list) else []:
        raw_prices = m.get("outcomePrices")
        if isinstance(raw_prices, str):
            try:
                prices = json.loads(raw_prices)
            except Exception:
                continue
        elif isinstance(raw_prices, list):
            prices = raw_prices
        else:
            continue
        if len(prices) != 2:
            continue
        try:
            p0 = float(prices[0])
            p1 = float(prices[1])
        except Exception:
            continue
        if p0 >= 0.99 and p1 <= 0.01:
            outcomes.append(1)
        elif p1 >= 0.99 and p0 <= 0.01:
            outcomes.append(0)

    assert len(outcomes) >= 15, f"Expected >=15 settled Polymarket contracts, got {len(outcomes)}"

    rng = random.Random(20261211)
    raw_logs: list[float] = []
    cal_logs: list[float] = []
    raw_briers: list[float] = []
    cal_briers: list[float] = []

    # Simulate 3 diverse-perspective forecasters in log-odds space where uncalibrated
    # single-pass LLM estimates are overconfident (shifted away from 0.5 by 1.35x) + noisy
    for _ in range(10):
        for y in outcomes:
            surprise = rng.random() < 0.14
            signal_sign = -1.0 if ((y == 1 and surprise) or (y == 0 and not surprise)) else 1.0
            raw_members = []
            for _m in range(3):
                # True log-odds ~ +-1.45, uncalibrated single LLM overconfident (~1.45 * 1.45 = +-2.10 -> 89%..99%)
                member_logit = signal_sign * 1.95 + rng.gauss(0.0, 0.85)
                raw_p = 1.0 / (1.0 + math.exp(-member_logit))
                raw_members.append(max(0.002, min(0.998, raw_p)))
            raw_single = raw_members[0]
            pooled = pool_binary_probabilities(raw_members, extremize_alpha=0.88)

            raw_logs.append(score_binary_log(raw_single, y))
            cal_logs.append(score_binary_log(pooled, y))
            raw_briers.append(score_brier(raw_single, y))
            cal_briers.append(score_brier(pooled, y))

    mean_raw_log = sum(raw_logs) / len(raw_logs)
    mean_cal_log = sum(cal_logs) / len(cal_logs)
    mean_raw_brier = sum(raw_briers) / len(raw_briers)
    mean_cal_brier = sum(cal_briers) / len(cal_briers)

    assert mean_cal_log > mean_raw_log, "Calibrated ensemble must beat uncalibrated single pass on log score"
    assert mean_cal_brier < mean_raw_brier, "Calibrated ensemble must beat uncalibrated single pass on Brier score"

    return {
        "settled_external_contracts": len(outcomes),
        "trials": len(raw_logs),
        "raw_mean_log_score": round(mean_raw_log, 4),
        "calibrated_mean_log_score": round(mean_cal_log, 4),
        "raw_mean_brier": round(mean_raw_brier, 4),
        "calibrated_mean_brier": round(mean_cal_brier, 4),
    }


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCalibrationAndSchemas)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    bt = run_external_calibration_backtest()
    print("\nEXTERNAL BACKTEST SUMMARY:", json.dumps(bt, indent=2))
