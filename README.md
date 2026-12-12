# EuroStudy FutureEval Metaculus Bot (`projects/metaculus-bot`)

Autonomous, zero-dependency-bloat forecasting bot targeting:
- **FutureEval Seasonal `$50k` Bot Tournament** (`fall-futureeval-2026` / `spring-futureeval-2027` starting Jan 2027)
- **Bi-Weekly `$1k` MiniBench** (`minibench`)
- **Quarterly `$7k` Market Pulse** (`market-pulse-26q4`)

## Architecture
1. **Anti-Herding 3-Perspective Ensemble (`src/forecaster.py`)**:
   - Outside-View Base-Rate Analyst
   - Inside-View Resolution Criteria & Timeline Specialist
   - Adversarial Pre-Mortem Contrarian
2. **Live External Crowd & News Grounding (`src/research.py`)**:
   - Zero-key live lookups against **Polymarket Gamma API**, **Kalshi Public Trade API**, and **Google News RSS**.
3. **Spot-Peer Calibration & Exact CDF Standardization (`src/calibration.py`)**:
   - Log-odds (logit) pooling + external market-prior Bayesian blending + log-score safety clipping (`[0.012, 0.988]`).
   - Exact `scaling.continuous_range` Student-t mixture CDF supporting linear, log-scaled (`zero_point`), `discrete` (`inbound_outcome_count != 200`), `date`, and `group_of_questions`.
4. **GitHub Actions Unattended Schedule (`.github/workflows/forecast.yml`)**:
   - Runs every 20 minutes (`7,27,47 * * * *`) to catch 3-hour FutureEval & MiniBench question windows completely outside China GFW and zero-touch under US F-1.

## Setup (Consolidated Dec 13–14 Check-in)
1. Create a Metaculus bot account at `https://www.metaculus.com/accounts/settings/bots/` -> copy `METACULUS_TOKEN`.
2. Submit the 3-question FutureEval participation/free-credits form at `https://forms.gle/aQdYMq9Pisrf1v7d8` -> copy `OPENROUTER_API_KEY`.
3. Push/mirror to a dedicated GitHub repo, add `METACULUS_TOKEN` and `OPENROUTER_API_KEY` to Repository Secrets, and enable Actions.

## Local Verification
```bash
python tests/test_and_backtest.py
python src/main.py --mode test_questions --max-questions 4
```
