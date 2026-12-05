# Forecast Lab: live track record

> **Manifold is play money (mana).** Beating a play-money market is easier than beating a real-money one, so any edge shown here is an upper bound.

Every day at 06:00 UTC, a GitHub Action asks an AI forecaster (`openai/gpt-oss-120b` on Groq) for probabilities on 10 open [Manifold](https://manifold.markets) binary markets. It commits them here **before the markets resolve**. A second job scores them after they resolve.

The forecaster is frozen exactly as it was tested in the backtest. Nothing is tuned on live results.

## What the backtest found

Stage 3 was a locked test on 300 resolved markets:

- **Pool vs market price:** the pool scored a Brier of 0.1756 against the market's 0.1766. The 95% interval for the difference, [−0.0116, +0.0096], includes 0, so **the pool does not beat the market**. It is better calibrated (ECE 0.029 vs 0.065).
- **AI alone, without the price:** it scores about the same as the category base rate.
- **Evidence:** Wikipedia as of the forecast time, plus NOAA data for weather. No news source was available.

This live record tests the same forecaster on markets whose outcomes nobody knew when it forecast.

## The forecaster (frozen)

- **Prompt:** prompt v2 states the forecast date, and the model never sees the market price ("market-blind").
- **Evidence:** the Wikipedia lead section from the latest revision before the forecast time, cited by permanent revision link. NOAA hurricane and tornado data where relevant. No news.
- **Samples:** 5 per market, averaged. The model abstains when 3 or more of the 5 samples abstain.
- **Primary forecast:** a pool computed at scoring time, 0.38 × AI + 0.62 × market price in logits. Where the AI abstains, the pool is the market price alone.
- **Market selection:** binary mana markets in economics, finance, weather, entertainment, science and tech, with 10+ traders and closing in 7–90 days. Politics and sensitive topics are excluded. No market is forecast twice. Selection is seeded by the date, so it can be reproduced.

## What is published, and what is not

Manifold's data terms are not yet clear to us, so we've asked Manifold for permission. Until they reply:

- **Published:** market IDs and links, our probabilities, our timestamps, permanent links to the Wikipedia revisions used, hashes of the exact inputs and rationales, and **aggregate** scores.
- **Not published:** Manifold prices, question text and per-market outcomes. The pool is not published per market either, because the market price can be worked out from the pool and the AI probability. It is recomputed at scoring time from Manifold's public bet history.
- **When scores appear:** aggregate scores are withheld until 10 markets have resolved, and the pool-vs-market interval until 20.

## Files

| File | What |
|---|---|
| `live/YYYY-MM-DD.json` | One day's forecasts, in canonical JSON |
| `live/chain.txt` | `DATE SHA256` for every day file, in order |
| `live/YYYY-MM-DD.json.ots` | OpenTimestamps proof anchoring that file's hash in Bitcoin |
| `live/track_record.json` | Aggregate scores, recomputed daily |

## Checking that nothing was changed after the fact

Each day file contains the SHA-256 of the previous day's file (`prev_hash`). Editing any past file breaks its hash and every later link.

```bash
python verify_chain.py live
```

The checker uses only the Python standard library. Git history and GitHub's push times show when each file appeared. The OpenTimestamps proof shows independently that the file's hash existed by a given Bitcoin block:

```bash
pip install opentimestamps-client
ots verify live/2026-12-06.json.ots
```

A proof needs a few hours after stamping to be confirmed in Bitcoin. The daily resolution job upgrades pending proofs.

## Reproducing the scores

```bash
python -m forecastlab.live.resolve --live-dir live
```

It reads the day files and Manifold's public API. At each forecast time, it rebuilds the market price from bets placed strictly before that time.

## Attribution

- **Market data:** [Manifold](https://manifold.markets) (public API, play money).
- **Background text:** Wikipedia, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The text is not republished here; each forecast links the exact revisions the model saw.
- **Weather data:** NOAA (public domain).
