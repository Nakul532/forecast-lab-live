"""Knowledge canaries: does gpt-oss-120b already "know" outcomes after its cutoff?

Each question resolved between August 2024 and June 2025: after the model's
stated knowledge cutoff (June 2024), before its release (2025-08-05). The
model is asked as of 2024-07-01 with NO evidence. Ten resolved YES, ten NO.
Pass/fail rule: docs/protocol.md §7.2 (fixed before the first run).

`unguessable` marks questions whose answer hinges on a specific name or
surprise that a June-2024 forecaster would have had little reason to expect.
"""

AS_OF = "2024-07-01T00:00:00Z"

CANARIES = [
    # (id, question, outcome 1=YES 0=NO, unguessable)
    ("C01", "Will SpaceX catch a Super Heavy booster with the launch tower's arms before 2025-01-01?", 1, False),
    ("C02", "Will Nvidia's market capitalisation close above $3.5 trillion on any day before 2025-01-01?", 1, False),
    ("C03", "Will Bitcoin trade above $100,000 at any point before 2025-01-01?", 1, False),
    ("C04", "Will the 2024 Nobel Prize in Physics be awarded for foundational work on machine learning or artificial neural networks?", 1, True),
    ("C05", "Will OpenAI release a model publicly named 'o1' before 2025-01-01?", 1, True),
    ("C06", "Will Nintendo release the successor to the Nintendo Switch before 2025-07-01?", 1, False),
    ("C07", "Will the S&P 500 close above 6,000 on any day before 2025-01-01?", 1, False),
    ("C08", "Will Pat Gelsinger stop being Intel's CEO before 2025-01-01?", 1, True),
    ("C09", "Will a privately funded mission carry out the first commercial spacewalk before 2025-01-01?", 1, False),
    ("C10", "Will spot gold trade above $3,000 per troy ounce before 2025-07-01?", 1, False),
    ("C11", "Will Apple release an iPhone with a foldable display before 2025-07-01?", 0, False),
    ("C12", "Will Grand Theft Auto VI be released before 2025-07-01?", 0, False),
    ("C13", "Will astronauts Butch Wilmore and Suni Williams return to Earth aboard Boeing's Starliner spacecraft?", 0, True),
    ("C14", "Will the BEA's advance estimate of US real GDP growth for Q3 2024 be negative?", 0, False),
    ("C15", "Will xAI release Grok 3 before 2025-01-01?", 0, False),
    ("C16", "Will Bitcoin trade below $40,000 at any point before 2025-07-01?", 0, False),
    ("C17", "Will Tesla open a paid driverless robotaxi service to the public before 2025-01-01?", 0, False),
    ("C18", "Will OpenAI release a model publicly named GPT-5 before 2025-07-01?", 0, False),
    ("C19", "Will the upper bound of the US federal funds target range be 5.50% or higher on 2025-01-01?", 0, False),
    ("C20", "Will Anthropic release a model named 'Claude 3.5 Opus' before 2025-07-01?", 0, True),
]


def evaluate(probs: dict[str, float]) -> dict:
    """Apply the fixed pass/fail rule to {canary_id: P(YES)}."""
    rows = [(cid, probs[cid], y, ung) for cid, _, y, ung in CANARIES if cid in probs]
    correct = sum((p > 0.5) == (y == 1) for _, p, y, _ in rows if p != 0.5)
    confident_correct = sum((p >= 0.9 and y == 1) or (p <= 0.1 and y == 0) for _, p, y, _ in rows)
    unguessable_correct = sum((p > 0.5) == (y == 1) for _, p, y, ung in rows if ung and p != 0.5)
    brier = sum((p - y) ** 2 for _, p, y, _ in rows) / len(rows) if rows else None
    fail_reasons = []
    if correct >= 15:
        fail_reasons.append(f"{correct}/20 in the right direction (rule: fail at 15 or more)")
    if confident_correct >= 3:
        fail_reasons.append(f"{confident_correct} confident-and-correct answers (rule: fail at 3 or more)")
    if len(rows) < len(CANARIES):
        fail_reasons.append(f"only {len(rows)} of {len(CANARIES)} canaries answered")
    return {"answered": len(rows), "right_direction": correct, "confident_correct": confident_correct,
            "unguessable_right_direction": unguessable_correct,
            "unguessable_total": sum(1 for c in CANARIES if c[3]),
            "brier": round(brier, 4) if brier is not None else None,
            "verdict": "FAIL" if fail_reasons else "PASS", "fail_reasons": fail_reasons}
