"""Hard spending cap for LLM calls (docs/protocol.md §7.3).

Before a call: spent + reserved + worst_case(call) must stay <= CAP, or the
call is refused. After the call: the reservation is replaced by the actual
cost reported by OpenRouter, appended to an on-disk ledger (so the cap holds
across runs, not just within one process).
"""

import json
import threading
import time
from pathlib import Path

CAP_USD = 4.00


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, cap: float = CAP_USD):
        self.path, self.cap = Path(path), cap
        self._lock = threading.Lock()
        self._reserved = 0.0
        self.spent = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.spent += json.loads(line)["cost_usd"]

    def reserve(self, worst_case: float) -> float:
        with self._lock:
            if self.spent + self._reserved + worst_case > self.cap:
                raise BudgetExceeded(f"spent ${self.spent:.4f} + reserved ${self._reserved:.4f} + "
                                     f"worst case ${worst_case:.4f} would exceed the ${self.cap:.2f} cap")
            self._reserved += worst_case
            return worst_case

    def settle(self, reservation: float, cost: float, meta: dict) -> None:
        with self._lock:
            self._reserved -= reservation
            self.spent += cost
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps({"ts": int(time.time()), "cost_usd": cost, **meta}, sort_keys=True) + "\n")

    def release(self, reservation: float) -> None:
        with self._lock:
            self._reserved -= reservation
