"""Hash chain for the live forecast files. Standard library only, so anyone can verify.

Each day's file live/YYYY-MM-DD.json is canonical JSON and contains the SHA-256
of the previous day's file ("prev_hash"). live/chain.txt lists "DATE SHA256",
one line per day, in order. Changing any past file breaks its hash and every
later prev_hash link. GitHub's push time shows when each file existed; the
OpenTimestamps proof (live/YYYY-MM-DD.json.ots), where present, anchors the
hash in Bitcoin independently of git.
"""

import hashlib
import json
from pathlib import Path

GENESIS = "0" * 64


def canonical(obj: dict) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode()


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_chain(live_dir: Path) -> list[tuple[str, str]]:
    path = Path(live_dir) / "chain.txt"
    if not path.exists():
        return []
    return [tuple(line.split()) for line in path.read_text().splitlines() if line.strip()]


def last_hash(live_dir: Path) -> str:
    chain = read_chain(live_dir)
    return chain[-1][1] if chain else GENESIS


def write_day(live_dir: Path, date: str, payload: dict) -> str:
    live_dir = Path(live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    path = live_dir / f"{date}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists; one file per day")
    if any(d >= date for d, _ in read_chain(live_dir)):
        raise ValueError(f"chain already has an entry on or after {date}")
    data = canonical({**payload, "date": date, "prev_hash": last_hash(live_dir)})
    path.write_bytes(data)
    h = sha256(data)
    with open(live_dir / "chain.txt", "a") as f:
        f.write(f"{date} {h}\n")
    return h


def verify(live_dir: Path) -> list[str]:
    """Returns a list of problems; empty means the chain is intact."""
    live_dir = Path(live_dir)
    problems, prev = [], GENESIS
    chain = read_chain(live_dir)
    for date, h in chain:
        path = live_dir / f"{date}.json"
        if not path.exists():
            problems.append(f"{date}: file missing")
            prev = h
            continue
        data = path.read_bytes()
        if sha256(data) != h:
            problems.append(f"{date}: hash mismatch (file changed after it was chained)")
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            problems.append(f"{date}: not valid JSON")
            prev = h
            continue
        if obj.get("prev_hash") != prev:
            problems.append(f"{date}: prev_hash does not match the previous entry")
        if obj.get("date") != date:
            problems.append(f"{date}: date field says {obj.get('date')}")
        prev = h
    listed = {d for d, _ in chain}
    for p in sorted(live_dir.glob("????-??-??.json")):
        if p.stem not in listed:
            problems.append(f"{p.stem}: file not in chain.txt")
    return problems
