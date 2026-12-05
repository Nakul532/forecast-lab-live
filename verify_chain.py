"""Verify the live forecast hash chain. Standard library only.

    python verify_chain.py [live_dir]

Checks every day file against its hash in live/chain.txt and every prev_hash
link. If OpenTimestamps proofs (*.ots) are present, verify them separately with
`ots verify live/YYYY-MM-DD.json.ots` (pip install opentimestamps-client).
"""

import sys
from pathlib import Path

from forecastlab.live.chain import read_chain, verify

if __name__ == "__main__":
    live = Path(sys.argv[1] if len(sys.argv) > 1 else "live")
    problems = verify(live)
    n = len(read_chain(live))
    if problems:
        print(f"CHAIN BROKEN ({n} entries):")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"Chain intact: {n} day files, every hash and link matches.")
