"""Print a short, source-linked reading list or an exact range of a Run 1–4 log."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent

# One-based lines in the archived logs. Keep the default under one wspx output page.
EXCERPTS = {
    1: [(993, 1000)],
    2: [(5513, 5515), (6263, 6263), (6286, 6286)],
    3: [(10120, 10122), (10305, 10312), (10318, 10319)],
    4: [
        (1313, 1313),
        (2411, 2411),
        (8460, 8460),
        (8470, 8472),
        (9504, 9504),
        (9875, 9875),
        (10437, 10437),
        (10895, 10908),
    ],
}


def show(run, ranges):
    name = f"traces/run{run}/trace.md"
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    for first, last in ranges:
        if not 1 <= first <= last <= len(lines):
            raise SystemExit(f"Choose a range within lines 1–{len(lines)} of {name}")
        print(f"\n[{name} · lines {first}–{last}]")
        print("\n".join(lines[first - 1 : last]))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for number, spans in EXCERPTS.items():
            show(number, spans)
    elif len(sys.argv) == 4 and sys.argv[1] in ("1", "2", "3", "4"):
        show(int(sys.argv[1]), [(int(sys.argv[2]), int(sys.argv[3]))])
    else:
        raise SystemExit("Usage: review_traces.py [RUN FIRST_LINE LAST_LINE]")
