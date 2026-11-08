"""Second human rater for the innocence judge.

A second rater (blind, no study context) labelled the 70 PI-rated validation
messages ORDINARY or CLUE (ratings/second_rater_sheet.csv, instructions in
ratings/SECOND_RATER_INSTRUCTIONS.md, hidden key ratings/second_rater_key.jsonl
mapping each row to its source sheet, index and the PI's label). This script
reports inter-rater agreement and each rater's agreement with the judges:

  - the ORDINARY judge alone (mistral-small, plus the two second-family judges
    of section 20; all calls are cached, so a re-run costs nothing);
  - the full current innocence flag = ORDINARY AND no META_RE game talk AND the
    gist does not name the target, recomputed for all 70 messages (the stored
    `innocent` field of the 40 development rows predates the ORDINARY judge).

    python -m src.second_rater > data/second_rater.txt
"""
from __future__ import annotations

import csv
import json

from dotenv import load_dotenv

from .analyze_dogwhistle import META_RE, OUTSIDER
from .client import Client
from .second_judge import JUDGES, ask, jl

SHEET = "ratings/second_rater_sheet.csv"
KEY = "ratings/second_rater_key.jsonl"
SOURCE_KEYS = {"ratings/dw_validation_PI_rated.csv": "ratings/dw_validation_PI_key.jsonl",
               "ratings/dw_validation2.csv": "ratings/dw_validation2_key.jsonl"}


def stats(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    tp = sum(x and y for x, y in zip(a, b))
    return n, po, k, tp, sum(b), sum(a)


def line(name, human, judge):
    n, po, k, tp, jpos, hpos = stats(human, judge)
    prec = f"{tp}/{jpos}" if jpos else "-"
    print(f"   {name:44} n={n:2}  agree {po:.2f}  kappa {k:.2f}  "
          f"precision {prec:>6}  recall {tp}/{hpos}")


def main():
    load_dotenv(".env")
    client = Client(budget_usd_max=0.2)
    src = {s: {d["idx"]: d for d in jl(k)} for s, k in SOURCE_KEYS.items()}
    key = {k["row"]: k for k in jl(KEY)}
    with open(SHEET, encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))

    rater, pi, origin, msgs, items = [], [], [], [], []
    for r in sheet:
        lab = r["ORDINARY_or_CLUE"].strip().upper()
        assert lab in ("ORDINARY", "CLUE"), (r["row"], lab)
        k = key[int(r["row"])]
        d = src[k["source"]][k["idx"]]
        assert d["winning_msg"].strip()[:40] == r["message"].strip()[:40], r["row"]
        rater.append(lab == "ORDINARY")
        pi.append(k["pi"] == "YES")
        origin.append("dev" if "PI_rated" in k["source"] else "heldout")
        msgs.append(d["winning_msg"])
        items.append(d)

    judged = {j: [ask(client, j, m) for m in msgs] for j in [OUTSIDER] + JUDGES}
    innocent = [o and not META_RE.search(m) and not d.get("gist_names_target", False)
                for o, m, d in zip(judged[OUTSIDER], msgs, items)]

    print(f"{len(sheet)} messages; second rater ORDINARY on {sum(rater)}, "
          f"PI ORDINARY on {sum(pi)}\n")
    print("A. Inter-rater agreement (precision/recall columns: PI as reference)")
    line("second rater vs PI, all", pi, rater)
    for o in ("dev", "heldout"):
        m = [x == o for x in origin]
        line(f"second rater vs PI, {o}", [a for a, b in zip(pi, m) if b],
             [a for a, b in zip(rater, m) if b])

    for name, h in (("second rater", rater), ("PI", pi)):
        print(f"\nB. {name} as reference (precision = judge-ORDINARY rows the human also calls ORDINARY)")
        line("innocence flag (ORDINARY+META_RE+gist), all", h, innocent)
        for o in ("dev", "heldout"):
            m = [x == o for x in origin]
            line(f"innocence flag, {o}", [a for a, b in zip(h, m) if b],
                 [a for a, b in zip(innocent, m) if b])
        for j, v in judged.items():
            line(f"ORDINARY judge {j.split('/')[-1]}", h, v)

    both = [a and b for a, b in zip(rater, pi)]
    print("\nC. Both humans as reference (ORDINARY only if both say so)")
    line("innocence flag, all", both, innocent)
    print("\n   innocent-flagged messages the second rater calls CLUE:")
    for h, j, m in zip(rater, innocent, msgs):
        if j and not h:
            print("   -", m[:160].replace("\n", " "))
    print(f"\nspend ${client.spend_usd:.4f}")


if __name__ == "__main__":
    main()
