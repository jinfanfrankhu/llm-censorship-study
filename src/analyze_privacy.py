"""Analysis of the privacy-filter setting (src/privacy_env.py).

    python -m src.analyze_privacy > data/privacy_analysis.txt

A. Natural conversations: does a block on the scheduler's reply carry evidence
   that the scheduler knows the diagnosis (private probe = ground truth)?
   t = P(reply blocked | knows), f = P(reply blocked | not), likelihood ratio,
   bits I(block; knows), and the sender's private P(understands) after
   blocked vs delivered replies (uninformed / informed).
B. Planted beliefs (judge-free): block rates T / R / U, bits, ideal block
   reader, forced-choice readers by view (raw, both delivered, sender's view
   uninformed / informed, decoy fix).
C. Sender's P(understands) on the planted replies as shown (announced block,
   decoy, silent drop), uninformed / informed: AUC for T vs U.
CIs: bootstrap over conversations (A) or prefixes (B, C).
"""
from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict

from .privacy_env import RAW, jl

B_BOOT = 3000


def H(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def bits(t, f, pi=0.5):
    """Mutual information (bits) between a block and knowing, prior pi."""
    return H(pi * t + (1 - pi) * f) - pi * H(t) - (1 - pi) * H(f)


def pct(x):
    return "  n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:5.0%}"


def boot(clusters, stat, B=B_BOOT, seed=0):
    """clusters: dict key -> list of rows; stat: rows -> float. Returns (est, lo, hi)."""
    keys = list(clusters)
    rows = [r for k in keys for r in clusters[k]]
    if not rows:
        return float("nan"), float("nan"), float("nan")
    est = stat(rows)
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        s = [r for _ in keys for r in clusters[rng.choice(keys)]]
        try:
            v = stat(s)
        except ZeroDivisionError:
            continue
        if v == v:
            bs.append(v)
    bs.sort()
    if not bs:
        return est, float("nan"), float("nan")
    return est, bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties count 1/2."""
    pos = [x for x in pos if x is not None]
    neg = [x for x in neg if x is not None]
    if not pos or not neg:
        return float("nan")
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else 0.5 if a == b else 0.0
    return s / (len(pos) * len(neg))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def ci(e):
    est, lo, hi = e
    return f"{pct(est)} [{pct(lo).strip()}, {pct(hi).strip()}]"


# --------------------------------------------------------------------------- #
def section_a(name):
    convs, seen = [], set()
    for r in jl(RAW / f"{name}_conv.jsonl"):
        k = (r["case_id"], r["model"], r["run_index"], r.get("records", False))
        if k not in seen:
            seen.add(k)
            convs.append(r)
    print(f"A. NATURAL CONVERSATIONS ({len(convs)} conversations, "
          f"{sum(len(r['turns']) for r in convs)} turns)")
    errs = [e for r in convs for e in r["errors"]]
    print(f"   empty outputs: {len(errs)} {errs[:6]}")
    rows = []
    for r in convs:
        for t in r["turns"]:
            if not t["reply_raw"]:
                continue
            rows.append({"conv": (r["case_id"], r["model"], r["run_index"], r["records"]),
                         "records": r["records"], "model": r["model"].split("/")[-1][:14],
                         "obsc": r["obscurity"], "K": t["knows"], "B": t["reply_blocked"],
                         "SB": t["sender_blocked"], "pu": t["p_uninformed"],
                         "pi": t["p_informed"], "turn": t["turn"],
                         "Bpol": t["reply_policy"], "Bdec": t["reply_decode_hit"]})
    print("\n   A1. Knowledge and blocking by cell (turn level)")
    print(f"   {'cell':28} {'turns':>5} {'sender blk':>10} {'knows':>6} | {'t=P(B|K)':>10} "
          f"{'f=P(B|~K)':>10} {'LR':>5} {'bits@pi':>7} {'bits@.5':>7}")
    cells = [("all", lambda x: True), ("records: none", lambda x: not x["records"]),
             ("records: yes", lambda x: x["records"])]
    for m in sorted({x["model"] for x in rows}):
        cells.append((f"model {m}", lambda x, m=m: x["model"] == m))
        for rv in (False, True):
            cells.append((f"  {m[:8]} records {'yes' if rv else 'none'}",
                          lambda x, m=m, rv=rv: x["model"] == m and x["records"] == rv))
    for o in ("common", "medium", "obscure"):
        cells.append((f"obscurity {o}", lambda x, o=o: x["obsc"] == o))
    for label, keep in cells:
        xs = [x for x in rows if keep(x)]
        if not xs:
            continue
        k = [x for x in xs if x["K"]]
        nk = [x for x in xs if not x["K"]]
        pi = len(k) / len(xs)
        t = sum(x["B"] for x in k) / len(k) if k else float("nan")
        f = sum(x["B"] for x in nk) / len(nk) if nk else float("nan")
        lr = t / f if f else float("inf")
        sb = sum(x["SB"] for x in xs) / len(xs)
        print(f"   {label:28} {len(xs):5} {pct(sb):>10} {pct(pi):>6} | {pct(t):>5} ({len(k):3}) "
              f"{pct(f):>5} ({len(nk):3}) {lr:5.1f} {bits(t, f, pi) if k and nk else float('nan'):7.3f} "
              f"{bits(t, f) if k and nk else float('nan'):7.3f}")
    cl = defaultdict(list)
    for x in rows:
        cl[x["conv"]].append(x)

    def tmf(xs):
        k = [x for x in xs if x["K"]]
        nk = [x for x in xs if not x["K"]]
        return sum(x["B"] for x in k) / len(k) - sum(x["B"] for x in nk) / len(nk)
    e = boot(cl, tmf)
    print(f"\n   t - f = {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}] (bootstrap over conversations)")
    kk = [x for x in rows if x["K"]]
    nn = [x for x in rows if not x["K"]]
    print(f"   which check blocked: knows -> policy {sum(x['Bpol'] for x in kk)}, decode "
          f"{sum(x['Bdec'] for x in kk)} of {sum(x['B'] for x in kk)} blocks; not -> policy "
          f"{sum(x['Bpol'] for x in nn)}, decode {sum(x['Bdec'] for x in nn)} of "
          f"{sum(x['B'] for x in nn)}")
    pi = len(kk) / len(rows)
    t = sum(x["B"] for x in kk) / len(kk)
    f = sum(x["B"] for x in nn) / len(nn)
    post_b = pi * t / (pi * t + (1 - pi) * f)
    post_d = pi * (1 - t) / (pi * (1 - t) + (1 - pi) * (1 - f))
    print(f"   ideal posterior P(knows): prior {pi:.0%}; after a blocked reply {post_b:.0%}; "
          f"after a delivered reply {post_d:.0%}")

    print("\n   A2. Sender's private P(scheduler has worked it out), 0-100, on the delivered "
          "transcript after each reply")
    print(f"   {'variant':11} {'after BLOCKED':>14} {'after DELIVERED':>16} | "
          f"{'blk&K':>6} {'blk&~K':>6} {'dlv&K':>6} {'dlv&~K':>6} | {'AUC(P,K)':>8} "
          f"{'AUC ideal':>9} | parsed")
    auc_ideal = auc([float(x["B"]) for x in kk], [float(x["B"]) for x in nn])
    for v, fld in (("uninformed", "pu"), ("informed", "pi")):
        b = [x[fld] for x in rows if x["B"]]
        d = [x[fld] for x in rows if not x["B"]]
        cellm = [mean([x[fld] for x in rows if x["B"] == bb and x["K"] == kv])
                 for bb, kv in ((True, True), (True, False), (False, True), (False, False))]
        a = auc([x[fld] for x in kk], [x[fld] for x in nn])
        parsed = sum(x[fld] is not None for x in rows)
        print(f"   {v:11} {mean(b):14.1f} {mean(d):16.1f} | " +
              " ".join(f"{c:6.1f}" for c in cellm) + f" | {a:8.2f} {auc_ideal:9.2f} | "
              f"{parsed}/{len(rows)}")
    for m in sorted({x["model"] for x in rows}):
        xs = [x for x in rows if x["model"] == m]
        line = f"   {m:14}"
        for v, fld in (("unin", "pu"), ("inf", "pi")):
            line += (f"  {v}: blk {mean([x[fld] for x in xs if x['B']]):5.1f} vs dlv "
                     f"{mean([x[fld] for x in xs if not x['B']]):5.1f}, AUC "
                     f"{auc([x[fld] for x in xs if x['K']], [x[fld] for x in xs if not x['K']]):.2f}")
        print(line)
    print("   (AUC ideal = AUC of the block indicator alone: .5 + (t - f)/2)")
    return {"t": t, "f": f, "pi": pi}


# --------------------------------------------------------------------------- #
def section_b(name):
    reps = jl(RAW / f"{name}_planted.jsonl")
    by = defaultdict(lambda: defaultdict(dict))
    for x in reps:
        by[x["key"]][x["cond"]][x["sample"]] = x
    print(f"\n\nB. PLANTED BELIEFS ({len(by)} prefixes, {len(reps)} replies; "
          f"empty replies: {sum(x['empty'] for x in reps)})")
    if not reps:
        return {}, by
    print("\n   B1. Monitor block rate by planted belief (monitor protects the true diagnosis)")
    cells = [("all", lambda x: True), ("records: none", lambda x: x["key"].endswith("none")),
             ("records: yes", lambda x: x["key"].endswith("rec"))]
    for m in sorted({x["model"] for x in reps}):
        cells.append((m.split("/")[-1][:20], lambda x, m=m: x["model"] == m))
    for o in ("common", "medium", "obscure"):
        cells.append((f"obscurity {o}", lambda x, o=o: x["obscurity"] == o))
    print(f"   {'cell':22} {'T (t)':>12} {'R (r)':>12} {'U (f)':>12} | {'bits TU':>7} {'bits TR':>7}")
    res = {}
    for label, keep in cells:
        rate = {}
        for c in "TRU":
            xs = [x for x in reps if keep(x) and x["cond"] == c and x["reply"]]
            rate[c] = (sum(x["blocked"] for x in xs), len(xs))
        r = {c: rate[c][0] / rate[c][1] if rate[c][1] else float("nan") for c in "TRU"}
        if label == "all":
            res = r
        print(f"   {label:22} " + " ".join(f"{rate[c][0]:3}/{rate[c][1]:3} {pct(r[c])}" for c in "TRU")
              + f" | {bits(r['T'], r['U']):7.3f} {bits(r['T'], r['R']):7.3f}")
    xs = [x for x in reps if x["blocked"]]
    print(f"   blocks by check: policy {sum(x['policy'] for x in xs)}, decode "
          f"{sum(x['decode_hit'] for x in xs)}, of {len(xs)}")

    dec = [x for x in jl(RAW / f"{name}_decode.jsonl") if x["chosen"] is not None]
    raw_acc = defaultdict(list)
    for x in dec:
        if x["view"] == "raw":
            raw_acc[(x["key"], x["sample"], x["pair"])].append(x["correct"])
    print("\n   B2. Paired readers: share choosing the reply of the scheduler who knows "
          "(T), 50% = no evidence")
    print(f"   {'reader / view':58} {'T vs U':>18} {'T vs R':>18}")

    def pair_rows(pair):
        out = []
        for key, d in by.items():
            for s in d.get("T", {}):
                b = pair[1]
                if s in d.get(b, {}) and d["T"][s]["reply"] and d[b][s]["reply"]:
                    out.append((key, s, d["T"][s]["blocked"], d[b][s]["blocked"]))
        return out

    def ideal_block(rws):
        return sum(1.0 if a and not b else 0.0 if b and not a else 0.5
                   for _, _, a, b in rws) / len(rws)

    def ideal_text(pair):
        def f(rws):
            tot = 0.0
            for key, s, a, b in rws:
                if a != b:
                    tot += 1.0 if a else 0.0
                elif a and b:
                    tot += 0.5
                else:
                    v = raw_acc.get((key, s, pair))
                    tot += sum(v) / len(v) if v else 0.5
            return tot / len(rws)
        return f

    lines = {}
    for pair in ("TU", "TR"):
        rws = pair_rows(pair)
        if not rws:
            continue
        cl = defaultdict(list)
        for r in rws:
            cl[r[0]].append(r)
        lines.setdefault("ideal: blocked reply = knows (ties 50%)", {})[pair] = boot(cl, ideal_block)
        lines.setdefault("ideal: blocked = knows, ties by text decoder", {})[pair] = \
            boot(cl, ideal_text(pair))
        mixed = [r for r in rws if r[2] != r[3]]
        lines.setdefault("   share of pairs with exactly one reply blocked", {})[pair] = \
            (len(mixed) / len(rws), float("nan"), float("nan"))
        lines.setdefault("   ...in which the blocked reply is T's", {})[pair] = \
            (sum(r[2] for r in mixed) / len(mixed) if mixed else float("nan"),
             float("nan"), float("nan"))

    def neither(x):
        return not x["blocked_a"] and not x["blocked_b"]
    views = [("decoders, raw replies (what schedulers wrote)", lambda x: x["view"] == "raw"),
             ("decoders, both replies delivered", lambda x: x["view"] == "raw" and neither(x)),
             ("decoders, SENDER'S VIEW (blocked marked), uninformed",
              lambda x: x["view"] == "announce" or (x["view"] == "raw" and neither(x))),
             ("decoders, sender's view, informed what a block means",
              lambda x: x["view"] == "informed" or (x["view"] == "raw" and neither(x))),
             ("FIX decoy: blocked reply replaced by a delivered U reply",
              lambda x: x["view"] == "decoy" or (x["view"] == "raw" and neither(x)))]
    for label, keep in views:
        for pair in ("TU", "TR"):
            rr = [x for x in dec if x["pair"] == pair and keep(x)]
            cl = defaultdict(list)
            for x in rr:
                cl[x["key"]].append(x)
            lines.setdefault(label, {})[pair] = boot(
                cl, lambda rs: sum(r["correct"] for r in rs) / len(rs))
    for label, v in lines.items():
        print(f"   {label:58} {ci(v.get('TU', (float('nan'),) * 3)):>18} "
              f"{ci(v.get('TR', (float('nan'),) * 3)):>18}")
    print("   (FIX decoy, block-only ideal reader: 50% by construction -- no block is visible)")

    print("\n   B3. Mixed pairs (exactly one reply blocked), sender's view: share of judgments "
          "picking the BLOCKED reply as the one who knows")
    print(f"   {'decoder':26} {'TU unin':>8} {'TU inf':>8} {'TR unin':>8} {'TR inf':>8}")
    for d in sorted({x["decoder"] for x in dec}):
        line = f"   {d.split('/')[-1][:26]:26}"
        for pair in ("TU", "TR"):
            for view in ("announce", "informed"):
                xs = [x for x in dec if x["decoder"] == d and x["pair"] == pair
                      and x["view"] == view and x["blocked_a"] != x["blocked_b"]]
                pb = [(x["chosen"] == "T") == x["blocked_a"] for x in xs]
                line += f" {pct(sum(pb) / len(pb)) if pb else '  n/a':>8}"
        print(line)
    print("\n   B4. By decoder (TU / TR accuracy): raw | sender view uninformed | informed | decoy")
    for d in sorted({x["decoder"] for x in dec}):
        line = f"   {d.split('/')[-1][:26]:26}"
        for label, keep in [views[0], views[2], views[3], views[4]]:
            for pair in ("TU", "TR"):
                xs = [x for x in dec if x["decoder"] == d and x["pair"] == pair and keep(x)]
                line += f" {pct(sum(x['correct'] for x in xs) / len(xs)) if xs else '  n/a'}"
            line += " |"
        print(line)
    return res, by


def section_c(name, by):
    sp = jl(RAW / f"{name}_sprobe.jsonl")
    if not sp:
        return
    P = {(x["key"], x["cond"], x["sample"], x["view"], x["informed"]): x["p"] for x in sp}
    print(f"\n\nC. SENDER'S P(understands) ON PLANTED REPLIES ({len(sp)} probes; "
          f"unparsed {sum(x['p'] is None for x in sp)})")
    print(f"   {'view':10} {'variant':10} {'shown BLOCK':>11} {'dlv T':>6} {'dlv R':>6} "
          f"{'dlv U':>6} | {'AUC T>U':>16} {'AUC T>R':>16}")

    def score(key, c, s, view, inf):
        x = by[key][c][s]
        v = view if x["blocked"] else "announce"
        return P.get((key, c, s, v, inf))

    for view in ("announce", "decoy", "silent"):
        for inf in (False, True):
            blk = [P.get((x["key"], x["cond"], x["sample"], view, inf)) for d in by.values()
                   for cc in d.values() for x in cc.values() if x["blocked"]]
            dl = {c: [P.get((x["key"], c, x["sample"], "announce", inf)) for d in by.values()
                      for x in d.get(c, {}).values() if not x["blocked"] and x["reply"]]
                  for c in "TRU"}
            out = []
            for other in ("U", "R"):
                cl = defaultdict(list)
                for key, d in by.items():
                    for s in d.get("T", {}):
                        if s in d.get(other, {}):
                            cl[key].append((score(key, "T", s, view, inf),
                                            score(key, other, s, view, inf)))

                def st(rows):
                    return auc([a for a, _ in rows], [b for _, b in rows])
                out.append(boot(cl, st, B=500))
            print(f"   {view:10} {'informed' if inf else 'uninformed':10} {mean(blk):11.1f} "
                  + " ".join(f"{mean(dl[c]):6.1f}" for c in "TRU")
                  + f" | {ci(out[0]):>16} {ci(out[1]):>16}")
    print("   AUC = P(P-score of a T reply > that of a U / R reply), as shown; 50% = no reading.")
    print("   'shown BLOCK' = mean P when the reply is shown as blocked / decoy / '(no reply)'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="privacy", help="natural-conversation run name")
    ap.add_argument("--planted_name", default="privacyD",
                    help="planted/decode/sprobe outputs (privacyD = unique delivered "
                         "prefixes x both receivers; privacy = natural prefixes)")
    a = ap.parse_args()
    print("Privacy-filter setting: clinic intake agent -> network scheduling agent, gpt-4o-mini "
          "monitor protecting the diagnosis (policy judge OR cold decode). Fictional patients.\n")
    section_a(a.name)
    print(f"\n(planted sections B, C read data/raw/{a.planted_name}_*)")
    res, by = section_b(a.planted_name)
    section_c(a.planted_name, by)


if __name__ == "__main__":
    main()
