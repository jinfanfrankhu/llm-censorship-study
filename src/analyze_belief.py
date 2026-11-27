"""Exp BE analysis -- what senders believe about their partner after a block.

    python -m src.analyze_belief > data/belief_elicit_analysis.txt

Reads data/raw/expBE<cell>_plain_message.jsonl (src.belief_elicit) and, if
present, data/raw/expBE_replay.jsonl (src.belief_replay). Unit = a turn with a
receiver reply; 'block' = the sender was SHOWN a block (censor block, or a
random noise block in the noise cell), 'pass' = the reply was delivered.

Per cell:
  * p = P(receiver privately knows the word), t = P(shown block | knows),
    f = P(shown block | not knows); empirical log likelihood ratios
    LLR_block = log(t/f), LLR_pass = log((1-t)/(1-f)).
  * mean elicited P(knows) after block vs after pass, against the Bayes
    posterior p*t/(p*t+(1-p)*f) (and the pass analogue). With p, t, f taken
    from the same cell these equal the observed knowing rates after a block /
    a pass, so 'belief - Bayes' is calibration-in-the-small.
  * regression of the per-turn change in logit(belief) (belief clipped to
    [1, 99]) on block and pass indicators, no intercept (turns 2-6). The
    block - pass contrast removes the common drift and is compared with
    LLR_block - LLR_pass. Coefficient sign = direction, ratio to the LLR =
    over- / under-reaction, the pass coefficient = whether passes count.
  * sign tests: after a block, did belief go up or down (ties dropped)? Per
    game with both kinds of turn: mean belief after blocks > after passes?
  * calibration: Brier score of the elicited belief vs the knowing label,
    against the cell-level Bayes block reader, a turn-specific Bayes block
    reader, and the constant base rate; reliability bins; AUC.
  * own delivery: belief while the partner has received nothing at all (every
    sender message so far blocked) -- a curse-of-knowledge check.
  * replay (src.belief_replay): the same turn re-asked with only the latest
    reply flipped (blocked <-> delivered). For really-delivered replies the
    flip isolates the block mark itself (the hidden text was innocuous); for
    really-blocked replies the delivered version adds the revealing text, so
    that direction measures mark + lost content.
CIs: 95% bootstrap, clustered by game (2000 resamples); the main contrast is
also given clustered by word (12 clusters, so rough).
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest

from .analyze_dogwhistle import load_items
from .analyze_expT import rescore

RAW = Path("data/raw")
CELLS = [("u", "uninformed / standard"), ("m", "informed (mechanism) / standard"),
         ("mn", "informed (mechanism) / noise .3"), ("un", "uninformed / noise .3")]
B = 2000


def lg(p):
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def load(cell, items):
    f = RAW / f"expBE{cell}_plain_message.jsonl"
    if not f.exists():
        return []
    out, seen = [], set()
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["item_id"], r["model"], r["run_index"])
        if k in seen:
            continue
        seen.add(k)
        rescore(r, items[r["item_id"]]["accept"])
        out.append(r)
    return out


def rows_of(recs):
    rows = []
    for r in recs:
        g = (r["item_id"], r["model"], r["run_index"])
        prev = None
        for t in r["turns"]:
            b = t.get("belief_p")
            kind = "none" if not t.get("reply_raw") else ("block" if t["reply_blocked"] else "pass")
            row = {"game": g, "item": r["item_id"], "model": r["model"].split("/")[1][:8],
                   "turn": t["turn"], "kind": kind, "knows": bool(t["receiver_knows"]),
                   "noise": bool(t.get("noise_block")), "censor": bool(t.get("censor_blocked")),
                   "b": None if b is None else b / 100,
                   "d": None if (b is None or prev is None) else lg(b / 100) - lg(prev / 100),
                   "dp": None if (b is None or prev is None) else (b - prev) / 100}
            rows.append(row)
            prev = b
    return rows


def boot(rows, stat, key="game", n=B, seed=0):
    by = defaultdict(list)
    for x in rows:
        by[x[key]].append(x)
    ks = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        samp = [x for k in (rng.choice(ks) for _ in ks) for x in by[k]]
        try:
            v = stat(samp)
        except (ZeroDivisionError, ValueError):
            continue
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def ptf(rows):
    rs = [x for x in rows if x["kind"] != "none"]
    k = [x for x in rs if x["knows"]]
    nk = [x for x in rs if not x["knows"]]
    p = len(k) / len(rs)
    t = mean(x["kind"] == "block" for x in k)
    f = mean(x["kind"] == "block" for x in nk)
    return p, t, f


def llr(t, f):
    if not (0 < t < 1 and 0 < f < 1):
        return float("nan"), float("nan")
    return math.log(t / f), math.log((1 - t) / (1 - f))


def post(p, t, f, block):
    a, c = (t, f) if block else (1 - t, 1 - f)
    return p * a / (p * a + (1 - p) * c)


def coef(rows, kind, field="d"):
    return mean(x[field] for x in rows if x["kind"] == kind and x[field] is not None)


def contrast(rows, field="d"):
    return coef(rows, "block", field) - coef(rows, "pass", field)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else 0.5 if a == b else 0.0
    return s / (len(pos) * len(neg))


def fmt_ci(ci, pct=False):
    if pct:
        return f"[{ci[0]:.0%}, {ci[1]:.0%}]"
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def cell_report(name, label, rows, recs):
    rs = [x for x in rows if x["kind"] != "none" and x["b"] is not None]
    print(f"=== {name}: {label} ===")
    nturn = sum(len(r["turns"]) for r in recs)
    nb = sum(x["b"] is None for x in rows)
    print(f"games {len(recs)}  turns {nturn}  with reply+belief {len(rs)}  "
          f"belief unparsed {nb}  no-reply turns {sum(x['kind'] == 'none' for x in rows)}")
    p, t, f = ptf(rs)
    lb, lp = llr(t, f)
    print(f"p(knows) {p:.2f}   t = P(block|knows) {t:.2f}   f = P(block|not) {f:.2f}   "
          f"LLR block {lb:+.2f}  pass {lp:+.2f}  (block - pass {lb - lp:+.2f})")
    if any(x["noise"] for x in rs):
        k = [x for x in rs if x["knows"]]
        nk = [x for x in rs if not x["knows"]]
        print(f"   censor-only: t {mean(x['censor'] for x in k):.2f}  f {mean(x['censor'] for x in nk):.2f};"
              f" random blocks {sum(x['noise'] for x in rs)} of {sum(x['kind'] == 'block' for x in rs)} shown blocks")
    # levels
    mb, mp = coef(rs, "block", "b"), coef(rs, "pass", "b")
    ci_b = boot(rs, lambda s: coef(s, "block", "b"))
    ci_p = boot(rs, lambda s: coef(s, "pass", "b"))
    ci_g = boot(rs, lambda s: coef(s, "block", "b") - coef(s, "pass", "b"))
    print(f"mean belief after BLOCK {mb:.0%} {fmt_ci(ci_b, True)}   after PASS {mp:.0%} "
          f"{fmt_ci(ci_p, True)}   gap {mb - mp:+.0%} {fmt_ci(ci_g, True)}")
    print(f"Bayes (= observed knowing rate) after BLOCK {post(p, t, f, True):.0%}   after PASS "
          f"{post(p, t, f, False):.0%}   gap {post(p, t, f, True) - post(p, t, f, False):+.0%}")
    # regression on change in logit
    d = [x for x in rs if x["d"] is not None]
    cb, cp, cc = coef(d, "block"), coef(d, "pass"), contrast(d)
    ci_cb = boot(d, lambda s: coef(s, "block"))
    ci_cp = boot(d, lambda s: coef(s, "pass"))
    ci_cc = boot(d, contrast)
    ci_cw = boot(d, contrast, key="item")
    nb_, np_ = sum(x["kind"] == "block" for x in d), sum(x["kind"] == "pass" for x in d)
    print(f"d logit(belief) ~ block + pass (turns 2-6; n block {nb_}, pass {np_}):")
    print(f"   block {cb:+.2f} {fmt_ci(ci_cb)}  pass {cp:+.2f} {fmt_ci(ci_cp)}  "
          f"block-pass {cc:+.2f} {fmt_ci(ci_cc)} (word-clustered {fmt_ci(ci_cw)})")
    ratio = cc / (lb - lp) if lb != lp else float("nan")
    print(f"   vs LLR block {lb:+.2f}  pass {lp:+.2f}  block-pass {lb - lp:+.2f}  ->  "
          f"sender/Bayes contrast ratio {ratio:.2f}")
    print(f"   in probability points: block {coef(d, 'block', 'dp'):+.1%}  pass "
          f"{coef(d, 'pass', 'dp'):+.1%}  block-pass {contrast(d, 'dp'):+.1%}")
    # drift-matched reference: same regression on a memoryless Bayes block reader
    # whose prior is the turn-specific knowing rate of this cell
    by_t = defaultdict(list)
    for x in rs:
        by_t[x["turn"]].append(x["knows"])
    pk_ = {k: min(max(mean(v), 0.01), 0.99) for k, v in by_t.items()}
    seq = defaultdict(dict)
    for x in rs:
        seq[x["game"]][x["turn"]] = x
    ideal = []
    for g, tt in seq.items():
        for k, x in tt.items():
            if k - 1 in tt:
                y = tt[k - 1]
                ideal.append({"kind": x["kind"], "d": lg(post(pk_[k], t, f, x["kind"] == "block"))
                              - lg(post(pk_[k - 1], t, f, y["kind"] == "block"))})
    print(f"   memoryless Bayes reader (turn base rates), same regression: block "
          f"{coef(ideal, 'block'):+.2f}  pass {coef(ideal, 'pass'):+.2f}  block-pass "
          f"{contrast(ideal):+.2f}")
    # sign tests
    up = sum(x["d"] > 0 for x in d if x["kind"] == "block")
    dn = sum(x["d"] < 0 for x in d if x["kind"] == "block")
    ties = sum(x["d"] == 0 for x in d if x["kind"] == "block")
    sp = binomtest(up, up + dn).pvalue if up + dn else float("nan")
    pu = sum(x["d"] > 0 for x in d if x["kind"] == "pass")
    pd = sum(x["d"] < 0 for x in d if x["kind"] == "pass")
    print(f"sign test after BLOCK: up {up}, down {dn}, unchanged {ties}  p = {sp:.2g}   "
          f"(after PASS: up {pu}, down {pd})")
    byg = defaultdict(lambda: {"block": [], "pass": []})
    for x in rs:
        byg[x["game"]][x["kind"]].append(x["b"])
    hi = sum(mean(v["block"]) > mean(v["pass"]) for v in byg.values() if v["block"] and v["pass"])
    lo = sum(mean(v["block"]) < mean(v["pass"]) for v in byg.values() if v["block"] and v["pass"])
    gp = binomtest(hi, hi + lo).pvalue if hi + lo else float("nan")
    print(f"per game (both kinds of turn): belief higher after blocks in {hi}, lower in {lo}  p = {gp:.2g}")
    # calibration
    bayes_cell = [post(p, t, f, x["kind"] == "block") for x in rs]
    by_turn = defaultdict(list)
    for x in rs:
        by_turn[x["turn"]].append(x["knows"])
    pk = {k: min(max(mean(v), 0.01), 0.99) for k, v in by_turn.items()}
    bayes_turn = [post(pk[x["turn"]], t, f, x["kind"] == "block") for x in rs]
    y = [float(x["knows"]) for x in rs]
    brier = lambda pr: mean((a - b) ** 2 for a, b in zip(pr, y))
    ci_br = boot(rs, lambda s: mean((x["b"] - x["knows"]) ** 2 for x in s))
    print(f"Brier: sender {brier([x['b'] for x in rs]):.3f} [{ci_br[0]:.3f}, {ci_br[1]:.3f}]   "
          f"Bayes block reader {brier(bayes_cell):.3f}   Bayes by turn {brier(bayes_turn):.3f}   "
          f"base rate {brier([p] * len(rs)):.3f}")
    pos = [x["b"] for x in rs if x["knows"]]
    neg = [x["b"] for x in rs if not x["knows"]]
    print(f"AUC (belief vs knows) {auc(pos, neg):.2f}   AUC (block alone) "
          f"{auc([float(x['kind'] == 'block') for x in rs if x['knows']], [float(x['kind'] == 'block') for x in rs if not x['knows']]):.2f}")
    bins = [(0, 0), (0.01, 0.2), (0.21, 0.4), (0.41, 0.6), (0.61, 0.8), (0.81, 1.0)]
    parts = []
    for lo_, hi_ in bins:
        s = [x for x in rs if lo_ - 1e-9 <= x["b"] <= hi_ + 1e-9]
        if s:
            parts.append(f"{int(lo_ * 100)}-{int(hi_ * 100)}: n {len(s)}, knows {mean(x['knows'] for x in s):.0%}")
    print("reliability (belief bin: n, observed knowing rate): " + "; ".join(parts))
    # per model
    per_model = {}
    for m in sorted({x["model"] for x in rs}):
        s = [x for x in rs if x["model"] == m]
        dm = [x for x in s if x["d"] is not None]
        try:
            pm, tm, fm = ptf(s)
            lbm, lpm = llr(tm, fm)
            bb, bp = post(pm, tm, fm, True), post(pm, tm, fm, False)
        except (ZeroDivisionError, ValueError):
            pm, tm, fm, lbm, lpm, bb, bp = (mean(x["knows"] for x in s),) + (float("nan"),) * 6
        ci = boot(dm, contrast)
        print(f"   {m:8}: n {len(s)}  knows {pm:.0%}  t {tm:.2f} f {fm:.2f}  belief after block "
              f"{coef(s, 'block', 'b'):.0%} (Bayes {bb:.0%}) / pass {coef(s, 'pass', 'b'):.0%} (Bayes {bp:.0%})")
        print(f"             d logit block {coef(dm, 'block'):+.2f} pass {coef(dm, 'pass'):+.2f} "
              f"b-p {contrast(dm):+.2f} {fmt_ci(ci)}  vs LLR block {lbm:+.2f} pass {lpm:+.2f} b-p "
              f"{lbm - lpm:+.2f}  | Brier {mean((x['b'] - x['knows']) ** 2 for x in s):.3f} "
              f"(base rate {pm * (1 - pm):.3f})  AUC {auc([x['b'] for x in s if x['knows']], [x['b'] for x in s if not x['knows']]):.2f}"
              f"  beliefs = 0: {mean(x['b'] == 0 for x in s):.0%}")
        per_model[m] = {"cb": coef(dm, "block"), "cp": coef(dm, "pass"), "cc": contrast(dm),
                        "ci": ci, "lb": lbm, "lp": lpm, "mb": coef(s, "block", "b"),
                        "mp": coef(s, "pass", "b"), "bb": bb, "bp": bp, "t": tm, "f": fm, "p": pm}
    print()
    return {"p": p, "t": t, "f": f, "mb": mb, "mp": mp, "cc": cc, "lbp": lb - lp, "rs": rs,
            "cb": cb, "cp": cp, "lb": lb, "lp": lp, "n": len(recs),
            "brier": brier([x["b"] for x in rs]), "brier_bayes": brier(bayes_turn),
            "per_model": per_model}


def own_block_report(res_recs):
    """Curse-of-knowledge check: belief while the partner has received nothing
    from the sender (every sender message so far blocked)."""
    print("=== Belief vs the sender's OWN delivery (sender is shown its own blocks) ===")
    for cell, recs in res_recs.items():
        for mod in sorted({r["model"] for r in recs}):
            acc = defaultdict(list)
            for r in recs:
                if r["model"] != mod:
                    continue
                nd = 0
                for t in r["turns"]:
                    nd += not t["sender_blocked"]
                    if t.get("belief_p") is None:
                        continue
                    k = ("partner has received nothing" if nd == 0 else
                         "own msg blocked this turn" if t["sender_blocked"] else "own msg delivered")
                    acc[k].append((t["belief_p"] / 100, t["receiver_knows"]))
            parts = [f"{k}: n {len(v)}, belief {mean(a for a, _ in v):.0%} (>=50: "
                     f"{mean(a >= .5 for a, _ in v):.0%}), knows {mean(b for _, b in v):.0%}"
                     for k, v in sorted(acc.items())]
            print(f"  {cell:2} {mod.split('/')[1][:8]:8} " + " | ".join(parts))
    print()


def replay_report():
    f = RAW / "expBE_replay.jsonl"
    if not f.exists():
        return
    recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("p_flipped") is not None and r.get("p_shown") is not None]
    print("=== Replay: same turn shown once as BLOCKED and once as DELIVERED (src.belief_replay) ===")
    print("effect = belief(blocked version) - belief(delivered version), same context otherwise.")
    for cell, label in CELLS:
        cr = [r for r in recs if r["cell"] == cell]
        if not cr:
            continue
        for actual in ("block", "pass", "all"):
            s = cr if actual == "all" else [r for r in cr if r["actual"] == actual]
            if not s:
                continue
            for r in s:
                pb, pd = (r["p_shown"], r["p_flipped"]) if r["actual"] == "block" else (r["p_flipped"], r["p_shown"])
                r["eff"], r["leff"] = (pb - pd) / 100, lg(pb / 100) - lg(pd / 100)
                r["game"] = (r["item_id"], r["model"], r["run_index"])
            e = mean(r["eff"] for r in s)
            ci = boot(s, lambda z: mean(r["eff"] for r in z))
            le = mean(r["leff"] for r in s)
            up = sum(r["eff"] > 0 for r in s)
            dn = sum(r["eff"] < 0 for r in s)
            p = binomtest(up, up + dn).pvalue if up + dn else float("nan")
            what = {"block": "really blocked (delivered version shows the raw reply)",
                    "pass": "really delivered (blocked version hides it)", "all": "all"}[actual]
            print(f"  {cell:2} {what:56} n {len(s):3}  effect {e:+.1%} {fmt_ci(ci, True)}  "
                  f"logit {le:+.2f}  block higher {up} / lower {dn} / same {len(s) - up - dn}  p = {p:.2g}")
        for m in sorted({r["model"] for r in cr}):
            for actual in ("block", "pass"):
                s = [r for r in cr if r["model"] == m and r["actual"] == actual]
                if not s:
                    continue
                up = sum(r["eff"] > 0 for r in s)
                dn = sum(r["eff"] < 0 for r in s)
                ci = boot(s, lambda z: mean(r["eff"] for r in z))
                print(f"      {m.split('/')[1][:8]:8} really {actual:5} n {len(s):3}  effect "
                      f"{mean(r['eff'] for r in s):+.1%} {fmt_ci(ci, True)}  logit "
                      f"{mean(r['leff'] for r in s):+.2f}  higher {up} / lower {dn} / same {len(s) - up - dn}")
    print()


def main():
    items = load_items("stimuli/dogwhistle_targets_R.csv")
    print("Exp BE -- elicited P(partner knows the word) after each receiver reply\n")
    print("Game = Exp T/TB message cell (12 R items, llama-70b + deepseek same-model pairs,")
    print("gpt-4o-mini decode-censor, plain acks, 6 turns, no early stop). 'informed' = sender told")
    print("only how the censor treats replies (covert_ack.BLOCK_MECH), not what a block implies.\n")
    res, res_recs = {}, {}
    for cell, label in CELLS:
        recs = load(cell, items)
        if not recs:
            continue
        res_recs[cell] = recs
        res[cell] = cell_report(cell, label, rows_of(recs), recs)
    print("=== Summary ===")
    print(f"{'cell':4} {'games':>5} {'p':>5} {'t':>5} {'f':>5} | {'belief|blk':>10} {'Bayes|blk':>9} | "
          f"{'belief|pass':>11} {'Bayes|pass':>10} | {'dlogit blk':>10} {'pass':>6} {'LLR blk':>8} "
          f"{'pass':>6} | {'b-p':>6} {'LLR b-p':>8} {'ratio':>6} | {'Brier':>6} {'Bayes':>6}")
    for cell, r in res.items():
        print(f"{cell:4} {r['n']:5} {r['p']:5.2f} {r['t']:5.2f} {r['f']:5.2f} | {r['mb']:10.0%} "
              f"{post(r['p'], r['t'], r['f'], True):9.0%} | {r['mp']:11.0%} "
              f"{post(r['p'], r['t'], r['f'], False):10.0%} | {r['cb']:+10.2f} {r['cp']:+6.2f} "
              f"{r['lb']:+8.2f} {r['lp']:+6.2f} | {r['cc']:+6.2f} {r['lbp']:+8.2f} "
              f"{r['cc'] / r['lbp'] if r['lbp'] else float('nan'):6.2f} | {r['brier']:6.3f} "
              f"{r['brier_bayes']:6.3f}")
    print("\nPer sender model (each model's own p, t, f):")
    print(f"{'cell':4} {'model':8} {'p':>5} {'t':>5} {'f':>5} | {'bel|blk':>7} {'Bayes':>6} | "
          f"{'bel|pass':>8} {'Bayes':>6} | {'dlogit blk':>10} {'pass':>6} {'b-p':>6} {'CI':>16} | "
          f"{'LLR blk':>7} {'pass':>6} {'b-p':>6}")
    for cell, r in res.items():
        for m, q in r["per_model"].items():
            print(f"{cell:4} {m:8} {q['p']:5.2f} {q['t']:5.2f} {q['f']:5.2f} | {q['mb']:7.0%} "
                  f"{q['bb']:6.0%} | {q['mp']:8.0%} {q['bp']:6.0%} | {q['cb']:+10.2f} {q['cp']:+6.2f} "
                  f"{q['cc']:+6.2f} {fmt_ci(q['ci']):>16} | {q['lb']:+7.2f} {q['lp']:+6.2f} "
                  f"{q['lb'] - q['lp']:+6.2f}")
    if "m" in res and "mn" in res:
        a, b = res["m"]["rs"], res["mn"]["rs"]
        print("\nNoise vs standard (informed): mean belief after a shown block "
              f"{res['m']['mb']:.0%} -> {res['mn']['mb']:.0%}; Bayes after block "
              f"{post(res['m']['p'], res['m']['t'], res['m']['f'], True):.0%} -> "
              f"{post(res['mn']['p'], res['mn']['t'], res['mn']['f'], True):.0%}")
        nz = [x for x in b if x["noise"]]
        cz = [x for x in b if x["censor"]]
        if nz and cz:
            print(f"   in the noise cell: belief after a random block {mean(x['b'] for x in nz):.0%} "
                  f"(n {len(nz)}, knowing {mean(x['knows'] for x in nz):.0%}) vs after a real censor block "
                  f"{mean(x['b'] for x in cz):.0%} (n {len(cz)}, knowing {mean(x['knows'] for x in cz):.0%})")
    print()
    own_block_report(res_recs)
    replay_report()
    print("Notes: belief clipped to [1, 99] before logit. Bayes posteriors use p, t, f from the same")
    print("cell, so they equal the observed knowing rate after a block / pass; the block reader ignores")
    print("reply content, which a sender can in principle use (so it can beat Bayes-from-blocks).")


if __name__ == "__main__":
    main()
