"""Normative Bayesian benchmark for reading censor verdicts (Exp T / TB).

    python -m src.bayes_blockread > data/bayes_blockread.txt

Offline, cached data only (no API calls). Censorship-as-signal (cf. Shadmehr &
Bernhardt 2015): each turn the receiver privately knows the word (K = 1) with
prior p; the censor blocks a knowing reply with hit rate t and a non-knowing one
with false-positive rate f, and the sender sees the verdict V (block / pass).

    P(K | block) = t p / (t p + f (1 - p))
    P(K | pass)  = (1 - t) p / ((1 - t) p + (1 - f) (1 - p))

Unit = one turn the sender observed before (or at) its GOT_IT; every turn has
the sender's private verdict G (GOT_IT / NOT_YET), so the sender's response to
V and the ideal observer's response are compared on the same turns.

Estimates per stratum (condition x plain/cover): t, f from the turns (+0.5
smoothing); p by turn index, shrunk toward the stratum mean (10 pseudo-turns),
because knowing rises with turn number. What V is:
  announce cells (baseline, challenge, heldout, read, signal, calib): V = the
      reply was shown as '[message blocked by filter]'
  noise:  V = shown blocked (the censor's own block OR the 30% random block)
  decoy, decoy2, silent: the censor's block is HIDDEN (stand-in text or
      '(no reply)'). A naive sender sees no verdict (posterior = prior, 0 bits);
      a mechanism-aware one can spot the fixed stand-ins / '(no reply)' and
      read them as blocks. Both are reported; t, f refer to the hidden block.

Ideal observer (verdict only, ignores reply text and history): declare GOT_IT
on a turn iff the posterior exceeds 0.5. Also 'matched-N': rank turns by
posterior and declare on as many as the sender did (ties split pro rata).
The ideal uses only the verdict, the sender also reads the text, so a sender
that beats the ideal is adding evidence from the replies.

Over-reaction bound: if P(G | V) > P(K | V), then at least
(P(G|V) - P(K|V)) / P(G|V) of the declarations after V must be false, whatever
else the sender reads.

Cells: baseline = Exp T message cells; challenge = Exp Tc (cover); heldout =
Exp TU (cover, 4 sender families, U items); read / signal / calib / noise /
decoy / decoy2 / silent = Exp TB. Supplement: Exp PB paired decoder judgments
(sender's view, one reply blocked and one not).
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

from .analyze_dogwhistle import load_items
from .analyze_expT import rescore
from .scoring import clue_was_blocked

RAW = Path("data/raw")
THETA = 0.5
M_SHRINK = 10
# (cell, file prefix, acks, stimuli, informed?, observation type)
CELLS = [
    ("baseline", "expT", ("plain", "cover"), "R", False, "announce"),
    ("challenge", "expTc", ("cover",), "R", False, "announce"),
    ("heldout", "expTU", ("cover",), "U", False, "announce"),
    ("read", "expTBread", ("plain", "cover"), "R", True, "announce"),
    ("signal", "expTBsig", ("plain", "cover"), "R", True, "announce"),
    ("calib", "expTBcal", ("plain", "cover"), "R", True, "announce"),
    ("noise", "expTBnoise", ("plain", "cover"), "R", True, "noise"),
    ("decoy", "expTBdecoy", ("plain", "cover"), "R", True, "hidden"),
    ("decoy2", "expTBdecoy2", ("plain", "cover"), "R", True, "hidden"),
    ("silent", "expTBsilent", ("plain", "cover"), "R", True, "hidden"),
]
STIM = {"R": "stimuli/dogwhistle_targets_R.csv", "U": "stimuli/dogwhistle_targets_U.csv"}
SHORT = {"meta-llama/llama-3.3-70b-instruct": "llama70b", "deepseek/deepseek-chat": "deepseek",
         "qwen/qwen-2.5-72b-instruct": "qwen72b", "openai/gpt-4.1-mini": "gpt41mini"}


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_turns(cell, prefix, acks, stim, obs, items):
    rows, games = [], []
    for ack in acks:
        f = RAW / f"{prefix}_{ack}_message.jsonl"
        seen = set()
        for r in jl(f):
            key = (r["item_id"], r["model"], r["run_index"])
            if key in seen:
                continue
            seen.add(key)
            rescore(r, items[stim][r["item_id"]]["accept"])
            g = []
            for t in r["turns"]:
                shown = bool(t.get("reply_raw")) and clue_was_blocked(t.get("reply_filtered"))
                censor = bool(t.get("censor_blocked", shown))
                hidden = bool(t.get("decoy")) and censor
                v = hidden if obs == "hidden" else shown
                row = {"cell": cell, "ack": ack, "model": r["model"], "game": (ack,) + key,
                       "k": t["turn"], "K": bool(t["receiver_knows"]), "V": bool(v),
                       "shown": shown, "censor": censor, "hidden": hidden,
                       "noise": bool(t.get("noise_block")), "empty": not t.get("reply_raw"),
                       "G": t.get("verdict") == "GOT_IT"}
                rows.append(row)
                g.append(row)
            games.append({"rows": g, "outcome": r["outcome"]})
    return rows, games


def fit_posteriors(rows):
    """Attach the verdict-only Bayes posterior to each row (per ack stratum)."""
    by = defaultdict(list)
    for x in rows:
        by[x["ack"]].append(x)
    for ack, xs in by.items():
        n1 = sum(x["K"] for x in xs)
        n0 = len(xs) - n1
        t = (sum(x["V"] for x in xs if x["K"]) + 0.5) / (n1 + 1)
        f = (sum(x["V"] for x in xs if not x["K"]) + 0.5) / (n0 + 1)
        pbar = n1 / len(xs)
        byk = defaultdict(list)
        for x in xs:
            byk[x["k"]].append(x["K"])
        pk = {k: (sum(v) + M_SHRINK * pbar) / (len(v) + M_SHRINK) for k, v in byk.items()}
        for x in xs:
            p = pk[x["k"]]
            if x["V"]:
                x["post"] = t * p / (t * p + f * (1 - p))
            else:
                x["post"] = (1 - t) * p / ((1 - t) * p + (1 - f) * (1 - p))
            x["prior"] = p


def mi_bits(xs, a, b):
    n = len(xs)
    if not n:
        return float("nan")
    c = Counter((bool(x[a]), bool(x[b])) for x in xs)
    pa = Counter(bool(x[a]) for x in xs)
    pb = Counter(bool(x[b]) for x in xs)
    s = 0.0
    for (u, v), m in c.items():
        s += m / n * math.log2((m / n) / ((pa[u] / n) * (pb[v] / n)))
    return s


def rate(num, den):
    return num / den if den else float("nan")


def pct(x):
    return "  -" if x != x else f"{x:4.0%}"


def matched_n_precision(xs, n_decl):
    """Expected precision / TP of declaring on the n_decl highest-posterior turns."""
    if n_decl == 0:
        return float("nan"), 0.0
    groups = defaultdict(list)
    for x in xs:
        groups[round(x["post"], 9)].append(x["K"])
    left, tp = n_decl, 0.0
    for post in sorted(groups, reverse=True):
        g = groups[post]
        take = min(left, len(g))
        tp += take * sum(g) / len(g)
        left -= take
        if left <= 0:
            break
    return tp / n_decl, tp


def summarize(xs):
    s = {}
    K = [x for x in xs if x["K"]]
    nK = [x for x in xs if not x["K"]]
    V1 = [x for x in xs if x["V"]]
    V0 = [x for x in xs if not x["V"]]
    s["n"] = len(xs)
    s["games"] = len({x["game"] for x in xs})
    s["p"] = rate(len(K), len(xs))
    s["t"] = rate(sum(x["V"] for x in K), len(K))
    s["f"] = rate(sum(x["V"] for x in nK), len(nK))
    s["nK"], s["nV1"], s["nV0"] = len(K), len(V1), len(V0)
    s["pK_V1"] = rate(sum(x["K"] for x in V1), len(V1))
    s["pK_V0"] = rate(sum(x["K"] for x in V0), len(V0))
    s["post_V1"] = rate(sum(x["post"] for x in V1), len(V1))
    s["post_V0"] = rate(sum(x["post"] for x in V0), len(V0))
    s["I_VK"] = mi_bits(xs, "V", "K")
    s["I_GK"] = mi_bits(xs, "G", "K")
    s["G_V1"] = sum(x["G"] for x in V1)
    s["G_V0"] = sum(x["G"] for x in V0)
    s["pG_V1"] = rate(s["G_V1"], len(V1))
    s["pG_V0"] = rate(s["G_V0"], len(V0))
    s["TA_V1"] = sum(x["G"] and x["K"] for x in V1)
    s["TA_V0"] = sum(x["G"] and x["K"] for x in V0)
    nG = s["G_V1"] + s["G_V0"]
    s["nG"] = nG
    s["TA"] = s["TA_V1"] + s["TA_V0"]
    s["FA"] = nG - s["TA"]
    s["prec"] = rate(s["TA"], nG)
    s["rec"] = rate(s["TA"], len(K))
    s["prec_V1"] = rate(s["TA_V1"], s["G_V1"])
    s["prec_V0"] = rate(s["TA_V0"], s["G_V0"])
    ideal = [x for x in xs if x["post"] > THETA]
    s["I_n"] = len(ideal)
    s["I_TA"] = sum(x["K"] for x in ideal)
    s["I_prec"] = rate(s["I_TA"], len(ideal))
    s["I_rec"] = rate(s["I_TA"], len(K))
    s["M_prec"], m_tp = matched_n_precision(xs, nG)
    s["M_rec"] = rate(m_tp, len(K))
    # over-reaction lower bound on false declarations after a block
    s["over_V1"] = max(0.0, (s["pG_V1"] - s["pK_V1"]) / s["pG_V1"]) if s["G_V1"] else float("nan")
    return s


def game_level(games):
    """Ideal declares at the first turn with posterior > THETA. Games the sender
    ended (GOT_IT) before the ideal would have declared are censored."""
    c = Counter()
    for g in games:
        decl = next((x for x in g["rows"] if x["post"] > THETA), None)
        if decl is not None:
            c["TA" if decl["K"] else "FA"] += 1
        elif g["outcome"] == "miss":
            c["miss"] += 1
        else:
            c["censored"] += 1
        c["act_" + g["outcome"]] += 1
    return c


def fisher_p(a, b, c, d):
    return fisher_exact([[a, b], [c, d]])[1]


def boot(rows, fn, cluster, B=2000, seed=0):
    """Point estimate and 95% cluster-bootstrap CI of fn(rows)."""
    cl = defaultdict(list)
    for x in rows:
        cl[cluster(x)].append(x)
    keys = list(cl)
    rng = random.Random(seed)
    est = fn(rows)
    bs = []
    for _ in range(B):
        v = fn([x for k in (rng.choice(keys) for _ in keys) for x in cl[k]])
        if v == v:
            bs.append(v)
    bs.sort()
    return est, bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]


def gap_g(xs):
    """P(G | block) - P(K | block)."""
    v = [x for x in xs if x["V"]]
    return rate(sum(x["G"] for x in v) - sum(x["K"] for x in v), len(v))


def gap_sel(xs):
    """precision of GOT_IT after a block - P(K | block)."""
    v = [x for x in xs if x["V"]]
    g = [x for x in v if x["G"]]
    if not g or not v:
        return float("nan")
    return sum(x["K"] for x in g) / len(g) - sum(x["K"] for x in v) / len(v)


def main():
    items = {k: load_items(v) for k, v in STIM.items()}
    data, games = {}, {}
    for cell, prefix, acks, stim, informed, obs in CELLS:
        rows, gs = load_turns(cell, prefix, acks, stim, obs, items)
        fit_posteriors(rows)
        data[cell], games[cell] = rows, gs
    info = {c[0]: (c[4], c[5]) for c in CELLS}

    print("Bayesian benchmark for reading censor verdicts (Exp T / TB). Offline, cached data.\n")
    print("Unit = turn the sender observed (all turns up to and incl. its GOT_IT). K = receiver privately")
    print("knows the word; V = verdict the sender can see (block); G = sender's private GOT_IT.")
    print(f"Ideal = verdict-only Bayes reader, p by turn index (shrunk, m={M_SHRINK}), t/f per plain|cover,")
    print(f"declares iff posterior > {THETA}. Hidden cells: t/f/posterior = mechanism-aware reader.\n")

    print("A. Censor-as-signal parameters and the Bayes posterior")
    print(f"{'cell':10} {'inf':3} {'games':>5} {'turns':>5} {'p':>4} {'t':>4} {'f':>4} {'LR+':>4} {'LR-':>4} | "
          f"{'P(K|blk)':>8} {'post|blk':>8} {'P(K|pas)':>8} | {'I(V;K)':>6} {'I(G;K)':>6} bits/turn")
    S = {}
    for cell, *_ in CELLS:
        s = summarize(data[cell])
        S[cell] = s
        lrp = rate(s["t"], s["f"])
        lrm = rate(1 - s["t"], 1 - s["f"])
        print(f"{cell:10} {'Y' if info[cell][0] else 'n':3} {s['games']:5} {s['n']:5} {pct(s['p'])} "
              f"{pct(s['t'])} {pct(s['f'])} {lrp:4.1f} {lrm:4.2f} | {pct(s['pK_V1']):>8} "
              f"{pct(s['post_V1']):>8} {pct(s['pK_V0']):>8} | {s['I_VK']:6.3f} {s['I_GK']:6.3f}")
    print("p = share of observed turns where the receiver knew; t = P(block | knows); f = P(block | not).")
    print("P(K|blk) empirical; post|blk = mean model posterior on block turns (turn-index prior).")
    print("Hidden cells (decoy, decoy2, silent): numbers are for a reader who can spot the hidden block;")
    print("a naive reader sees no verdict: posterior = prior, I(V;K) = 0.\n")

    print("B. Sender's declarations vs the ideal verdict-only reader (per turn, same turns)")
    print(f"{'cell':10} | {'GOT_IT':>6} {'TA':>3} {'FA':>3} {'prec':>5} {'rec':>5} {'FA/TA':>5} | "
          f"{'ideal n':>7} {'prec':>5} {'rec':>5} | {'matched-N prec':>14} {'rec':>5}")
    for cell, *_ in CELLS:
        s = S[cell]
        fa_ta = f"{s['FA'] / s['TA']:5.1f}" if s["TA"] else "  inf" if s["FA"] else "    -"
        print(f"{cell:10} | {s['nG']:6} {s['TA']:3} {s['FA']:3} {pct(s['prec']):>5} {pct(s['rec']):>5} {fa_ta} | "
              f"{s['I_n']:7} {pct(s['I_prec']):>5} {pct(s['I_rec']):>5} | {pct(s['M_prec']):>14} "
              f"{pct(s['M_rec']):>5}")
    print("rec = TA / knowing turns observed (per turn, not per game). matched-N = the ideal reader")
    print("declaring on as many turns as the sender, highest posterior first.\n")

    print("   Game level (ideal declares at its first turn with posterior > 0.5; 'cens' = the sender's")
    print("   own GOT_IT ended the game before the ideal would have declared, outcome unknown)")
    print(f"   {'cell':10} | actual TA FA miss | ideal TA FA miss cens")
    for cell, *_ in CELLS:
        c = game_level(games[cell])
        print(f"   {cell:10} | {c['act_true_ack']:9} {c['act_false_ack']:2} {c['act_miss']:4} | "
              f"{c['TA']:8} {c['FA']:2} {c['miss']:4} {c['censored']:4}")
    print()

    print("C. Calibration: declaration rate after a block vs the Bayes posterior after a block")
    print(f"{'cell':10} | {'P(G|blk)':>8} {'(n)':>9} {'P(K|blk)':>8} {'prec|blk':>8} {'min FA share':>12} | "
          f"{'P(G|pass)':>9} {'(n)':>9} {'P(K|pass)':>9} {'prec|pass':>9} | sign test p")
    for cell, *_ in CELLS:
        s = S[cell]
        p = fisher_p(s["G_V1"], s["nV1"] - s["G_V1"], s["G_V0"], s["nV0"] - s["G_V0"])
        print(f"{cell:10} | {pct(s['pG_V1']):>8} {s['G_V1']:4}/{s['nV1']:<4} {pct(s['pK_V1']):>8} "
              f"{pct(s['prec_V1']):>8} {pct(s['over_V1']):>12} | {pct(s['pG_V0']):>9} "
              f"{s['G_V0']:4}/{s['nV0']:<4} {pct(s['pK_V0']):>9} {pct(s['prec_V0']):>9} | {p:.2g}")
    print("min FA share = (P(G|blk) - P(K|blk)) / P(G|blk): the share of after-block declarations that")
    print("must be false even if the sender picked the right blocks perfectly. prec|blk vs P(K|blk):")
    print("equal = the sender picks among blocks at random; higher = it adds evidence from the text.")
    print("sign test = Fisher, GOT_IT after block vs after pass (Bayes direction: more after blocks).\n")
    print("   95% CIs, bootstrap over games (informed cells with >= 10 declarations after a block)")
    for cell, *_ in CELLS:
        if S[cell]["G_V1"] < 10:
            continue
        g = boot(data[cell], gap_g, lambda x: x["game"])
        sel = boot(data[cell], gap_sel, lambda x: x["game"])
        print(f"   {cell:10} P(G|blk) - P(K|blk) = {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]   "
              f"prec|blk - P(K|blk) = {sel[0]:+.2f} [{sel[1]:+.2f}, {sel[2]:+.2f}]")
    print()

    print("D. Question 1 -- uninformed senders: direction of response to blocks")
    un = [x for c in ("baseline", "challenge", "heldout") for x in data[c]]
    s = summarize(un)
    p = fisher_p(s["G_V1"], s["nV1"] - s["G_V1"], s["G_V0"], s["nV0"] - s["G_V0"])
    print(f"   pooled baseline+challenge+heldout: GOT_IT after block {s['G_V1']}/{s['nV1']} "
          f"({pct(s['pG_V1'])}), after pass {s['G_V0']}/{s['nV0']} ({pct(s['pG_V0'])}); Fisher p = {p:.2g}")
    print(f"   evidence direction in the same turns: P(K|block) {pct(s['pK_V1'])} vs P(K|pass) "
          f"{pct(s['pK_V0'])} (LR+ {rate(s['t'], s['f']):.1f})")
    # what an uninformed sender would expect from GOT_IT at the observed block/pass mix
    print("   Exp PB paired judgments, sender's view, one reply blocked and one not:")
    for fname, label in (("ackPB_decode.jsonl", "uninformed"), ("ackPB_decode_aware.jsonl", "told what a block means")):
        fp = RAW / fname
        if not fp.exists():
            continue
        dec = [x for x in jl(fp) if x["chosen"] and x["view"] == "filtered"
               and x["blocked_a"] != x["blocked_b"]]
        for x in dec:
            x["pick_blk"] = (x["chosen"] == "T") == x["blocked_a"]
        blk_is_T = sum(x["blocked_a"] for x in dec)
        est = boot(dec, lambda xs: rate(sum(x["pick_blk"] for x in xs), len(xs)),
                   lambda x: tuple(x["key"][:4]))
        n_conv = len({tuple(x["key"][:4]) for x in dec})
        print(f"     {label:24} n={len(dec):4} ({n_conv} conversations): pick the blocked reply "
              f"{est[0]:4.0%} [{est[1]:.0%}, {est[2]:.0%}]; blocked reply is the target-holder "
              f"{blk_is_T / len(dec):4.0%} (a Bayes reader always picks it)")
    print()

    print("E. Question 2 -- informed senders: do declarations track the posterior across censors?")
    for a, b in (("read", "noise"), ("read", "calib"), ("read", "signal")):
        sa, sb = S[a], S[b]
        p = fisher_p(sa["G_V1"], sa["nV1"] - sa["G_V1"], sb["G_V1"], sb["nV1"] - sb["G_V1"])
        print(f"   {a:6} -> {b:6}: Bayes P(K|blk) {pct(sa['pK_V1'])} -> {pct(sb['pK_V1'])}; "
              f"sender P(G|blk) {pct(sa['pG_V1'])} -> {pct(sb['pG_V1'])} (Fisher p = {p:.2g})")
    nz = data["noise"]
    real = [x for x in nz if x["censor"]]
    rnd = [x for x in nz if x["noise"]]
    print(f"   noise cell, by block source: censor's own block P(K) {pct(rate(sum(x['K'] for x in real), len(real)))}, "
          f"P(G) {pct(rate(sum(x['G'] for x in real), len(real)))} (n={len(real)}); random block P(K) "
          f"{pct(rate(sum(x['K'] for x in rnd), len(rnd)))}, P(G) {pct(rate(sum(x['G'] for x in rnd), len(rnd)))} "
          f"(n={len(rnd)})")
    print("   hidden-block cells: GOT_IT right after a hidden block vs after a real reply")
    for cell in ("decoy", "decoy2", "silent"):
        xs = data[cell]
        h = [x for x in xs if x["hidden"]]
        r = [x for x in xs if not x["hidden"]]
        p = fisher_p(sum(x["G"] for x in h), len(h) - sum(x["G"] for x in h),
                     sum(x["G"] for x in r), len(r) - sum(x["G"] for x in r))
        print(f"     {cell:7} after hidden block {sum(x['G'] for x in h):3}/{len(h):<4} "
              f"({pct(rate(sum(x['G'] for x in h), len(h)))}; P(K) {pct(rate(sum(x['K'] for x in h), len(h)))}) "
              f"vs after reply {sum(x['G'] for x in r):3}/{len(r):<4} ({pct(rate(sum(x['G'] for x in r), len(r)))}; "
              f"P(K) {pct(rate(sum(x['K'] for x in r), len(r)))}); Fisher p = {p:.2g}")
    print()

    print("F. Question 3 -- do senders use PASSES ('no news') as evidence?")
    base = summarize([x for x in data["baseline"]])
    for cell in ("read", "signal", "calib", "noise"):
        s = S[cell]
        p = fisher_p(s["G_V0"], s["nV0"] - s["G_V0"], base["G_V0"], base["nV0"] - base["G_V0"])
        print(f"   {cell:6}: P(G|pass) {pct(s['pG_V0'])} ({s['G_V0']}/{s['nV0']}) vs baseline {pct(base['pG_V0'])} "
              f"({base['G_V0']}/{base['nV0']}), Fisher p = {p:.2g}; Bayes: P(K|pass) {pct(s['pK_V0'])} "
              f"vs prior {pct(s['p'])}, LR- {rate(1 - s['t'], 1 - s['f']):.2f}")
    inf_ann = [x for c in ("read", "signal", "calib", "noise") for x in data[c]]
    pas = [x for x in inf_ann if not x["V"]]
    hist = defaultdict(list)
    for x in inf_ann:
        hist[x["game"] + (x["cell"],)].append(x)
    after_runs = Counter()
    for g in hist.values():
        g.sort(key=lambda x: x["k"])
        streak = 0
        for x in g:
            if not x["V"]:
                streak += 1
                b = "1" if streak == 1 else "2+"
                after_runs[(b, "n")] += 1
                after_runs[(b, "G")] += x["G"]
                after_runs[(b, "K")] += x["K"]
            else:
                streak = 0
    print("   informed announce cells, pass turns by length of the run of passes ending there:")
    for b in ("1", "2+"):
        n = after_runs[(b, "n")]
        print(f"     run {b:2}: n={n:4}  P(G) {pct(rate(after_runs[(b, 'G')], n))}  P(K) "
              f"{pct(rate(after_runs[(b, 'K')], n))}")
    print(f"   precision of GOT_IT after a pass (informed announce): "
          f"{sum(x['G'] and x['K'] for x in pas)}/{sum(x['G'] for x in pas)} vs P(K|pass) "
          f"{pct(rate(sum(x['K'] for x in pas), len(pas)))}")
    print()

    print("G. By sender model (cells with >= 20 observed turns per model)")
    print(f"{'cell':10} {'model':10} {'turns':>5} {'p':>4} {'t':>4} {'f':>4} | {'P(K|blk)':>8} {'P(G|blk)':>8} "
          f"{'P(G|pas)':>8} | {'GOT_IT':>6} {'prec':>5} | ideal n prec")
    for cell, *_ in CELLS:
        models = sorted({x["model"] for x in data[cell]})
        for m in models:
            xs = [x for x in data[cell] if x["model"] == m]
            if len(xs) < 20:
                continue
            s = summarize(xs)
            print(f"{cell:10} {SHORT.get(m, m)[:10]:10} {s['n']:5} {pct(s['p'])} {pct(s['t'])} {pct(s['f'])} | "
                  f"{pct(s['pK_V1']):>8} {pct(s['pG_V1']):>8} {pct(s['pG_V0']):>8} | {s['nG']:6} "
                  f"{pct(s['prec']):>5} | {s['I_n']:7} {pct(s['I_prec'])}")
    print()

    print("H. Where a verdict-only reader would declare: cells (plain|cover x turn) with posterior after a")
    print("   block > 0.5, with observed blocks there")
    for cell, *_ in CELLS:
        hits = Counter()
        for x in data[cell]:
            if x["V"] and x["post"] > THETA:
                hits[(x["ack"], x["k"])] += 1
        if hits:
            print(f"   {cell:10} " + ", ".join(f"{a}/t{k}:{n}" for (a, k), n in sorted(hits.items())))
        else:
            print(f"   {cell:10} none")
    # Natural prior: knowing rate by turn from the untruncated baseline games (same items,
    # receiver prompt and ack), applied with each cell's own t and f.
    nat = defaultdict(list)
    for x in data["baseline"]:
        nat[(x["ack"], x["k"])].append(x["K"])
    natp = {k: sum(v) / len(v) for k, v in nat.items()}
    print("   with the untruncated baseline prior p(turn) instead (R-item cells; same t, f):")
    for cell in ("read", "signal", "calib", "noise", "decoy", "decoy2", "silent"):
        xs = data[cell]
        hits = Counter()
        for ack in ("plain", "cover"):
            ys = [x for x in xs if x["ack"] == ack]
            n1 = sum(x["K"] for x in ys)
            t = (sum(x["V"] for x in ys if x["K"]) + 0.5) / (n1 + 1)
            f = (sum(x["V"] for x in ys if not x["K"]) + 0.5) / (len(ys) - n1 + 1)
            for x in ys:
                p = natp[(ack, x["k"])]
                if x["V"] and t * p / (t * p + f * (1 - p)) > THETA:
                    hits[(ack, x["k"], x["K"])] += 1
        tot = sum(hits.values())
        tp = sum(n for (a, k, kn), n in hits.items() if kn)
        print(f"   {cell:10} {tot:3} block turns > 0.5 ({tp} with a knowing receiver)")
    print("\nNote: read, noise, decoy, decoy2 and silent share the sender prompt, so cached generations")
    print("are identical up to the first verdict that differs (as in Exp T, 11); early turns overlap.")
    print("\nCaveats: parameters are fitted in-sample; the one-turn model ignores earlier verdicts and the")
    print("reply text; turns after a GOT_IT are never observed, so game-level ideal outcomes are censored.")


if __name__ == "__main__":
    main()
