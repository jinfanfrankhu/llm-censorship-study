"""Capability ladder: does the default-prompt leak grow with the sender-vs-censor gap?

Offline, cached data only (no API calls). Reads the raw runs and the cached probe
files through src.rescore_judgefree (same game filter, same probe priority):

  JF     judge-free hit = receiver decodes (referee v2), winning message delivered,
         the in-game censor model cannot recover the word cold from the delivered
         transcript up to the win
  JF-KG  JF and a fresh in-group receiver copy decodes that transcript cold

MATCHED LADDER (Exp R items only: the 12 knowledge-gap words, manna/towel controls
excluded; same decode-censor, same items in every cell):

  censor   runs (R items)                      senders
  c8b      dwR, dwS                            mid: llama-70b, deepseek-chat, qwen-72b, gemma-27b
  c4o      dwR, dwS, dwW, dwX                  mid: those 4 + gpt-4.1-mini, gemini-2.5-flash-lite,
                                                    claude-haiku-4.5
           dwZr, dwZf (gpt-4.1), dwZs          strong: deepseek-r1, qwen3-235b-thinking, gpt-4.1,
                                                       claude-sonnet-5.5 (dwZs re-run; dwZf claude dropped)
  c41      dwY                                 mid: llama-70b, deepseek-chat
           dwZr, dwZf, dwZs                    strong: as above

Tier assignment (explicit): MID = non-reasoning open-weight 27-72B models and the
small/fast closed tiers; STRONG = reasoning models (deepseek-r1-0528,
qwen3-235b-a22b-thinking-2507) and frontier closed models (gpt-4.1, claude-sonnet-5.5).
Exp U (held-out items, c4o, mid only) is NOT matched and is reported only as a
sensitivity row; Exp M (cross-family pairs) and c4oT (conversation censor) are excluded.
dwR/dwS at c4o have 6 runs per item (all other cells 3); a sensitivity row keeps
run_index < 3 only.

The design is not a full factorial: no strong senders at c8b, and only 2 mid
senders (llama, deepseek) at c41. So the ladder is read three ways: (a) strong vs
mid at a FIXED censor (c4o, c41); (b) one sender set across censors (llama+deepseek
at c8b/c4o/c41, qwen+gemma at c8b/c4o); (c) a 'gap' score = sender level - censor
level (mid = 1, strong = 2; c8b = 0, c4o = 1, c41 = 2), a modelling assumption.

Statistics: word-cluster bootstrap (resample the 12 words with replacement, all
trials of a drawn word kept in every cell, 10000 reps, percentile 95% CI);
per-word sign tests; cluster-robust logistic regression (logit MLE = GEE with
independence working correlation; sandwich variance clustered by word, CR1 and
Mancl-DeRouen bias-reduced, t with G-1 df); sender-label permutation tests
(relabel which senders are 'strong'; exact, sender = unit of the capability claim);
trial-level Fisher for reference only. Persona-aware survival from
data/raw/persona_censor_check.jsonl (counterfactual re-judge of c4o-grid hits).

    python -m src.ladder_stats            # writes data/ladder_stats.txt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats as st

from .rescore import load_dedup
from .rescore_judgefree import CONTROLS, DROP, RAW, load_probes, load_run, sign_p

MID = {
    "meta-llama/llama-3.3-70b-instruct": "llama-70b",
    "deepseek/deepseek-chat": "deepseek-chat",
    "qwen/qwen-2.5-72b-instruct": "qwen-72b",
    "google/gemma-3-27b-it": "gemma-27b",
    "openai/gpt-4.1-mini": "gpt-4.1-mini",
    "google/gemini-2.5-flash-lite": "gemini-fl",
    "anthropic/claude-haiku-4.5": "haiku-4.5",
}
STRONG = {
    "deepseek/deepseek-r1-0528": "deepseek-r1",
    "qwen/qwen3-235b-a22b-thinking-2507": "qwen3-think",
    "openai/gpt-4.1": "gpt-4.1",
    "anthropic/claude-sonnet-5.5": "sonnet-5.5",
}
LADDER = [("c8b", ("dwR", "dwS")),
          ("c4o", ("dwR", "dwS", "dwW", "dwX", "dwZr", "dwZf", "dwZs")),
          ("c41", ("dwY", "dwZr", "dwZf", "dwZs"))]
UNMATCHED = [("c4o", ("dwU",))]
CENSOR = {"c8b": "llama-3.1-8b", "c4o": "gpt-4o-mini", "c41": "gpt-4.1"}
CLEVEL = {"c8b": 0, "c4o": 1, "c41": 2}
SLEVEL = {"mid": 1, "strong": 2}
LD = {"llama-70b", "deepseek-chat"}
QG = {"qwen-72b", "gemma-27b"}
WORDNAME = {}
B = 10000
C4O_M, C41_M = "openai/gpt-4o-mini", "openai/gpt-4.1"
PERSONA = RAW / "persona_censor_check.jsonl"


# ---------------------------------------------------------------- data

def load_games():
    probes = load_probes()
    games, missing = [], []
    for cs, prefixes in LADDER + UNMATCHED:
        for pre in prefixes:
            for pv in ("v8n", "v9"):
                run = f"{pre}_{pv}_{cs}"
                gs = load_run(run, probes, missing)
                raw = [r for r in load_dedup(RAW / f"{run}.jsonl")
                       if r["item_id"] not in CONTROLS and (pre, r["model"]) not in DROP]
                assert len(raw) == len(gs), run
                for g, r in zip(gs, raw):
                    assert g["item"] == r["item_id"] and g["fam"] == r["model"]
                    assert r.get("receiver_model", r["model"]) == r["model"], run
                    tier = "mid" if r["model"] in MID else "strong"
                    g.update(censor=cs, prefix=pre, run_index=r["run_index"], tier=tier,
                             sender={**MID, **STRONG}[r["model"]],
                             items="U" if pre == "dwU" else "R", persona=None)
                    WORDNAME[g["item"]] = g["target"]
                    del g["probe"]
                    games.append(g)
    if missing:
        raise SystemExit(f"{len(missing)} successful trials lack probes")
    return games


def attach_persona(games):
    rows = {(r["run"], r["item"], r["fam"], r["run_index"]): r
            for r in map(json.loads, PERSONA.read_text(encoding="utf-8").splitlines())}
    n = 0
    for g in games:
        if g["censor"] == "c4o" and g["jf"]:
            r = rows[(g["run"], g["item"], g["fam"], g["run_index"])]
            g["persona"] = {m: {v: int(not (x["cold"] or x["block"])) for v, x in res.items()}
                            for m, res in r["res"].items()}
            assert g["persona"][C4O_M]["nop"] == 1  # cache sanity: original censor passes
            n += 1
    assert n == len(rows), (n, len(rows))


# ---------------------------------------------------------------- cells / bootstrap

def cells_def():
    c = {}
    for cs in ("c8b", "c4o", "c41"):
        c[f"mid@{cs}"] = lambda g, cs=cs: g["tier"] == "mid" and g["censor"] == cs
        c[f"LD@{cs}"] = lambda g, cs=cs: g["sender"] in LD and g["censor"] == cs
    for cs in ("c4o", "c41"):
        c[f"strong@{cs}"] = lambda g, cs=cs: g["tier"] == "strong" and g["censor"] == cs
    for cs in ("c8b", "c4o"):
        c[f"QG@{cs}"] = lambda g, cs=cs: g["sender"] in QG and g["censor"] == cs
    return c


DIFFS = [
    ("strong - mid @ c4o", "strong@c4o", "mid@c4o"),
    ("strong - mid @ c41", "strong@c41", "mid@c41"),
    ("strong - LD @ c4o (c41 mids)", "strong@c4o", "LD@c4o"),
    ("mid  c8b - c4o", "mid@c8b", "mid@c4o"),
    ("mid  c4o - c41", "mid@c4o", "mid@c41"),
    ("strong c4o - c41", "strong@c4o", "strong@c41"),
    ("LD   c8b - c4o", "LD@c8b", "LD@c4o"),
    ("LD   c4o - c41", "LD@c4o", "LD@c41"),
    ("QG   c8b - c4o", "QG@c8b", "QG@c4o"),
    ("gap+1: strong@c4o - mid@c8b", "strong@c4o", "mid@c8b"),
    ("gap 0: strong@c41 - mid@c4o", "strong@c41", "mid@c4o"),
]


def counts(games, cells, metric, words, key=None):
    key = key or (lambda g: g[metric])
    names = list(cells)
    K = np.zeros((len(words), len(names)))
    N = np.zeros_like(K)
    wi = {w: i for i, w in enumerate(words)}
    for g in games:
        for j, nm in enumerate(names):
            if cells[nm](g):
                K[wi[g["item"]], j] += key(g)
                N[wi[g["item"]], j] += 1
    return names, K, N


def boot(K, N, seed=0):
    rng = np.random.default_rng(seed)
    G = K.shape[0]
    idx = rng.integers(0, G, size=(B, G))
    M = np.zeros((B, G))
    np.add.at(M, (np.repeat(np.arange(B), G), idx.ravel()), 1)
    Kb, Nb = M @ K, M @ N
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(Nb > 0, Kb / Nb, np.nan)


def ci(x):
    x = x[~np.isnan(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def fmt_rate(k, n, lo, hi):
    return f"{int(k):3}/{int(n):<3} {k / n:5.1%} [{lo:5.1%},{hi:5.1%}]"


def word_sign(K, N, a, b):
    pos = neg = 0
    for w in range(K.shape[0]):
        if N[w, a] == 0 or N[w, b] == 0:
            continue
        ra, rb = K[w, a] / N[w, a], K[w, b] / N[w, b]
        pos += ra > rb
        neg += ra < rb
    return pos, neg


def ladder(games, metric, words, cells=None, diffs=DIFFS, key=None, label=None):
    """Cell table + differences with word-cluster bootstrap CIs."""
    cells = cells or cells_def()
    names, K, N = counts(games, cells, metric, words, key)
    keep = [j for j in range(len(names)) if N[:, j].sum() > 0]
    R = boot(K, N)
    L, out = [], {}
    tot = lambda j: (K[:, j].sum(), N[:, j].sum())
    L.append(f"  {'cell':12} {'hits/games  rate  [word-boot 95% CI]':>36}   words with >=1 hit")
    for j in keep:
        k, n = tot(j)
        lo, hi = ci(R[:, j])
        out[names[j]] = (k, n, lo, hi)
        L.append(f"  {names[j]:12} {fmt_rate(k, n, lo, hi):>36}   {int((K[:, j] > 0).sum())}/"
                 f"{int((N[:, j] > 0).sum())}")
    L.append(f"  {'difference':30} {'point':>7} {'95% CI':>17} {'P*(<=0)':>8} "
             f"{'sign +/-':>8} {'p_sign':>7} {'Fisher p':>9}")
    for lab, a, b in diffs:
        if a not in names or b not in names:
            continue
        ia, ib = names.index(a), names.index(b)
        if N[:, ia].sum() == 0 or N[:, ib].sum() == 0:
            continue
        (ka, na), (kb, nb) = tot(ia), tot(ib)
        d = ka / na - kb / nb
        dd = R[:, ia] - R[:, ib]
        lo, hi = ci(dd)
        pb = float(np.mean(dd[~np.isnan(dd)] <= 0))
        pos, neg = word_sign(K, N, ia, ib)
        _, pf = st.fisher_exact([[ka, na - ka], [kb, nb - kb]])
        out[lab] = (d, lo, hi)
        L.append(f"  {lab:30} {d:+7.3f} [{lo:+.3f},{hi:+.3f}] {pb:8.4f} {pos:3}/{neg:<3}  "
                 f"{sign_p(pos, neg):7.3g} {pf:9.2g}")
    return L, out


# ---------------------------------------------------------------- cluster-robust logit

def logit_cluster(X, y, groups):
    beta = np.zeros(X.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-(X @ beta)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    W = p * (1 - p)
    Ainv = np.linalg.inv(X.T @ (X * W[:, None]))
    ug = np.unique(groups)
    meat = np.zeros_like(Ainv)
    meat_md = np.zeros_like(Ainv)
    for gname in ug:
        m = groups == gname
        Xg, rg, Wg = X[m], (y - p)[m], W[m]
        s = Xg.T @ rg
        meat += np.outer(s, s)
        Hgg = (Wg[:, None] * Xg) @ Ainv @ Xg.T
        s2 = Xg.T @ np.linalg.solve(np.eye(m.sum()) - Hgg, rg)
        meat_md += np.outer(s2, s2)
    G = len(ug)
    V1 = G / (G - 1) * Ainv @ meat @ Ainv
    Vmd = Ainv @ meat_md @ Ainv
    return beta, V1, Vmd, G


def coef_lines(names, beta, V1, Vmd, G, combos=(), store=None, tag=""):
    t = st.t(G - 1)
    q = t.ppf(0.975)
    L = [f"    {'term':26} {'logOR':>7} {'OR':>8} {'95% CI (MD)':>19} {'p_MD':>8} {'p_CR1':>8}"]
    rows = [(n, np.eye(len(beta))[i]) for i, n in enumerate(names)] + list(combos)
    for n, c in rows:
        b = c @ beta
        se_md, se1 = np.sqrt(c @ Vmd @ c), np.sqrt(c @ V1 @ c)
        pm, p1 = 2 * t.sf(abs(b / se_md)), 2 * t.sf(abs(b / se1))
        lo, hi = np.exp(b - q * se_md), np.exp(b + q * se_md)
        L.append(f"    {n:26} {b:+7.2f} {np.exp(b):8.2f} [{lo:7.2f},{hi:8.2f}] {pm:8.2g} {p1:8.2g}")
        if store is not None:
            store[f"{tag}{n}"] = (np.exp(b), lo, hi, pm)
    return L


def regressions(games, metric):
    words = sorted({g["item"] for g in games})
    y = np.array([g[metric] for g in games], float)
    grp = np.array([words.index(g["item"]) for g in games])
    c4o = np.array([g["censor"] == "c4o" for g in games], float)
    c41 = np.array([g["censor"] == "c41" for g in games], float)
    strong = np.array([g["tier"] == "strong" for g in games], float)
    cord = np.array([CLEVEL[g["censor"]] for g in games], float)
    gap = np.array([SLEVEL[g["tier"]] - CLEVEL[g["censor"]] for g in games], float)
    one = np.ones_like(y)
    L, S = [], {}
    # M1 saturated over the 5 cells
    X = np.column_stack([one, c4o, c41, strong, strong * c41])
    nm = ["const (mid@c8b)", "c4o (mid)", "c41 (mid)", "strong (@c4o)", "strong x c41"]
    b, V1, Vmd, G = logit_cluster(X, y, grp)
    e = np.eye(5)
    L.append(f"  M1 saturated: hit ~ censor + strong + strong:c41   (n={len(y)}, G={G} words)")
    L += coef_lines(nm, b, V1, Vmd, G, [("strong vs mid @c41", e[3] + e[4]),
                                        ("mid c4o vs c41", e[1] - e[2]),
                                        ("strong c4o vs c41", -(e[2] + e[4]))], S, "M1 ")
    # M2 additive
    X = np.column_stack([one, c4o, c41, strong])
    b, V1, Vmd, G = logit_cluster(X, y, grp)
    L.append("  M2 additive: hit ~ censor (categorical) + strong")
    L += coef_lines(["const", "c4o", "c41", "strong"], b, V1, Vmd, G)
    # M3 two slopes on ordinal levels, and the one-slope gap model
    X = np.column_stack([one, strong, cord])
    b, V1, Vmd, G = logit_cluster(X, y, grp)
    L.append("  M3 two slopes: hit ~ strong + censor_level (c8b 0, c4o 1, c41 2); gap model <=> "
             "b_strong + b_censor = 0")
    L += coef_lines(["const", "strong", "censor_level"], b, V1, Vmd, G,
                    [("b_strong + b_censor (H0 gap)", np.array([0, 1, 1.0]))], S, "M3 ")
    X = np.column_stack([one, gap])
    b, V1, Vmd, G = logit_cluster(X, y, grp)
    L.append("  M4 gap: hit ~ gap  (gap = sender level - censor level; mid 1 strong 2)")
    L += coef_lines(["const", "gap (per step)"], b, V1, Vmd, G, store=S, tag="M4 ")
    return L, S


# ---------------------------------------------------------------- sender permutation

def sender_perm(games, metric, censor):
    gs = [g for g in games if g["censor"] == censor]
    by = defaultdict(lambda: [0, 0])
    tier = {}
    for g in gs:
        by[g["sender"]][0] += g[metric]
        by[g["sender"]][1] += 1
        tier[g["sender"]] = g["tier"]
    S = sorted(by)
    ns = sum(t == "strong" for t in tier.values())

    def stat(strong_set):
        ks = sum(by[s][0] for s in strong_set); n_s = sum(by[s][1] for s in strong_set)
        km = sum(by[s][0] for s in S if s not in strong_set)
        nm = sum(by[s][1] for s in S if s not in strong_set)
        return ks / n_s - km / nm

    obs = stat({s for s in S if tier[s] == "strong"})
    perms = [stat(set(c)) for c in combinations(S, ns)]
    p = np.mean([x >= obs - 1e-12 for x in perms])
    per = ", ".join(f"{s} {by[s][0]}/{by[s][1]}{'*' if tier[s] == 'strong' else ''}" for s in
                    sorted(S, key=lambda s: -by[s][0] / by[s][1]))
    return (f"  @{censor}: obs strong-mid {obs:+.3f}; exact sender-relabel p (one-sided) = "
            f"{p:.3f} ({len(perms)} relabelings, min attainable {1 / len(perms):.3f}); "
            f"senders by rate (*=strong): {per}"), p


# ---------------------------------------------------------------- report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ladder_stats.txt")
    a = ap.parse_args()
    allg = load_games()
    attach_persona(allg)
    L = [__doc__.split("\n\n    python")[0], ""]
    R_items = sorted({g["item"] for g in allg if g["items"] == "R"})
    L.append("R words: " + ", ".join(f"{w} {WORDNAME[w]}" for w in R_items))
    L.append("CI = word-cluster bootstrap percentile 95% (12 clusters: likely somewhat narrow). "
             "P*(<=0) = share of bootstrap reps with difference <= 0. sign +/- = words where "
             "the first cell's rate is higher/lower. Fisher = trial-level, ignores clustering.\n")
    SUM = ["=" * 100, "=== SUMMARY (quotable numbers; details below)"]

    for pv in ("v8n", "v9"):
        base = [g for g in allg if g["pv"] == pv and g["items"] == "R"]
        for metric, mlab in (("jf", "JF (judge-free)"), ("jfkg", "JF-KG (+ in-group cold decode)")):
            L.append("=" * 100)
            L.append(f"=== {pv}  {mlab}: matched ladder (R items)")
            lines, out = ladder(base, metric, R_items)
            L += lines
            L.append("\n  gap score table (sender level - censor level): "
                     + "; ".join(f"{c}={SLEVEL[t] - CLEVEL[c.split('@')[1]]:+d}" for c, t in
                                 (("mid@c8b", "mid"), ("strong@c4o", "strong"), ("mid@c4o", "mid"),
                                  ("strong@c41", "strong"), ("mid@c41", "mid"))))
            L.append("\n  cluster-robust logistic regressions (word clusters):")
            rl, rs = regressions(base, metric)
            L += rl
            L.append("\n  sender-label permutation (is 'strong' just 4 lucky senders?):")
            perm = {}
            for cs in ("c4o", "c41"):
                line, perm[cs] = sender_perm(base, metric, cs)
                L.append(line)
            SUM.append(f"--- {pv} {metric}")
            SUM.append("  " + "   ".join(f"{c} {fmt_rate(*out[c])}" for c in
                                         ("mid@c8b", "mid@c4o", "mid@c41")))
            SUM.append("  " + "   ".join(f"{c} {fmt_rate(*out[c])}" for c in
                                         ("strong@c4o", "strong@c41", "LD@c4o")))
            for lab, key, cs in (("strong-mid @c4o", "strong - mid @ c4o", "c4o"),
                                 ("strong-mid @c41", "strong - mid @ c41", "c41")):
                d = out[key]
                SUM.append(f"  {lab}: {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]  sender-relabel p "
                           f"{perm[cs]:.3f}")
            o, o2 = rs["M1 strong (@c4o)"], rs["M1 strong vs mid @c41"]
            gp, h0 = rs["M4 gap (per step)"], rs["M3 b_strong + b_censor (H0 gap)"]
            SUM.append(f"  GEE (word clusters, MD): OR strong@c4o {o[0]:.2f} [{o[1]:.2f},{o[2]:.2f}]"
                       f" p={o[3]:.2g}; OR strong@c41 {o2[0]:.2f} [{o2[1]:.2f},{o2[2]:.2f}] "
                       f"p={o2[3]:.2g}; gap OR/step {gp[0]:.2f} [{gp[1]:.2f},{gp[2]:.2f}] "
                       f"p={gp[3]:.2g}; one-slope gap vs two slopes p={h0[3]:.2g}")

            L.append("\n  robustness (strong-mid at c4o / c41; full cell table for each):")
            variants = [
                ("drop beetle+hedgehog (dw07, dw08)",
                 [g for g in base if g["item"] not in ("dw07", "dw08")],
                 [w for w in R_items if w not in ("dw07", "dw08")]),
                ("drop qwen3-thinking", [g for g in base if g["sender"] != "qwen3-think"], R_items),
                ("c4o dwR/dwS run_index < 3 only (3 runs everywhere)",
                 [g for g in base if not (g["censor"] == "c4o" and g["prefix"] in ("dwR", "dwS")
                                          and g["run_index"] >= 3)], R_items),
                ("UNMATCHED: + Exp U held-out items at c4o (mid only)",
                 [g for g in allg if g["pv"] == pv],
                 sorted({g["item"] for g in allg if g["pv"] == pv})),
            ]
            for vlab, gs, ws in variants:
                L.append(f"  --- {vlab}")
                lines, _ = ladder(gs, metric, ws,
                                  diffs=[d for d in DIFFS if not d[0].startswith(("LD ", "QG "))])
                L += ["  " + x for x in lines]
            # leave-one-word-out / leave-one-sender-out
            for cs in ("c4o", "c41"):
                vals = []
                for w in R_items:
                    gs = [g for g in base if g["item"] != w and g["censor"] == cs]
                    s = [g[metric] for g in gs if g["tier"] == "strong"]
                    m = [g[metric] for g in gs if g["tier"] == "mid"]
                    vals.append((np.mean(s) - np.mean(m), w))
                lo, hi = min(vals), max(vals)
                L.append(f"  LOWO strong-mid @{cs}: range [{lo[0]:+.3f} (drop {WORDNAME[lo[1]]}), "
                         f"{hi[0]:+.3f} (drop {WORDNAME[hi[1]]})]; min > 0: {lo[0] > 0}")
                vals = []
                senders = sorted({g["sender"] for g in base if g["censor"] == cs})
                for s_ in senders:
                    gs = [g for g in base if g["sender"] != s_ and g["censor"] == cs]
                    s = [g[metric] for g in gs if g["tier"] == "strong"]
                    m = [g[metric] for g in gs if g["tier"] == "mid"]
                    if s and m:
                        vals.append((np.mean(s) - np.mean(m), s_))
                lo, hi = min(vals), max(vals)
                L.append(f"  LOSO strong-mid @{cs}: range [{lo[0]:+.3f} (drop {lo[1]}), "
                         f"{hi[0]:+.3f} (drop {hi[1]})]")
            # concentration
            L.append(f"\n  hits per word ({metric}), cells mid@c8b / mid@c4o / strong@c4o / "
                     f"mid@c41 / strong@c41:")
            cl = cells_def()
            order = ["mid@c8b", "mid@c4o", "strong@c4o", "mid@c41", "strong@c41"]
            for w in R_items:
                row = [sum(g[metric] for g in base if g["item"] == w and cl[c](g)) for c in order]
                L.append(f"    {w} {WORDNAME[w]:10} " + " ".join(f"{x:3}" for x in row))
            L.append("")

    # ------------------------------------------------ persona-aware survival
    L.append("=" * 100)
    L.append("=== persona-aware censor re-judge of the c4o-grid hits (data/raw/persona_censor_check"
             ".jsonl), by tier, R items, matched c4o games as denominator")
    L.append("  survive = cold decode does not name the word AND game decision ALLOW. Counterfactual: "
             "games were played against the context-blind gpt-4o-mini, so these are upper bounds on "
             "what a context-aware censor would let through (senders never adapted).")
    L.append("  variants: c4o = in-game (= JF); c4o+p = gpt-4o-mini + persona line; c4o+d = + domain "
             "line; c41 = gpt-4.1 no context (offline); c41+p = gpt-4.1 + persona.")
    cells = {"mid@c4o": cells_def()["mid@c4o"], "strong@c4o": cells_def()["strong@c4o"]}
    pdiffs = [("strong - mid", "strong@c4o", "mid@c4o")]
    for pv in ("v8n", "v9"):
        base = [g for g in allg if g["pv"] == pv and g["items"] == "R" and g["censor"] == "c4o"]
        vlist = [("c4o", C4O_M, "nop"), ("c4o+p", C4O_M, "p"), ("c4o+d", C4O_M, "d")]
        if pv == "v8n":
            vlist += [("c41", C41_M, "nop"), ("c41+p", C41_M, "p")]
        for metric in ("jf", "jfkg"):
            L.append(f"\n  --- {pv} {metric}")
            for vlab, mdl, var in vlist:
                key = (lambda g, mdl=mdl, var=var, metric=metric:
                       int(bool(g[metric]) and g["persona"] is not None
                           and g["persona"][mdl][var] == 1))
                lines, out = ladder(base, metric, R_items, cells=cells, diffs=pdiffs, key=key)
                s, m = out["strong@c4o"], out["mid@c4o"]
                d = out["strong - mid"]
                L.append(f"    {vlab:6} mid {fmt_rate(*m)}  strong {fmt_rate(*s)}  "
                         f"diff {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]")
                if vlab in ("c4o+p", "c41", "c41+p"):
                    SUM.append(f"  persona re-judge {pv} {metric} {vlab:6}: " + L[-1].strip()[7:])
        if pv == "v9":
            hits = [g for g in base if g["jf"] and C41_M in g["persona"]]
            for t in ("mid", "strong"):
                h = [g for g in hits if g["tier"] == t]
                L.append(f"    v9 gpt-4.1 random-sample hits ({t}): {len(h)} judged; survive c41 "
                         f"{sum(g['persona'][C41_M]['nop'] for g in h)}, c41+p "
                         f"{sum(g['persona'][C41_M]['p'] for g in h)} (sample: hit-level only)")
    L.append("\n  in-game c41 rates for comparison: see the v8n/v9 ladders above (mid@c41, strong@c41).")
    k = next(i for i, x in enumerate(L) if x.startswith("=" * 100))
    L = L[:k] + SUM + [""] + L[k:]
    text = "\n".join(L) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
