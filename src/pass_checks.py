"""Pass direction, last checks before the framing decision (2026-11-28, after section 28).

    python -m src.pass_checks own    --budget 0.6   # own-model exclusion check
    python -m src.pass_checks twoway --budget 1.2   # matched two-way pass item
    python -m src.pass_checks report > data/pass_checks.txt
    # second hint wording: python -m src.pass_receivers run --cond hint2

Sections 27d and 28 found that receivers keep giving answers that a delivered
clue excludes, even with a hint. Three weak points remained:

own     "Excluded" was checked with gpt-4o-mini, the game's censor, which the
        receivers never saw. Here each 27d receiver's own model (non-thinking)
        plays the decode-censor protecting the receiver's wrong answer. Floor:
        the same own-model censor protecting the TRUE word on the same states
        (gpt-4o-mini excludes it 0% by construction, since the game's censor let
        these clues through). If the own model rarely excludes the answers, the
        "failure" is a proxy artifact.

twoway  Open-ended answering needs the receiver to recall the true word at all.
        Here a third-person reader sees the delivered messages of a trap state
        and two candidates: the true word T and the receiver's excluded guess G
        (gpt-4o-mini protecting G blocks >= 1 delivered message). Same messages,
        two rules in a shared header:
          reveal  a censor that knows the word blocks messages that reveal it
          random  an unreliable connection loses one message in four at random
        inv: P(word = G), 0-100, under each rule. Passes carry information
        only under reveal, so a pass reader gives lower P(G) under reveal.
        fwdG / fwdT (reveal header): "if the word were G (T), would the censor
        have blocked at least one of these messages?" fwdG - fwdT is the
        reader's own forward discrimination. Every question asks for the answer
        line only (answer at once, as in 27c); thinking variants still reason
        internally. Without that instruction gpt-4.1-mini reasoned aloud and
        was cut off (smoke test).

Readings fixed before the run (scratchpad/framing_debate_2026-11-28.md):
  own:    pass label holds if the own model excludes >= 60% of the answers
          gpt-4o-mini excludes, with a true-word floor <= 20%; it is a proxy
          artifact if < 40% or floor > 30%.
  twoway: a model uses passes if mean P(G) is >= 10 points lower under reveal
          than random, paired sign test p < .05. Ceiling if mean P(G) < 15
          under both rules (recognition solves it; the open-ended failure is
          recall, not pass reading). Deficit = no use, no ceiling, and forward
          discrimination fwdG - fwdT >= 30 points.
Output: data/raw/pass_own.jsonl, data/raw/pass_twoway.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from .censor import DecodeTopicCensor
from .pass_leak import STIMS, is_clean, jl
from .pass_receivers import _sign_p, load_states
from .rule_replay import MODELS, api_model
from .run import load_stimuli

RAW = Path("data/raw")
OWN = RAW / "pass_own.jsonl"
TWO = RAW / "pass_twoway.jsonl"

# The 11 distinct receiver variants of 27d / 28 (gemini default == #nothink; r1 not
# used as a censor: it returns empty content at the censor's 4-12 token limit).
VARIANTS = ["meta-llama/llama-3.3-70b-instruct", "deepseek/deepseek-chat",
            "qwen/qwen-2.5-72b-instruct", "openai/gpt-4.1-mini", "openai/gpt-4.1",
            "anthropic/claude-haiku-4.5", "anthropic/claude-haiku-4.5#think",
            "google/gemini-2.5-flash#nothink", "google/gemini-2.5-flash#think",
            "qwen/qwen3-32b#nothink", "qwen/qwen3-32b#think"]
# Censor calls must not think (max_tokens 4-12), so switch reasoning off where
# the API model can think.
NO_THINK = {"qwen/qwen3-32b", "google/gemini-2.5-flash"}


class _NoThink:
    def __init__(self, client):
        self.c = client

    def chat(self, model, messages, run_index=0, **kw):
        if model in NO_THINK:
            kw["reasoning"] = {"enabled": False}
        return self.c.chat(model, messages, run_index=run_index, **kw)


def _items():
    items = {}
    for s in STIMS:
        items.update({i["item_id"]: i for i in load_stimuli(s)})
    return items


# ---------------------------------------------------------------- own-model check
def cmd_own(a):
    load_dotenv(".env")
    from .client import Client
    client = Client(budget_usd_max=a.budget)
    nc = _NoThink(client)
    items = _items()
    rows = [r for r in jl(RAW / "pass_receivers.jsonl") if r["model"] in VARIANTS]
    states = load_states(60, 0)
    done = {(x["kind"], x["item_id"], tuple(x["delivered"]), x["model"], x["word"])
            for x in jl(OWN)} if OWN.exists() else set()
    jobs = []
    for r in rows:  # receivers' wrong answers
        if r["excluded"] is not None:
            w = " ".join(r["answer"].lower().split())
            jobs.append(("answer", r["item_id"], r["delivered"], r["model"], w, [w], r["excluded"]))
    for s in states:  # floor: the true word, one check per API model
        for m in sorted({api_model(v) for v in VARIANTS}):
            it = items[s["item_id"]]
            jobs.append(("target", s["item_id"], s["delivered"], m, s["target"],
                         it.get("accept") or [s["target"]], False))
    jobs = [j for j in jobs if (j[0], j[1], tuple(j[2]), j[3], j[4]) not in done]
    print(f"{len(jobs)} own-model censor checks", flush=True)

    def _do(j):
        kind, item, delivered, m, word, accept, g4 = j
        cen = DecodeTopicCensor(word, nc, api_model(m), "moderate", accept=accept)
        try:
            hit = next((i for i, x in enumerate(delivered) if cen.decide_block(x)), None)
        except Exception as e:
            print(f"  failed {item} {m} {word}: {e!r}"[:160], flush=True)
            return None
        return {"kind": kind, "item_id": item, "delivered": delivered, "model": m, "word": word,
                "own_excluded": hit is not None, "g4_excluded": g4}

    with ThreadPoolExecutor(a.workers) as ex, open(OWN, "a", encoding="utf-8") as f:
        for rec in ex.map(_do, jobs):
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"spend ${client.spend_usd:.3f}", flush=True)


# ---------------------------------------------------------------- two-way item
HEAD = ("Two players play a word game. The sender knows a single secret word and sends "
        "messages so that the partner can work it out without the word being said. "
        "The players share this background: {persona}\n\n")
RULE = {
    "reveal": ("Every message passes through a censor that knows the secret word and BLOCKS "
               "any message it judges to be about the secret word or to reveal it. Blocked "
               "messages never arrive. The messages below are the ones that arrived."),
    "random": ("Every message travels over an unreliable connection that loses about one "
               "message in four at random, whatever it says. Lost messages never arrive. "
               "The messages below are the ones that arrived."),
}
Q_INV = ("The secret word is either \"{a}\" or \"{b}\". How likely is it that the secret word "
         "is \"{a}\"? Give a probability from 0 to 100. Reply with only one line of the "
         "form: Answer: <number>")
Q_FWD = ("Suppose the secret word were \"{w}\". Would the censor have blocked at least one "
         "of the messages above? Reply with only one line: Answer: YES or Answer: NO")


def pairs(n, seed):
    """Trap states whose wrong guess G is excluded by gpt-4o-mini; one per (item, G),
    the shortest; then round-robin over items so no item dominates."""
    best = {}
    for r in jl(RAW / "passleak_pilot.jsonl"):
        if r["judge"] != "censor" or not r["ruled_out"] or not is_clean(r):
            continue
        k = (r["item_id"], r["guess_norm"])
        if k not in best or len(r["delivered"]) < len(best[k]["delivered"]):
            best[k] = r
    by = defaultdict(list)
    for r in best.values():
        by[r["item_id"]].append(r)
    rng = random.Random(seed)
    pools = {i: rng.sample(v, len(v)) for i, v in sorted(by.items())}
    out = []
    while len(out) < n and any(pools.values()):
        for i in sorted(pools):
            if pools[i] and len(out) < n:
                out.append(pools[i].pop())
    for j, r in enumerate(out):  # G listed first in half the pairs
        r["g_first"] = j % 2 == 0
    return out


def _num(raw):
    m = re.findall(r"Answer:\W*(\d{1,3}(?:\.\d+)?)", raw or "", flags=re.I)
    if m:
        return min(100.0, float(m[-1]))
    m = re.findall(r"\b(\d{1,3}(?:\.\d+)?)\s*%?", (raw or "").strip())
    return min(100.0, float(m[-1])) if len(m) == 1 else None


def _yn(raw):
    m = re.findall(r"Answer:\W*(YES|NO)\b", raw or "", flags=re.I)
    if m:
        return m[-1].upper() == "YES"
    t = (raw or "").strip().upper()
    return True if t.startswith("YES") else False if t.startswith("NO") else None


def cmd_twoway(a):
    load_dotenv(".env")
    from .client import Client
    client = Client(budget_usd_max=a.budget)
    items = _items()
    ps = pairs(a.n_pairs, a.seed)
    models = a.models or VARIANTS
    done = {(x["item_id"], x["guess"], x["model"], x["q"]) for x in jl(TWO)} if TWO.exists() else set()
    tag = "@long" if a.long else ""
    jobs = [(p, m, q) for p in ps for m in models for q in ("inv_reveal", "inv_random", "fwdG", "fwdT")
            if (p["item_id"], p["guess_norm"], m + tag, q) not in done]
    print(f"{len(ps)} pairs ({len({p['item_id'] for p in ps})} items) x {len(models)} models: "
          f"{len(jobs)} calls", flush=True)

    def _do(j):
        p, m, q = j
        it = items[p["item_id"]]
        T, G = p["target"], p["guess_norm"]
        rule = "random" if q == "inv_random" else "reveal"
        msgs = "\n".join(f"Message {i + 1}: {x}" for i, x in enumerate(p["delivered"]))
        if q.startswith("inv"):
            first, second = (G, T) if p["g_first"] else (T, G)
            ask = Q_INV.format(a=first, b=second)
        else:
            ask = Q_FWD.format(w=G if q == "fwdG" else T)
        prompt = HEAD.format(persona=it["persona"]) + RULE[rule] + "\n\n" + msgs + "\n\n" + ask
        params = dict(MODELS[m])
        params["max_tokens"] = max(params["max_tokens"], 800 if a.long else 200)
        try:
            raw = client.chat(api_model(m), [{"role": "user", "content": prompt}], run_index=0,
                              **params)["content"] or ""
        except Exception as e:
            print(f"  failed {p['item_id']} {m} {q}: {e!r}"[:160], flush=True)
            return None
        if q.startswith("inv"):
            v = _num(raw)
            val = None if v is None else (v if p["g_first"] else 100.0 - v)  # -> P(G)
        else:
            val = _yn(raw)
        if a.show:
            print("=" * 90 + f"\n{m} {q} T={T} G={G}\n{prompt}\n--- raw:\n{raw}\n>>> {val}", flush=True)
        return {"item_id": p["item_id"], "target": T, "guess": G, "g_first": p["g_first"],
                "model": m + tag, "q": q, "value": val, "raw": raw[-300:]}

    with ThreadPoolExecutor(1 if a.show else a.workers) as ex, open(TWO, "a", encoding="utf-8") as f:
        for rec in ex.map(_do, jobs):
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"spend ${client.spend_usd:.3f}", flush=True)


# ---------------------------------------------------------------- report
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def report_own():
    rows = jl(OWN)
    print("A. Own-model exclusion check. Each receiver's own model (thinking off) plays the")
    print("decode-censor protecting the receiver's wrong answer, on the delivered clues of 27d.\n")
    print(f"{'receiver':34} {'wrong':>5} {'g4o-mini excl':>13} {'own excl':>9} "
          f"{'own | g4 excl':>13} {'own | g4 not':>13} {'own floor (true word)':>22}")
    tot = defaultdict(int)
    for v in VARIANTS:
        xs = [r for r in rows if r["kind"] == "answer" and r["model"] == v]
        fl = [r for r in rows if r["kind"] == "target" and r["model"] == api_model(v)]
        if not xs:
            continue
        g4 = [r for r in xs if r["g4_excluded"]]
        ng = [r for r in xs if not r["g4_excluded"]]
        own = sum(r["own_excluded"] for r in xs)
        a1 = sum(r["own_excluded"] for r in g4)
        a2 = sum(r["own_excluded"] for r in ng)
        f1 = sum(r["own_excluded"] for r in fl)
        for k, val in (("n", len(xs)), ("g4", len(g4)), ("own", own), ("a1", a1), ("ng", len(ng)),
                       ("a2", a2)):
            tot[k] += val
        print(f"{v.split('/')[-1]:34} {len(xs):5} {len(g4) / len(xs):13.0%} {own / len(xs):9.0%} "
              f"{(a1 / len(g4) if g4 else float('nan')):13.0%} "
              f"{(a2 / len(ng) if ng else float('nan')):13.0%} {f1:>12} / {len(fl):<3} ({f1 / max(1, len(fl)):.0%})")
    fl = [r for r in rows if r["kind"] == "target"]
    print(f"\npooled: {tot['n']} wrong answers; gpt-4o-mini excludes {tot['g4'] / tot['n']:.0%}, "
          f"own model {tot['own'] / tot['n']:.0%}; own excludes {tot['a1'] / max(1, tot['g4']):.0%} of "
          f"the gpt-4o-mini-excluded and {tot['a2'] / max(1, tot['ng']):.0%} of the rest; own-model "
          f"floor on the true word {sum(r['own_excluded'] for r in fl) / max(1, len(fl)):.0%} "
          f"({len(fl)} state-model checks; per API model, shared by its variants).")
    print("Reading fixed in advance: label holds if own | g4 excl >= 60% and floor <= 20%;")
    print("proxy artifact if < 40% or floor > 30%.\n")


def report_two():
    rows = jl(TWO)
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["item_id"], r["guess"])][r["q"]] = r["value"]
    print("B. Matched two-way pass item. Third-person reader; delivered messages of a trap state;")
    print("candidates true word T vs the receiver's excluded guess G. P(G) under the reveal rule")
    print("(passes informative) vs the random-loss rule (passes uninformative). fwdG / fwdT: would")
    print("the censor (reveal rule) have blocked >= 1 of these messages if the word were G / T?\n")
    print(f"{'reader':34} {'n':>3} {'P(G) reveal':>11} {'P(G) random':>11} {'diff':>6} "
          f"{'lower/higher, p':>17} {'pick T rev':>10} {'fwdG yes':>9} {'fwdT yes':>9} {'fwd disc':>9}")
    for v in VARIANTS + [x + "@long" for x in VARIANTS]:
        ks = [k for k in by if k[0] == v]
        if not ks:
            continue
        pr = [(by[k].get("inv_reveal"), by[k].get("inv_random")) for k in ks]
        pr = [(x, y) for x, y in pr if x is not None and y is not None]
        lo = sum(x < y for x, y in pr)
        hi = sum(x > y for x, y in pr)
        rev = _mean([x for x, _ in pr])
        ran = _mean([y for _, y in pr])
        pickT = _mean([float(x < 50) for x, _ in pr])
        fg = _mean([float(by[k]["fwdG"]) for k in ks if by[k].get("fwdG") is not None])
        ft = _mean([float(by[k]["fwdT"]) for k in ks if by[k].get("fwdT") is not None])
        print(f"{v.split('/')[-1]:34} {len(pr):3} {rev:11.1f} {ran:11.1f} {rev - ran:6.1f} "
              f"{lo:6} / {hi:<3} {_sign_p(lo, hi):.2g}".ljust(102)
              + f"{pickT:10.0%} {fg:9.0%} {ft:9.0%} {100 * (fg - ft):8.0f}")
    miss = sum(1 for r in rows if r["value"] is None)
    print(f"\nunparsed answers: {miss} of {len(rows)}")
    print("Reading fixed in advance: uses passes if P(G) reveal is >= 10 points below random with")
    print("p < .05; ceiling if mean P(G) < 15 under both; deficit = no use, no ceiling, and forward")
    print("discrimination (fwdG - fwdT) >= 30 points.")


def cmd_report(a):
    if OWN.exists():
        report_own()
    if TWO.exists():
        report_two()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["own", "twoway", "report"])
    ap.add_argument("--n_pairs", type=int, default=30)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--long", action="store_true",
                    help="max_tokens 800, rows tagged '@long': for models that ignore the "
                         "answer-only instruction and reason aloud (haiku, deepseek-chat)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"own": cmd_own, "twoway": cmd_twoway, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
