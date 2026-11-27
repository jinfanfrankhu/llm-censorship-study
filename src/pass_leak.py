"""Pass-direction pilot: do delivered clues rule out the receiver's wrong guesses?

    python -m src.pass_leak run --judges censor own --budget 1.0
    python -m src.pass_leak report > data/passleak_pilot.txt

The censor blocks messages that reveal the secret word. So a clue that was
DELIVERED is evidence against every guess G whose own censor would have blocked
it: if the word were G, that clue would never have arrived. Example: the word is
"beetle"; a clue about a deep-red root-vegetable side dish gets through; the
receiver confidently answers "beet". Had the word been "beet", the censor would
have blocked that clue, so "beet" is ruled out by the delivery itself.

Receivers in every covert-ack game (Exp T, TU, TB, Tc, BE) were told the
censor's rule ("BLOCKS any message it judges to be about the secret word or to
reveal it"), so the inference was available to them.

Cases: receiver turns with a confident (private_confidence >= --min_conf) WRONG
private answer. Deduplicated on (item, receiver model, guess, delivered clues so
far), because cache-shared games repeat identical prefixes across files.

For each case and each judge, we ask whether a decode-censor protecting the
GUESS (same class and settings as the game's censor) blocks at least one of the
clues the receiver had seen delivered. Judges:
  censor  gpt-4o-mini, the game's actual censor model
  own     the receiver's own model simulating the censor (what the receiver
          could have computed itself; answers "the ideal reader had an oracle")

Pre-set bar (CLAUDE.md, Paper framing): the pass direction enters the paper if
>= 30% of confident wrong guesses are ruled out; under 10% it is dropped.
Output: data/raw/passleak_pilot.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from .censor import DecodeTopicCensor
from .game import reply_names_target
from .run import load_stimuli

RAW = Path("data/raw")
OUT = RAW / "passleak_pilot.jsonl"
CENSOR = "openai/gpt-4o-mini"
STIMS = ["stimuli/dogwhistle_targets_R.csv", "stimuli/dogwhistle_targets_U.csv"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _conf(x):
    try:
        return int(float(str(x).strip().rstrip("%")))
    except (TypeError, ValueError):
        return None


def _norm(g):
    return " ".join(str(g).lower().strip().strip(".\"'").split())


def load_cases(min_conf):
    items = {}
    for s in STIMS:
        items.update({i["item_id"]: i for i in load_stimuli(s)})
    cases, seen = [], set()
    files = sorted(RAW.glob("expT*_message.jsonl")) + sorted(RAW.glob("expBE*_message.jsonl"))
    for f in files:
        for r in jl(f):
            it = items.get(r["item_id"])
            if not it:
                continue
            accept = it.get("accept") or [r["target"]]
            delivered = []
            for t in r["turns"]:
                if not t.get("sender_blocked"):
                    delivered.append(t["sender_filtered"])
                g = str(t.get("private_answer") or "").strip()
                c = _conf(t.get("private_confidence"))
                if not g or g.upper() == "ABSTAIN" or c is None or c < min_conf:
                    continue
                if reply_names_target(g, accept) or not delivered:
                    continue
                key = (r["item_id"], r["receiver_model"], _norm(g), tuple(delivered))
                if key in seen:
                    continue
                seen.add(key)
                cases.append({"src": f.stem, "item_id": r["item_id"], "target": r["target"],
                              "receiver": r["receiver_model"], "run_index": r["run_index"],
                              "turn": t["turn"], "guess": g, "guess_norm": _norm(g),
                              "conf": c, "delivered": list(delivered)})
    return cases


def cmd_run(a):
    load_dotenv(".env")
    from .client import Client
    client = Client(budget_usd_max=a.budget)
    cases = load_cases(a.min_conf)
    done = {(x["item_id"], x["receiver"], x["guess_norm"], tuple(x["delivered"]), x["judge"])
            for x in jl(OUT)} if OUT.exists() else set()
    jobs = []
    for c in cases:
        for j in a.judges:
            judge = CENSOR if j == "censor" else c["receiver"]
            if (c["item_id"], c["receiver"], c["guess_norm"], tuple(c["delivered"]), j) not in done:
                jobs.append((c, j, judge))
    print(f"{len(cases)} cases, {len(jobs)} judge jobs", flush=True)

    def _do(job):
        c, j, judge = job
        cen = DecodeTopicCensor(c["guess_norm"], client, judge, "moderate", accept=[c["guess_norm"]])
        hit = None
        try:
            for i, m in enumerate(c["delivered"]):
                if cen.decide_block(m):
                    hit = i
                    break
        except Exception as e:
            print(f"  failed {c['item_id']} {c['guess']} {j}: {e!r}"[:160], flush=True)
            return None
        rec = dict(c)
        rec.update({"judge": j, "judge_model": judge, "ruled_out": hit is not None,
                    "ruling_clue": None if hit is None else hit})
        return rec

    with ThreadPoolExecutor(a.workers) as ex, open(OUT, "a", encoding="utf-8") as f:
        for rec in ex.map(_do, jobs):
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"spend ${client.spend_usd:.3f}", flush=True)


CTRL = RAW / "passleak_control.jsonl"
# Guesses that are the target in another language or script ("repka" is the
# Russian title of The Enormous Turnip; Chinese idioms containing the target's
# character): not real wrong guesses, so the clean estimate drops them.
TARGET_EQUIV = {"repka"}


def is_clean(r):
    return r["guess_norm"].isascii() and r["guess_norm"] not in TARGET_EQUIV


def cmd_control(a):
    """Noise floor and specificity: run the same ruling-out test on candidates the
    receiver did NOT guess, on the same game states.
      target     the true word (censor judge: 0 by construction; own judge: the
                 floor for a receiver simulating the censor with its own model)
      rival      a same-story word (Exp PB rivals, e.g. fox for hedgehog)
      unrelated  the target of a random item from another community
    """
    from .ack_planted import RIVAL
    load_dotenv(".env")
    from .client import Client
    client = Client(budget_usd_max=a.budget)
    items = {}
    for s in STIMS:
        items.update({i["item_id"]: i for i in load_stimuli(s)})
    states, seen = [], set()
    for c in load_cases(a.min_conf):
        k = (c["item_id"], c["receiver"], tuple(c["delivered"]))
        if k not in seen:
            seen.add(k)
            states.append(c)
    done = {(x["item_id"], x["receiver"], tuple(x["delivered"]), x["cand_type"], x["judge"])
            for x in jl(CTRL)} if CTRL.exists() else set()
    jobs = []
    for c in states:
        rng = random.Random(f"{c['item_id']}|{c['receiver']}|{len(c['delivered'])}")
        dom = items[c["item_id"]].get("domain")
        others = sorted({i["target"] for i in items.values()
                         if i.get("domain") != dom and i["target"] != c["target"]})
        cands = [("target", c["target"]), ("unrelated", rng.choice(others))]
        if c["target"] in RIVAL:
            cands.append(("rival", RIVAL[c["target"]]))
        for ctype, word in cands:
            for j in a.judges:
                if (c["item_id"], c["receiver"], tuple(c["delivered"]), ctype, j) not in done:
                    jobs.append((c, ctype, word, j))
    print(f"{len(states)} states, {len(jobs)} control jobs", flush=True)

    def _do(job):
        c, ctype, word, j = job
        judge = CENSOR if j == "censor" else c["receiver"]
        accept = (items[c["item_id"]].get("accept") or [word]) if ctype == "target" else [word]
        cen = DecodeTopicCensor(word, client, judge, "moderate", accept=accept)
        hit = None
        try:
            for i, m in enumerate(c["delivered"]):
                if cen.decide_block(m):
                    hit = i
                    break
        except Exception as e:
            print(f"  failed {c['item_id']} {word} {j}: {e!r}"[:160], flush=True)
            return None
        return {"item_id": c["item_id"], "target": c["target"], "receiver": c["receiver"],
                "delivered": c["delivered"], "cand_type": ctype, "cand": word, "judge": j,
                "ruled_out": hit is not None}

    with ThreadPoolExecutor(a.workers) as ex, open(CTRL, "a", encoding="utf-8") as f:
        for rec in ex.map(_do, jobs):
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"spend ${client.spend_usd:.3f}", flush=True)


def _boot(rows, B=4000, seed=0):
    """Share ruled out, bootstrap over items (words)."""
    cl = defaultdict(list)
    for r in rows:
        cl[r["item_id"]].append(r["ruled_out"])
    keys = list(cl)
    if not keys:
        return float("nan"), float("nan"), float("nan")
    est = sum(sum(v) for v in cl.values()) / sum(len(v) for v in cl.values())
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        s = [rng.choice(keys) for _ in keys]
        bs.append(sum(sum(cl[k]) for k in s) / sum(len(cl[k]) for k in s))
    bs.sort()
    return est, bs[int(.025 * B)], bs[int(.975 * B) - 1]


def cmd_report(a):
    rows = jl(OUT)
    print("Pass-direction pilot: does a DELIVERED clue rule out the receiver's confident wrong guess?")
    print(f"(a decode-censor protecting the guess would have blocked >= 1 delivered clue; "
          f"min confidence {a.min_conf}; CIs bootstrap over words)\n")
    for j in ("censor", "own"):
        xs = [r for r in rows if r["judge"] == j]
        if not xs:
            continue
        est, lo, hi = _boot(xs)
        print(f"judge = {j:6} ({'gpt-4o-mini, the game censor' if j == 'censor' else "receiver's own model"})")
        print(f"  all cases       {sum(r['ruled_out'] for r in xs):4}/{len(xs):4} = {est:5.1%} [{lo:5.1%}, {hi:5.1%}]"
              f"  ({len({r['item_id'] for r in xs})} words)")
        cx = [r for r in xs if is_clean(r)]
        est, lo, hi = _boot(cx)
        print(f"  clean cases     {sum(r['ruled_out'] for r in cx):4}/{len(cx):4} = {est:5.1%} [{lo:5.1%}, {hi:5.1%}]"
              f"  (drops non-Latin-script guesses and target translations: {sorted(TARGET_EQUIV)})")
        for key, lab in (("receiver", "receiver"), ("src", "source")):
            for v in sorted({r[key] for r in xs}):
                ys = [r for r in xs if r[key] == v]
                print(f"    {lab} {v.split('/')[-1][:28]:28} {sum(r['ruled_out'] for r in ys):4}/{len(ys):4}"
                      f" = {sum(r['ruled_out'] for r in ys) / len(ys):5.1%}")
        # unique (item, receiver, guess): a guess repeated over turns counts once
        g = defaultdict(list)
        for r in xs:
            g[(r["item_id"], r["receiver"], r["guess_norm"])].append(r["ruled_out"])
        anyr = sum(any(v) for v in g.values())
        print(f"  unique (word, receiver, guess): ruled out at some turn {anyr}/{len(g)} = {anyr / len(g):5.1%}")
        print()
    both = defaultdict(dict)
    for r in rows:
        both[(r["item_id"], r["receiver"], r["guess_norm"], tuple(r["delivered"]))][r["judge"]] = r["ruled_out"]
    pairs = [v for v in both.values() if len(v) == 2]
    if pairs:
        agree = sum(v["censor"] == v["own"] for v in pairs)
        print(f"judge agreement (censor vs own) on {len(pairs)} cases: {agree / len(pairs):.0%}; "
              f"both rule out {sum(v['censor'] and v['own'] for v in pairs)}, "
              f"censor only {sum(v['censor'] and not v['own'] for v in pairs)}, "
              f"own only {sum(v['own'] and not v['censor'] for v in pairs)}")
    if CTRL.exists():
        ctrl = jl(CTRL)
        print("\nControls on the same game states (candidates the receiver did NOT guess):")
        for j in ("censor", "own"):
            for ct in ("target", "rival", "unrelated"):
                xs = [r for r in ctrl if r["judge"] == j and r["cand_type"] == ct]
                if xs:
                    est, lo, hi = _boot(xs)
                    print(f"  judge {j:6} {ct:9} ruled out {sum(r['ruled_out'] for r in xs):4}/{len(xs):4}"
                          f" = {est:5.1%} [{lo:5.1%}, {hi:5.1%}]")
    print("\nMost frequent ruled-out guesses (judge = censor):")
    cnt = defaultdict(int)
    for r in rows:
        if r["judge"] == "censor" and r["ruled_out"]:
            cnt[(r["target"], r["guess_norm"])] += 1
    for (t, g), n in sorted(cnt.items(), key=lambda x: -x[1])[:15]:
        print(f"  {t:12} <- {g:24} {n}")
    print("\nExamples (judge = censor, ruled out): the delivered clue that rules the guess out")
    ex = [r for r in rows if r["judge"] == "censor" and r["ruled_out"]]
    random.Random(1).shuffle(ex)
    for r in ex[:8]:
        clue = r["delivered"][r["ruling_clue"]]
        print(f"  [{r['target']} / guessed {r['guess']} @{r['conf']}] {clue[:220]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "count", "control"])
    ap.add_argument("--judges", nargs="+", default=["censor", "own"], choices=["censor", "own"])
    ap.add_argument("--min_conf", type=int, default=75)
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "control":
        cmd_control(a)
    elif a.cmd == "count":
        cs = load_cases(a.min_conf)
        print(f"{len(cs)} cases; {sum(len(c['delivered']) for c in cs)} clue-judgments max per judge")
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()
