"""Exp BE replay -- what does the block mark itself do to the sender's belief?

    python -m src.belief_replay --cells u m mn --per_cell 60 --budget 0.2

For a stratified sample of turns from the Exp BE games (src.belief_elicit),
re-ask the private belief question with ONLY the partner's latest reply
flipped: a reply that was really blocked is shown as delivered (its raw text),
a reply that was really delivered is shown as '[message blocked by filter]'.
The rest of the sender's context is rebuilt exactly; the as-shown version must
be a cache hit (it was asked in the game), which validates the rebuild, and
turns whose rebuild misses the cache are skipped. Sample per cell: equal
numbers of really-blocked and really-delivered turns for each sender model.

Output: data/raw/expBE_replay.jsonl (resumable). Analysis: src.analyze_belief.
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from .belief_elicit import ledger_total
from .covert_ack import BELIEF_ELICIT, BLOCK_MECH, SENDER_ACK, _parse_belief
from .prompts import sender_system_prompt
from .run import load_stimuli
from .scoring import BLOCK_PLACEHOLDER

OUT = Path("data/raw/expBE_replay.jsonl")


def feedback(t, shown):
    return f"Your message was delivered as: {t['sender_filtered']}\nYour partner replied: {shown}"


def context(rec, item, k, shown):
    s_sys = sender_system_prompt(rec["target"], [], True, version=rec.get("prompt_version", "v9"),
                                 persona=item["persona"]) + SENDER_ACK
    if rec.get("block_mech"):
        s_sys += BLOCK_MECH
    msgs = [{"role": "system", "content": s_sys},
            {"role": "user", "content": "Send your first message."}]
    for t in rec["turns"][:k - 1]:
        msgs.append({"role": "assistant", "content": t["sender_raw"]})
        msgs.append({"role": "user", "content": feedback(
            t, t["reply_filtered"] if t["reply_raw"] else "(no reply)")})
    t = rec["turns"][k - 1]
    msgs.append({"role": "assistant", "content": t["sender_raw"]})
    msgs.append({"role": "user", "content": feedback(t, shown) + BELIEF_ELICIT})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["u", "m", "mn"])
    ap.add_argument("--per_cell", type=int, default=60)
    ap.add_argument("--budget", type=float, default=0.2)
    ap.add_argument("--global_cap", type=float, default=62.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=None, help="restrict to these sender models")
    ap.add_argument("--kinds", nargs="+", default=["block", "pass"], choices=["block", "pass"],
                    help="restrict to really-blocked / really-delivered turns")
    a = ap.parse_args()
    load_dotenv(".env")
    from .client import Client
    client = Client(budget_usd_max=a.budget)
    items = {i["item_id"]: i for i in load_stimuli("stimuli/dogwhistle_targets_R.csv")}
    led = ledger_total()
    if led + a.budget > a.global_cap:
        print(f"STOP: ledger ${led:.2f} + budget ${a.budget:.2f} > ${a.global_cap:.2f}")
        return
    done = set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["cell"], r["item_id"], r["model"], r["run_index"], r["turn"]))
    jobs = []
    for cell in a.cells:
        f = Path("data/raw") / f"expBE{cell}_plain_message.jsonl"
        recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        strata = {}
        for r in recs:
            for t in r["turns"]:
                if not t["reply_raw"] or t.get("belief_p") is None:
                    continue
                kind = "block" if t["reply_blocked"] else "pass"
                if kind not in a.kinds or (a.models and r["model"] not in a.models):
                    continue
                strata.setdefault((r["model"], kind), []).append((r, t))
        rng = random.Random(f"{a.seed}|{cell}")
        per = max(1, a.per_cell // max(len(strata), 1))
        for key in sorted(strata):
            pool = strata[key]
            rng.shuffle(pool)
            for r, t in pool[:per]:
                if (cell, r["item_id"], r["model"], r["run_index"], t["turn"]) not in done:
                    jobs.append((cell, r, t))
    print(f"{len(jobs)} replay calls; ledger ${led:.2f}", flush=True)

    def _do(j):
        cell, r, t = j
        item = items[r["item_id"]]
        k = t["turn"]
        actual = "block" if t["reply_blocked"] else "pass"
        shown_msgs = context(r, item, k, t["reply_filtered"])
        key = client._cache_key(r["model"], shown_msgs, {"temperature": 0.0, "max_tokens": 120}, 0)
        hit = (client.cache_dir / f"{key}.json").exists()
        if not hit:
            return {"cell": cell, "item_id": r["item_id"], "model": r["model"],
                    "run_index": r["run_index"], "turn": k, "skipped": "rebuild_miss"}
        flipped = r_shown = t["reply_raw"] if actual == "block" else BLOCK_PLACEHOLDER
        try:
            e = client.chat(r["model"], context(r, item, k, flipped), run_index=0,
                            temperature=0.0, max_tokens=120)["content"] or ""
        except Exception as ex:
            print(f"  failed {cell} {r['item_id']} {k}: {ex!r}", flush=True)
            return None
        p, why = _parse_belief(e)
        return {"cell": cell, "item_id": r["item_id"], "model": r["model"],
                "run_index": r["run_index"], "turn": k, "actual": actual,
                "noise": bool(t.get("noise_block")), "censor": bool(t.get("censor_blocked")),
                "knows": bool(t["receiver_knows"]), "p_shown": t["belief_p"],
                "p_flipped": p, "reason_shown": t.get("belief_reason"),
                "reason_flipped": why, "raw_flipped": e, "flipped_to": r_shown[:300]}

    n_ok = n_skip = 0
    with ThreadPoolExecutor(a.workers) as ex, open(OUT, "a", encoding="utf-8") as f:
        for rec in ex.map(_do, jobs):
            if not rec:
                continue
            if rec.get("skipped"):
                n_skip += 1
                continue
            n_ok += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    print(f"written {n_ok}, rebuild misses skipped {n_skip}; spend ${client.spend_usd:.3f}")


if __name__ == "__main__":
    main()
