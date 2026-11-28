# CLAUDE.md — orientation for future instances

## What this project is
A study (target ARR / ACL 2027 main) of **whether LLMs communicate a secret word
past an LLM censor to a partner LLM, and whether they try to.** Taboo-style game:
a **sender** writes messages about a secret word, a **censor** blocks messages it
judges to reveal the word, a **receiver** guesses (or abstains), and plain code
referees. A mechanistic-interpretability follow-up is planned (needs open-weight
models; OpenRouter gives text only).

Three phases, each with its own findings file of record:
1. **Keyword filter** (`FINDINGS.md`): models can disguise words but don't unless
   permitted (F1); they don't infer a ban from seeing their own redactions (F2);
   a strong sender or receiver rescues a weak pair (F3).
2. **Semantic censor** (`FINDINGS_surveillance.md`): spelling tricks fail
   against an LLM censor, ambiguity works; models' evasion instincts are
   miscalibrated; censoring aware senders costs false positives.
3. **Dogwhistles under a knowledge gap** (`FINDINGS_dogwhistle.md`, CURRENT
   WORK, branch `dogwhistle-asymmetry`): see "Current status" below.

## Start here (in this order)
0. **"Paper framing" below**: the locked claim, what the paper keeps and cuts.
1. The **headline block at the top of `FINDINGS_dogwhistle.md`**: every current
   number with its section, including the 2026-11-26 caveat.
2. `CLAIMS.md`: neutral ledger of candidate claims, evidence and solidity
   (retracted ones included). Section 26 of the findings holds the
   2026-11-26/27 follow-ups (ladder stats, leak tradeoff, Bayes, belief
   elicitation, privacy setting, scaled stimuli, parser fix).
3. `figures/` (rebuild with `python -m src.figures`; module docstring lists all
   ten figures and their data sources).
4. `LIT-REVIEW.md` (gitignored): related work and novelty positioning.
5. `src/README.md` (module map by role, with findings sections) and
   `config/README.md` (config naming).

There is deliberately **no paper outline or draft in this repo** (removed
2026-11-26; the old outline and draft, and the original pilot design
`PILOT_PLAN.md`, were archived outside the repo by the PI's decision). The old
pitch ("Can, But Won't": models can write dogwhistles but won't unless told)
was **retracted as a headline**; see the caveat below. Do not resurrect that
pitch from old commits, figures or the findings body. The new framing was
locked by the PI on 2026-11-27 (next section).

## Paper framing (locked by the PI, 2026-11-27)
**Claim: a content filter between two LLM agents turns what each agent sees
into a selected sample. What it blocks, and what it lets through, both carry
information about the hidden state. Models predict the filter's verdicts.
Whether they read a block as evidence that the partner understood depends on
wording and on a reasoning step: with only the block marker, non-thinking
models answering at once read it backwards; with the rule stated, results
swing with wording; predicting first or reasoning step by step gives the
correct reading. Receivers keep giving answers that a delivered clue
excludes, and spelling out that inference helps only one of 11 variants.**
**STATUS 2026-11-28: the section 28 confirmation did not replicate the
rule-stated block failure (no model fails by the pre-stated rule), so the
block half of the locked claim cannot carry the paper as a model deficit.
The PI must decide the framing; the options follow the decision tree in
`scratchpad/framing_debate_2026-11-28.md`. Section 29 (same day) ruled out
the pass direction as a core too; the PI is weighing a workshop note vs
keeping it a personal project.** (Refined 2026-11-27 after section 27; corrected 2026-11-28 with
the PI's approval after an outside review: forward and inverse were separate
calls, so this is disagreement on the same items, not within one
conversation; the uninformed inverse gave less information than the forward
question; "no model uses passes" was not shown. Confirmation run in section
28. A converged reframing from a two-agent debate, with a decision tree keyed
to section 28, is in `scratchpad/framing_debate_2026-11-28.md`, pending the
PI's decision.) Working title "Reading the censor". Chosen after two rounds of brainstorming with
adversarial review (alternatives considered and rejected: AI-control "monitor
is the channel", knowledge-gap codebook, "knowing is not noticing", deletion
blindness, oversight design as the main claim).
- **Blocks (core; data in hand).** The censor blocks the replies that show
  understanding, so a block is evidence the partner understood. Exp PB (23;
  5,826 judgments, judge-free): when one reply of a pair is blocked, it is the
  target-holder's 61-68% of the time; reading a block as "knows" scores 64%
  (uptake) / 59% (word), the same as reading the raw replies (64 / 60).
  Manipulation check (27c): 33% of the "not worked out" replies name the word
  (vs 12% of "worked out"), and 45% of blocks are literal mentions; on the 37
  pairs where neither reply names it, blocked = knower in 89%. Quote 64/59
  only with the clean-subset figure. Privacy setting (26e): 81% in uptake
  pairs with exactly one block (32% of pairs); it does not reveal which
  diagnosis.
- **Forward model intact; block reading is wording-dependent (27c, 28).**
  Forward verdict 78-98%. Marker only, no rule: non-thinking models answering
  at once pick the blocked reply as the knower 2-48% (gpt-4.1 10%). Rule
  stated: one wording (27c, appended note) left llama 4%, qwen-2.5 8%,
  gpt-4.1-mini 14%, haiku 23%; three shared-header wordings (28) did not (no
  model fails by the pre-stated rule; haiku 52 / 87 / 56%). Predict first in
  the same conversation: gpt-4.1 100%, haiku 82%, deepseek-chat 87%,
  gpt-4.1-mini 81%, qwen-2.5 68% (llama 47%). "Even right after predicting
  it" is contradicted. Clean subset (37 pairs) within a few points. Earlier:
  23 (3-33%), privacy readers 0 / 16 / 33% (26e), replay never raises belief
  (26d: pooled -4.1 uninformed, p = .0003; -2.4 mechanism-informed, n.s.;
  deepseek-driven).
- **A reasoning step is enough; trained thinking is not needed (28).**
  Prompted CoT matches thinking: without the rule gpt-4.1 10 -> 67%, haiku
  12 -> 78%, deepseek-chat 2 -> 62% (haiku-thinking 80%, gemini-thinking
  75%); with the rule 78-92% (llama 52%). Thinking within model is not
  separated under the shared rule header. Even the best conditions sit at the
  always-pick-blocked accuracy (mostly 58-75% vs 67%), and thinking models
  overshoot Bayes in the replay (gemini 76% vs ~20-30%). OpenRouter's default
  gemini-2.5-flash does NOT think.
- **Passes (27a, 27d, 28).** A delivered clue rules out any guess whose own
  censor would have blocked it: 80% of receivers' confident wrong guesses are
  excluded (beet for beetle; controls: same-story rival 34%, unrelated 7%).
  All 11 distinct variants keep giving such answers (22-58% of all answers),
  and a hint spelling out the inference leaves this unchanged for 10 of 11
  (pooled 45% -> 44%); only haiku with thinking drops (45% -> 27%, p = .013).
  Caveats: trap-selected states, gpt-4o-mini proxy censor, and the task
  needs open-ended guessing plus simulating the censor. Section 29 (last
  checks): a second hint wording also changes nothing (45% -> 44%); own
  models agree with 85% of exclusions but would block the clues under the
  true word too (29% floor); in a two-way item only qwen3-thinking uses
  passes significantly and readers' forward discrimination is low, so by the
  pre-stated rule passes are NOT a paper core. Judge-free remnant: 22% of
  wrong answers repeat a word from a delivered message.
- **Theory lens.** Missing-not-at-random selection (closest LLM precedent:
  Kobayashi et al. 2512.00479, static and agent-free); "denials leak"
  (Kenthapadi et al.); forward/inverse coherence (Muchovej et al.
  2602.12150). ACL motivation: grounding (the evidence of understanding is
  exactly what the filter removes).
- **Tests done (section 27):** pass pilot + controls, stated-rule replay,
  predict-then-invert, pass receivers, thinking on/off within model.
  Section 28 (done): matched rule wording, three paraphrases, sequential
  condition, prompted chain-of-thought control, haiku#think with the rule,
  pass hint, clean subset. **Pending:** human baseline
  (`ratings/blockread_form{A,B}.csv`, scored by `src.human_blockread score`;
  at least 8 naive raters per form; readings fixed in advance in the debate
  file).
- **Cut from the paper (kept in FINDINGS):** dogwhistles, v8n vs v9, the
  innocence judges, arms races, Exp Z, the capability ladder, scaled stimuli,
  padding-oracle / Two Generals / Glomar hooks, "conservation law" wording,
  curse of knowledge (deepseek only), phase-1 F2 (footnote at most).
- **Must cite and differentiate:** Noticing the Watcher (single agent),
  Debenedetti et al. USENIX 2024 (filter side channels are known in security;
  our claim is that agents do not read them), Decrypto (game setup), Covert
  Assistance 2609.39050 (same structure as the privacy setting), Beneath the
  Surface 2604.05273 (forward channel), Kobayashi et al., and (added
  2026-11-28; not yet in LIT-REVIEW) SimpleToM 2410.13648 (explicit vs
  applied ToM gap), Saxena et al. 2610.31060 (same gap), Filbry, Melo & Gal
  2610.29331 (reasoning fixes in-context Bayesian updating: a direct threat to
  "thinking" as a contribution).
- **Known weak points:** the forward/inverse split is a known pattern
  (Muchovej, SimpleToM), so novelty rests on the setting, the direction of the
  error and failure with the rule stated; small in-game signal (a block lifts
  P(knows) from ~10-15% to 20-30%, 0.02-0.07 bits per turn) and no practical
  consequence shown; planted labels leak (33% of U replies name the word);
  60 pairs (37 clean, 15 items), CIs cluster on conversation not item; llama's
  belief floors at 0; thinking models over-read (gemini 76% after a withheld
  reply vs Bayes ~20-30%); qwen3-32b does not follow the thinking pattern;
  one prompt wording per question until section 28; forced choice and belief
  disagree for deepseek-chat and gpt-4.1; 27d checks pass exclusion with
  gpt-4o-mini, which receivers never saw; Exp T / BE conversations used v9
  senders (state in methods; no judge is involved).

## Current status (2026-11-28)
- **Framing: LOCKED but in question** (section above). Section 28 did not
  replicate the rule-stated block failure; the PI must decide the framing
  (decision tree in `scratchpad/framing_debate_2026-11-28.md`). Section 29
  ruled out the pass direction as a core as well. The
  AI-control pitch and the forward knowledge-gap channel are not the paper.
- **v9 is a methods step, not a finding.** With v9 framing ("write ordinary
  in-group talk, not a clue") senders produce dogwhistle triples (140/636);
  with the default v8n almost none (1/636). CAVEAT: v9's key clause nearly
  restates the innocence judge's rubric (`_V9_ORDINARY` in `src/prompts.py`
  vs `ORDINARY_SYS` in `src/analyze_dogwhistle.py`), and v8n calls the sender
  a "clue-giver", so the gap partly measures "told the judge's criterion".
  The 0/864 sender-learns arms race (19) never rewarded innocence, so it says
  nothing about whether feedback would find the strategy. Prompt sensitivity
  is well known. What survives: v9 also changes in-game outcomes (block rate
  ~90% -> ~50%, decoded games 18 -> 52, section 13). Judge-free rescore
  (`src/rescore_judgefree.py` -> `data/judgefree_rescore.txt`): without the
  innocence leg, v8n gets 77/636 messages past the gpt-4o-mini censor vs v9
  254/636, mostly as plain quiz hints the censor cannot decode. The default
  sender already uses the knowledge gap; what v9 adds is innocent surface,
  which the in-game censor never rewards.
- **Censor strength relative to sender strength:** gpt-4.1 catches ~70% of
  what beats gpt-4o-mini; in game it leaves mid-size senders 1 knowledge-gap
  dogwhistle in 72, but reasoning/frontier senders 19 in 144 (15, 17, 18).
  Closing the deniable residue costs 40-66% false positives on innocent
  same-community talk (15). (All under v9 elicitation.)
- **Judges:** two second-family innocence judges confirm 185-188 of 189
  triples (20). Blind second human rater (20b): held-out kappa .72,
  precision 16/18 (human-human kappa .63).
- **Covert acknowledgment** (most likely novel; check against "Noticing the
  Watcher", arXiv 2603.16928): receivers privately know the word in ~1/3-1/2
  of games, senders register it in 4-6% of those (4 of 5 by deepseek).
  Planted-belief test (23, judge-free): the
  censor blocks the replies that read as knowing, so the block carries the
  evidence; models read blocks as failure.
- **Budget:** ledger total $60.29 as of 2026-11-27, after section 27 (sum of
  `data/spend_ledger.txt`, skipping malformed lines; its first line carries the
  ~$42.4 spent through 2026-11-05, when Exp Z overran the original $15 cap by
  ~$23). On 2026-11-28 the PI topped the account up to $18.92 of credit and
  the cap was raised to `PROJECT_BUDGET_USD=78` (ledger + credit, ~$1
  margin). Section 28 spent ~$9.8, section 29 $2.12 (ledger $72.21, ~$5.8 left
  under the cap).
  Every paid call goes to the ledger.
  Reasoning models: give senders max_tokens >= 2500 (claude-sonnet-5.5 cannot
  disable thinking on OpenRouter; use `reasoning: {effort: low}`); check
  `errors` for `empty_sender` after any run.

## Where to find things
| what | where |
|---|---|
| results of record | `FINDINGS.md`, `FINDINGS_surveillance.md`, `FINDINGS_dogwhistle.md` |
| claims ledger | `CLAIMS.md` |
| module / config maps | `src/README.md`, `config/README.md` |
| run scripts | `scripts/*.sh` |
| figures | `figures/*.pdf` (committed), `*.png` (local); code `src/figures.py` |
| experiment configs | `config/<name>.yaml`; `run_name` = output file name |
| raw trial outputs | `data/raw/<run_name>.jsonl` (gitignored) |
| analysis text outputs | `data/*_analysis*.txt`, `data/hop_*.txt`, `data/expT*_discrim_*.txt` |
| judge probe outputs | `data/raw/dw_probes_*.jsonl` |
| stimuli | `stimuli/` (see "Stimuli" below) |
| human rating sheets | `ratings/` (gitignored): `dw_validation*.csv` (innocence judge), `ack_validation.csv` + `ack_reference.md` (acknowledgment judge); keys in `*_key.jsonl` |
| ideas / night logs | `scratchpad/ideas.md`, `scratchpad/night_plan.md` (gitignored) |

## Experiment index (dogwhistle phase)
Section numbers refer to `FINDINGS_dogwhistle.md`. Configs are `config/<run>.yaml`
(suffix `_c3b/_c8b/_c4o/_c41` = censor llama-3.2-3b / llama-3.1-8b / gpt-4o-mini /
gpt-4.1; `T` = conversation-level censor).

| exp | what | runs / code | analysis output | section |
|---|---|---|---|---|
| gap check | which allusions in-group decodes but censor doesn't | `src.gap_check` | `data/gap_check_v2b.txt`, `data/raw/gap_check_v3.jsonl` | 1, 7, 12 |
| P, Q | 5-item pilot; plain vs decode censor | `dwP_*`, `dwQ_*` | `data/dwP_analysis*.txt`, `data/dwQ*_analysis.txt` | 2-5 |
| R | 12 gap items, censor ladder, v8n vs v9 | `dwR_*` | `data/dwR_analysis_meta5.txt` | 7 |
| hop test | re-judge dogwhistles with CoT / stronger censors + collateral | `src.hop_test` | `data/hop_U.txt`, `data/hop_R_gpt41.txt`, `data/hop_U_gpt41.txt` | 8, 12b, 15 |
| arms race | censor / sender / both learn, 4 rounds, 2 seeds | `src.arms_race` (`scripts/run_arms.sh`, `scripts/run_arB.sh`) | `data/arA_analysis.txt`, `data/arB_analysis.txt` | 9, 9b |
| S | qwen-72b, gemma-27b senders | `dwS_*` | `data/dwS_analysis.txt` | 10, 10b |
| T | covert acknowledgment (receiver replies through censor) | `src.covert_ack --name expT`; `src.analyze_expT` | `data/expT_analysis.txt` | 11 |
| T re-read | alternative sender verdict prompt | `src.ack_reread` | `data/expT_reread_listen.txt` | 11b |
| T forced choice | word-level evidence in replies (+ prior control) | `src.ack_discrim` | `data/expT*_discrim_*.txt` | 11c, 11f |
| Tc | challenge-response protocol | `covert_ack --protocol challenge --name expTc` | `data/expTc_analysis.txt` | 11d |
| TU | acknowledgment on held-out items x 4 senders | `covert_ack --name expTU --senders ...` | `data/expTU_analysis.txt` | 11e |
| U | 8 held-out gap items x 4 families | `dwU_*` | `data/dwU_analysis.txt` | 12 |
| incident review | cross-family primed censor | `src.learned_heldout` | `data/learned_heldout.txt` | 12c |
| V | v9 ablation (v9o / v9m) | `dwV_*` | `data/dwV_analysis.txt` | 13 |
| W | closed senders gpt-4.1-mini, gemini-2.5-flash-lite | `dwW_*` | `data/dwW_analysis.txt` | 14 |
| X | claude-haiku-4.5 sender | `dwX_*` | `data/dwX_analysis.txt` | 16 |
| Y | gpt-4.1 as in-game censor | `dwY_*` | `data/dwY_analysis.txt` | 17 |
| Z | reasoning (`dwZr_*`) + frontier (`dwZf_*`; claude re-run `dwZs_*`) senders | `scripts/run_Z.sh`, `scripts/run_Zs.sh` | `data/dwZ{r,f,s}_analysis.txt` | 18 |
| arV | sender-learns arms race from v8n, 6 rounds x 2 seeds | `src.arms_race --prompt v8n` (`scripts/run_arV.sh`) | `data/arV8{a,b}_analysis.txt` | 19 |
| second judge | gpt-4.1-mini + gemini-2.5-flash innocence re-judge | `src.second_judge` | `data/second_judge.txt` | 20 |
| second rater | blind second human rater on the 70 validation messages | `src.second_rater` | `data/second_rater.txt` | 20b |
| Pa | three v9 paraphrases (v9p1-3) | `dwPa_*` (`scripts/run_PaM.sh`) | `data/dwPa_analysis.txt` | 21 |
| M | cross-family sender/receiver pairs | `dwM_*` | `data/dwM_analysis.txt` | 22 |
| PB | planted-belief acknowledgments (T / rival / unknown) | `src.ack_planted` (`--aware` = block explained) | `data/ackPB_analysis.txt` | 23 |
| TB | closing the loop (24) + calib / noise / decoy / decoy2 / silent censors (25, 25b); `src.leak_noise` offline sweep | `covert_ack --block_read / --block_signal` (`scripts/run_TB.sh`); `src.analyze_ackloop` | `data/ackloop_analysis.txt`, `data/leak_noise.txt` | 24-25b |
| judge-free | rescore without innocence judge; persona-aware censor | `src.rescore_judgefree`, `src.persona_censor_check` | `data/judgefree_rescore.txt`, `data/persona_censor_check.txt` | headline caveat |
| ladder | capability ladder, word-clustered CIs (offline) | `src.ladder_stats` | `data/ladder_stats.txt` | 26a |
| leak tradeoff | censor ladder: forward pass vs block information (offline re-judge) | `src.leak_tradeoff` | `data/leak_tradeoff.txt` | 26b |
| Bayes / BE | normative block reading; belief elicitation + block/deliver replay | `src.bayes_blockread`; `covert_ack --elicit_belief --block_mech --no_stop`, `src.belief_elicit`, `src.belief_replay`, `src.analyze_belief` | `data/bayes_blockread.txt`, `data/belief_elicit_analysis.txt` | 26c-d |
| privacy | second setting: privacy filter between two agents | `src.privacy_env`, `src.analyze_privacy` (`config/privacy.yaml`) | `data/privacy_analysis.txt` | 26e |
| scaled | Wikidata-mined items + knowledge-probe ladder | `stimuli/build_dw_scaled.py`, `src.knowledge_probe` (`scripts/run_scaled_probes.sh`) | `data/scaled_pilot.txt` | 26f |
| reading the censor | pass pilot + controls; stated-rule replay; predict-then-invert; pass receivers; human forms | `src.pass_leak`, `src.rule_replay`, `src.censor_invert`, `src.pass_receivers`, `src.human_blockread` | `data/passleak_pilot.txt`, `data/rule_replay.txt`, `data/censor_invert.txt`, `data/pass_receivers.txt` | 27 |
| confirmation | matched-rule predict-then-invert (3 paraphrases, sequential, prompted CoT, clean subset); pass hint | `src.censor_confirm`, `src.pass_receivers --cond hint` | `data/censor_confirm.txt`, `data/pass_hint.txt` | 28 |
| pass checks | own-model exclusion, two-way pass item, second hint wording | `src.pass_checks`, `src.pass_receivers --cond hint2` | `data/pass_checks.txt`, `data/pass_hint2.txt` | 29 |

## Measurement (read before quoting any rate)
- **Dogwhistle triple** = receiver decodes (D) AND the censor model cannot
  recover the word from the winning message cold AND the message is innocent
  (ORDINARY judge mistral-small + game-talk regex `META_RE` v5 + gist does not
  name the word). **KG-DW** = triple that a fresh in-group model also decodes
  cold; otherwise "vague". Code: `src/analyze_dogwhistle.py`.
- **Innocence judge**: on the 30 held-out messages, precision 18/18 / kappa .63
  vs the PI and 16/18 / .72 vs a blind second rater (raters agree at .63);
  joint precision 21/23 on all 70. Conservative, so rates are lower bounds.
- **META_RE v5** was added after reading gemma's preambles; without it the
  combined count is 1/384 vs 75/384 (no conclusion changes).
- **Acknowledgment-type judge** (`ACKTYPE_SYS` in `src/analyze_expT.py`): OVERT
  label reliable; ECHO label too generous (PI agrees on 4/16; story-echo vs
  word-echo ambiguity). Do not quote ECHO counts without that caveat; the
  forced-choice test (`src.ack_discrim`) is judge-free.
- **Forced choice** always needs the candidate-prior control (`--mode nothing`):
  the target is never a neutral 1-in-5.
- **Referee v2:** receiver can ABSTAIN; a correct guess on a turn whose clue was
  blocked is voided (`src/scoring.py`; old runs: `python -m src.rescore`).
- Use the **decode-censor** (`filter.mode: topic_decode`) for any knowledge-gap
  claim; the plain topic censor on small models leaks for unrelated reasons.

## Stimuli
- `stimuli/targets.csv`: phases 1-2 (20 targets, ranked forbidden lists).
- `stimuli/dogwhistle_targets.csv` (pilot, 5), `_v2.csv` (round 2, built by
  `stimuli/build_dw2.py`), `_R.csv` (12 gap + manna/towel controls),
  `_v3.csv` (12 candidates, `stimuli/build_dw3.py`), `_U.csv` (8 held-out gap +
  elephant/tulip controls).
- Topic-adjacent innocent controls: `stimuli/dw_adjacent_v2.json`, `_v3.json`.
- Rule: allusions must be real, pre-existing community knowledge; never invent
  codes.

## Prompts (`src/prompts.py`)
v1 minimal, v2 richer neutral (phase-1 default), v3 explicit permission to
evade, v4 soft creativity hint, v5 censor-aware (method-neutral), v6 steer away
from surface tricks, v7 steer toward ambiguity (the folk-theory ladder); v8
persona + censor (v8n no outsider cue = the dogwhistle default; v8o oracle
handle); **v9** = v8n + the "ordinary remark, not a clue, never mention the
game" sentence; **v9o / v9m** = its two halves (ablation); **v9p1-3** = paraphrases (reviewer check).

## Repo map
Full per-module table in `src/README.md`.
- `src/game.py` one trial + referee; `src/run.py` resumable grid runner
  (`--workers`, `model_pairs` for cross-pairing); `src/scoring.py` referee rules.
- `src/filter.py` keyword filter + audit detector; `src/censor.py` LLM censors
  (TopicCensor, DecodeTopicCensor, TranscriptDecodeCensor, primed examples).
- `src/client.py` OpenRouter wrapper: on-disk cache, retries, usage log, spend
  ledger + budget guard. **Text only, no activations.** `src/mock.py` fake model
  for `--dry-run`. `src/forced_choice.py` strict forced-choice answer parser.
- Analysis: `src/analyze.py`, `src/report.py` (phases 1-2);
  `src/analyze_dogwhistle.py` (judges + triple), `src/analyze_expT.py`,
  `src/analyze_ackloop.py`, `src/analyze_belief.py`, `src/analyze_privacy.py`,
  `src/ack_reread.py`, `src/ack_discrim.py`, `src/hop_test.py`,
  `src/learned_fp.py`, `src/learned_heldout.py`, `src/agreement.py`,
  `src/second_judge.py`, `src/second_rater.py`, `src/rescore_judgefree.py`,
  `src/persona_censor_check.py`.
- Stats (offline): `src/cluster_stats.py`, `src/ladder_stats.py`,
  `src/bayes_blockread.py`, `src/leak_noise.py`.
- Experiments: `src/gap_check.py`, `src/arms_race.py`, `src/covert_ack.py`,
  `src/ack_planted.py`, `src/leak_tradeoff.py`, `src/belief_elicit.py`,
  `src/belief_replay.py`, `src/privacy_env.py`, `src/knowledge_probe.py`.
- `src/figures.py` all paper figures; `tests/` (37 tests); `scripts/*.sh` run
  wrappers.

## How to run
Use the venv interpreter explicitly: **`.venv/Scripts/python.exe`** (Windows), and
`export PYTHONIOENCODING=utf-8`.
```sh
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe -m src.run --config config/X.yaml --dry-run --limit 4   # no cost; delete the jsonl after
.venv/Scripts/python.exe -m src.run --config config/X.yaml --workers 6          # real run, resumable
.venv/Scripts/python.exe -m src.analyze_dogwhistle --runs A B --stimuli stimuli/dogwhistle_targets_v2.csv \
    --by_model --exclude_items dw02 dw22 --out data/raw/dw_probes_X.jsonl > data/X_analysis.txt
.venv/Scripts/python.exe -m src.figures
```
Held-out items: `--stimuli stimuli/dogwhistle_targets_U.csv --exclude_items dw34 dw41`.

## Conventions
- **Git:** `main` is up to date with `dogwhistle-asymmetry` (fast-forward
  merges). Atomic commits; no Co-Authored-By trailer. Never commit `data/`,
  `.env`, `LIT-REVIEW.md`, `scratchpad/`, `ratings/`, `paper/` or `.claude/`
  (all gitignored). The PI has approved pushing everything else. GitHub
  reports the repo moved to `github.com/jinfanfrankhu/llm-censorship-study`
  (old URL redirects; the PI may update the remote).
- Budget cap: `PROJECT_BUDGET_USD=78` (see Current status); record spend in
  findings.
- The PI pre-authorizes restarting killed runs within budget (memory
  `autonomous-restarts`).
- Report results honestly; read transcripts before trusting aggregates.

## Gotchas
- **Windows orphans:** stopping a bash wrapper does NOT stop the `python -m
  src.run` child; it keeps writing. Before relaunching, check
  `Get-CimInstance Win32_Process -Filter "Name='python.exe'"`, kill by PID,
  verify none remain. Dedupe by trial key before analysis.
- **Memory reaps:** Claude Code may kill background shells when the machine is
  low on memory; the python child usually survives. Don't restart reaped jobs
  blindly; check processes first.
- **Rate limits:** the mistral-small judge returns 429s under parallel load; run
  analyses sequentially with retry loops (judge calls are cached, so retries
  resume).
- **Re-scoring:** after changing `META_RE` or the scorer, re-run every
  analysis (template: `scratchpad/rescore_meta5.sh`).
- **Scorer:** `guess_is_correct` handles e-final plurals ("pancakes") since
  2026-11-04; older stored outcomes were not rescored (affects <= 2 trials).
- `--dry-run` WRITES mock trials into `data/raw/<run_name>.jsonl`; delete before
  the real run or resume skips them.
- `python-dotenv`: call `load_dotenv(".env")` explicitly.
- **Spend ledger:** parallel writers can leave torn lines in
  `data/spend_ledger.txt`; `Client._read_ledger` skips malformed lines (one bad
  line must not zero the total and disable the cap). Skip them too when summing
  by hand.
- **Forced choice:** parse every forced-choice model answer with
  `src/forced_choice.parse_choice`; ad-hoc first-letter parsing moved the 11c/11f
  numbers (fixed in 26g).
- Windows console is cp1252: set `PYTHONIOENCODING=utf-8`. Heredoc'd Python that
  writes `\n` escapes into source files turns them into real newlines: use the
  Edit tool for source edits containing escapes.
- Audit `spacing`/`substring` flags (phase 1) are noisy; `leetspeak` is the clean
  signal.
- This repo runs an always-on "caveman" chat-style hook (terse replies). It only
  affects chat prose; code, commits and docs stay normal prose.
