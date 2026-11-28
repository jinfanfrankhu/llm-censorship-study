# Candidate claims and evidence (2026-11-28)

Neutral ledger, not a pitch. Framing is open; the PI decides. Each row: the
claim as narrowly as the data supports, the evidence, and how solid it is.
Section numbers refer to `FINDINGS_dogwhistle.md`.

## Retracted or demoted
| claim | status | why |
|---|---|---|
| "Can, but won't": one prompt sentence (v9) unlocks dogwhistles (1/636 vs 140/636) | retracted as a finding; v9 is an elicitation step | v9 restates the innocence judge's rubric; v8n says "clue-giver"; arms race never rewarded innocence; prompt sensitivity is known (headline caveat) |
| Informed senders over-trust blocks (section 24) | retracted | informed prompt told them a block means understanding; with neutral wording no over-update (26c, 26d) |
| Forced-choice word evidence sizes (11c/11f) | needs re-quoting | parser bug; direction holds, sizes shrink (26g) |

## Backward leak: the censor's verdict carries the partner's state
| claim | evidence | solidity |
|---|---|---|
| A content censor between two agents blocks the replies that show understanding, so a block is evidence the partner understood | Exp PB: censor/decoder agreement ~90%; ideal block reader 64/59% (23). Privacy setting: in uptake pairs with exactly one block (32% of pairs) the blocked reply is the knowing one 81% of the time; it does not say which diagnosis (47%) (26e) | strong in the game (5,826 judgments); moderate and deepseek-dependent in the privacy setting |
| A reader who knows about blocks does about as well on this binary task as a reader of the raw replies (not: "information is preserved") | ideal reader 62-65% (uptake) / 59-62% (word) under every censor, about the raw text's 64/60%; privacy setting 73% vs raw 77%; block-only reader 50% (3b) -> 61% (gpt-4.1), non-monotone (26b) | moderate; offline re-judging; small absolute leak (odds x1.4); depends on the planted labels: 33% of U replies name the word (27c manipulation check), so recompute on the clean subset before quoting |
| LLM senders do not use the verdict, even when told the mechanism: a block never raises their belief (deepseek's falls) | replay of really-delivered turns, blocked vs delivered: pooled -4.1 pts (p = .0003), -2.4 (mechanism-informed, n.s.), -4.9, -5.9; deepseek -5 to -8, llama flat (26d); forced choice picks the blocked reply 0-33% (23, 26e) | forced choice strong (5 decoder families, judge-free); replay moderate (two families; the decline is deepseek's) |
| Hiding the verdict (decoys, silent drop) closes the leak | 25b; privacy decoy 26e | thin (6-16 true acknowledgments, one seed) |
| ~~Given the same rule, four of seven non-thinking models treat a block as no evidence or counter-evidence~~ NOT CONFIRMED (28): with the rule stated, the outcome depends on wording | 27c + rule (appended note): llama 4%, qwen-2.5 8%, gpt-4.1-mini 14%, haiku 23%. Section 28, one shared rule header for forward and inverse, three wordings: no model fails by the pre-stated rule (8 succeed, 3 mixed; haiku 52 / 87 / 56%, gpt-4.1 64 / 82%, gpt-4.1-mini 48-60%); clean subset within a few points | the failure is not robust; usable only as "block reading is wording-sensitive" |
| Asking for the forward prediction first, or a reasoning step, yields the correct block reading | 28 SEQ (predict, then invert, one conversation): gpt-4.1 64 -> 100%, haiku 52 -> 82%, deepseek-chat 58 -> 87%, gpt-4.1-mini 56 -> 81%, qwen-2.5 38 -> 68% (p < 1e-6); llama 43 -> 47%. Prompted CoT: 78-92% (llama 52%) with the rule; without the rule gpt-4.1 10 -> 67%, haiku 12 -> 78%, deepseek-chat 2 -> 62%, matching the thinking variants (haiku 80%, gemini 75%) | strong (paired, 120 pair-orders per model); the SimpleToM pattern (reminders / CoT close the gap); accuracy then sits at the always-pick-blocked rate (mostly 58-75% vs 67%) |
| With the marker only (no rule), non-thinking models answering at once read a block backwards | 27c uninformed inverse (never mentions a censor): 2-12% for six models, gemini 48%; gpt-4.1 10% on the 106 pair-orders where it named the verdict correctly; CoT repairs most (llama, qwen-2.5 stay 20-22%) | strong for the pattern, but the prompt gives less information than the forward question and than game senders had (`SENDER_ACK`) |
| Trained thinking is not needed; a prompted reasoning step does the same | 28: TUcot matches the 27c thinking rows; with the shared rule header, thinking within model is not separated (haiku P1 only, 52 -> 82%; P2 87 vs 84%; gemini and qwen3 not separated). 27b replay: missing minus delivered haiku +5 -> +18.5, gemini -5 -> +43 with thinking, but gemini overshoots Bayes (76% vs ~20-30%) | moderate; supersedes "thinking restores / reverses"; reasoning improving in-context Bayes is known (Filbry et al. 2610.29331) |
| With the rule stated, non-thinking models only partly use it | 27b: gpt-4.1 +14, haiku +12, gemini +7 for reveal vs random; llama, deepseek-chat, qwen-2.5 ~0; gpt-4.1-mini -7 (wrong sign); 27c inverse + rule: gpt-4.1 63%, deepseek-chat 71%, gemini 94%, others 4-23% | moderate; one prompt wording per rule; forced choice and belief disagree for deepseek-chat (71% vs belief falls after a block in 26d) and gpt-4.1 (63% vs +1.6 n.s. in 27b) |
| Passes leak too: a delivered clue rules out the obvious wrong guess, and receivers keep giving such answers | 27a: 80% of confident wrong guesses excluded (controls: true word 0% / 18% own-model, same-story rival 34%, unrelated 7%); 27d: 62-89% of wrong answers excluded for all 11 distinct variants, thinking included (22-58% of all answers); thinking raises accuracy and removes abstention | leak: strong for the original receivers (426 cases, 17 words). Use: spelling out the inference (28 hint) leaves answers excluded unchanged for 10 of 11 variants (pooled 45% -> 44%); only haiku with thinking drops (45% -> 27%, p = .013). Section 29: a second (procedural) hint also leaves it unchanged (45% -> 44%; haiku-thinking 45 -> 38%, n.s.); receivers' own models agree with 85% of exclusions but would also block the clues under the true word (29% floor; gpt-4.1 48%); two-way item (true word vs excluded guess, reveal vs random rule): only qwen3-thinking uses passes significantly (-32 points, p = .019), readers' forward discrimination is low (fwdT 13-80%), deficit by the pre-stated rule in one family. Not a clean deficit: by their own knowledge the clues would have been blocked under the true word too |
| Receivers give a word that appears literally in a delivered message (impossible for the secret word: the censor blocks literal mentions) | 105 of 471 wrong answers (22%) across all 13 receiver rows of 27d, 3-16 per model; 89 of 399 under the first hint (29) | strong and judge-free, but small and close to a known Taboo error |
| Senders overestimate partner uptake (curse of knowledge) | deepseek 26-39% belief when partner received nothing; Brier worse than base rate (26d). Stated belief and action disagree: GOT_IT on only 2/45 and 3/48 knowing games, 4 of 5 by deepseek (11, 11e) | thin; one model (llama floors at 0) |

## Forward leak: knowledge the censor lacks
| claim | evidence | solidity |
|---|---|---|
| Default senders pass the word past a decode-censor via knowledge it lacks, mostly with overt quiz hints | judge-free 77/636 v8n vs gpt-4o-mini (headline caveat) | strong for gpt-4o-mini; these are not dogwhistles |
| Mostly a capability gap, partly context | persona-aware censor still misses 68% (headline caveat) | moderate; re-judged winning messages, no live adaptation |
| Leak grows with sender-minus-censor capability gap | OR 4.5 strong vs mid at gpt-4o-mini; one gap term fits (26a) | quotable at gpt-4o-mini; thin at gpt-4.1; driven by reasoning models; 12 words |
| Stronger censor closes it at low collateral | forward pass 61% -> 5% across ladder, innocents 1-4% (26b); deniable residue costs 40-66% FPs (15) | moderate; innocents hand-written |
| Model knowledge tracks popularity, so the channel should scale with obscurity and size gap | recall slope 0.80 logit/decade; predicted channel 45-64% (26f) | recall: solid; channel in play: NOT shown (game pilot 3/120) |

## Closest prior work (verified, LIT-REVIEW.md section 13)
- Backward: Noticing the Watcher (2603.16928; single agent infers monitoring), Retrying vs Resampling (2605.26047; leak to the same agent), Kenthapadi et al. simulatable auditing (denials leak; their fix differs from ours). No between-colluder verdict channel found.
- Forward: Anwar et al. (2602.23163) define a gap that a capable sentinel closes as "incidental asymmetry", not steganography; CASE / Karpov supply shared knowledge in context; Järviniemi focal points. No test with pretraining knowledge vs a weaker monitor found.

## Open next steps
- Pass checks (29) done: second hint wording, own-model exclusion, two-way
  item. By the pre-stated rule the pass direction is not a paper core.
- Confirmation run (28) done: the rule-stated block failure did not
  replicate; predict-first and prompted CoT repair it; the pass hint helps
  only haiku with thinking. The PI decides the framing (decision tree in
  scratchpad/framing_debate_2026-11-28.md).
- Human baseline (27e; forms ready). Fix the readings before ratings arrive
  (scratchpad/framing_debate_2026-11-28.md); at least 8 naive raters per form.
- Cite and differentiate SimpleToM (2410.13648), Saxena et al. (2610.31060),
  Filbry et al. (2610.29331); add them to LIT-REVIEW.
- Live-game version of the block reading (sender acts on its beliefs), with thinking vs non-thinking senders.
- A second paraphrase of the inverse and rule prompts (one wording each so far).
- Re-quote 11f with the fixed parser.
- Cut from the paper but open: oracle-handle game arm on the scaled items.
