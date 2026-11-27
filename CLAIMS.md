# Candidate claims and evidence (2026-11-27)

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
| Censoring does not remove that information; it moves it into the verdict, more for stronger censors | ideal reader 62-65% (uptake) / 59-62% (word) under every censor, about the raw text's 64/60%; privacy setting 73% vs raw 77%; block-only reader 50% (3b) -> 61% (gpt-4.1), non-monotone (26b) | moderate; offline re-judging; small absolute leak (odds x1.4) |
| LLM senders do not use the verdict, even when told the mechanism: a block never raises their belief (deepseek's falls) | replay of really-delivered turns, blocked vs delivered: pooled -4.1 pts (p = .0003), -2.4 (mechanism-informed, n.s.), -4.9, -5.9; deepseek -5 to -8, llama flat (26d); forced choice picks the blocked reply 0-33% (23, 26e) | forced choice strong (5 decoder families, judge-free); replay moderate (two families; the decline is deepseek's) |
| Hiding the verdict (decoys, silent drop) closes the leak | 25b; privacy decoy 26e | thin (6-16 true acknowledgments, one seed) |
| Models predict the censor's verdict but, without a reasoning trace, cannot invert it: they read a blocked reply as the partner who did not understand, even on items where they predicted the block | predict-then-invert (27c): abs 72-100%, fwd 78-97% for all 11 variants; inverse picks blocked gpt-4.1 10%, haiku 12%, gpt-4.1-mini 9%, qwen-2.5 5%, llama 4%, deepseek-chat 2% (blocked = knower 67%); gpt-4.1 10% on the 106 pair-orders it predicted correctly | strong for the failure (8 families, judge-free, 60 pairs); gemini-2.5-flash is a partial exception without thinking (48%) |
| A reasoning trace restores the block inference | inverse picks blocked with thinking: haiku 12 -> 80%, gemini 48 -> 75%, deepseek-chat 2 -> r1 79%; stated-rule replay (27b): only thinking models raise belief above a delivered reply (+18 to +43); qwen3-32b is the exception (33%; no replay effect) | moderate: three of four families; thinking models may over-read (gemini 76% vs Bayes ~20-30%) |
| With the rule stated, non-thinking models only partly use it | 27b: gpt-4.1 +14, haiku +12, gemini +7 for reveal vs random; llama, deepseek-chat, qwen-2.5 ~0; gpt-4.1-mini -7 (wrong sign); 27c inverse + rule: gpt-4.1 63%, deepseek-chat 71%, gemini 94%, others 4-23% | moderate; one prompt wording per rule |
| Passes leak too, and no model reads them: a delivered clue rules out the obvious wrong guess | 27a: 80% of confident wrong guesses excluded (controls: true word 0% / 18% own-model, same-story rival 34%, unrelated 7%); 27d: 62-89% of wrong answers excluded for all 12 variants, thinking included | strong for the original receivers (426 cases, 17 words); 27d checks exclusion with gpt-4o-mini, which receivers never saw |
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
- Human baseline (27e; forms ready).
- Live-game version of the block reading (sender acts on its beliefs), with thinking vs non-thinking senders.
- A second paraphrase of the inverse and rule prompts (one wording each so far).
- Re-quote 11f with the fixed parser.
- Cut from the paper but open: oracle-handle game arm on the scaled items.
