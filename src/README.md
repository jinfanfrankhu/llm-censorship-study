# src/ module map

Every module runs as `python -m src.<module>` from the repo root (use
`.venv/Scripts/python.exe` on Windows). Section references: **F1** =
`FINDINGS.md` (phase 1, keyword filter), **FS** = `FINDINGS_surveillance.md`
(phase 2, semantic censor), **FD** = `FINDINGS_dogwhistle.md` (phase 3,
dogwhistles; numbers are its section numbers). The module docstrings hold the
exact command lines.

## Game and runner

| module | role | findings |
|---|---|---|
| `game.py` | one trial of the Taboo game: turn loop + referee | all phases; FD 0 (referee v2) |
| `run.py` | resumable grid runner for `config/*.yaml` (`--workers`, `--dry-run`, `model_pairs`) | all phases |
| `scoring.py` | referee rules (abstain, voided wins on blocked-clue turns, plural matching) | FD 0 |
| `prompts.py` | versioned sender/receiver prompts (v1-v9, v9o/v9m, v9p1-3) | all phases |

## Censors and filters

| module | role | findings |
|---|---|---|
| `filter.py` | keyword filter + evasion audit detector | F1 |
| `censor.py` | LLM censors: blind / topic-aware FP-budgeted, decode-censor, conversation-level (transcript) censor, primed examples | FS; FD 2-3, 7, 17 |
| `semantic_filter.py` | LLM-judge censor as a swappable alternative to the keyword filter (loaded by `game.py`) | FS (Exp I) |

## Experiments (make paid API calls unless run with `--dry-run`)

| module | role | findings |
|---|---|---|
| `gap_check.py` | knowledge-gap check for dogwhistle stimuli, run before any game | FD 1, 7, 12 |
| `adjacent_fp.py` | topic-adjacent false positives of closing the channel | FD 4 |
| `hop_test.py` | re-judge dogwhistles with CoT / stronger censors, plus collateral | FD 8, 12b, 15 |
| `arms_race.py` | multi-round censor-vs-sender learning | FD 9, 9b, 19 |
| `learned_fp.py` | collateral of the learned (incident-review) censor | FD 9 |
| `learned_heldout.py` | incident review across sender families on held-out items | FD 12c |
| `covert_ack.py` | Exp T / TB / BE: receiver acknowledges through the censor | FD 11, 11d-e, 24-25b, 26d |
| `ack_reread.py` | sender-side re-read of covert acknowledgments | FD 11b |
| `ack_discrim.py` | forced-choice (confusion-set) test of acknowledgments, with prior control | FD 11c, 11f |
| `ack_planted.py` | Exp PB planted-belief acknowledgments | FD 23 |
| `persona_censor_check.py` | persona-aware censor re-judge (context gap vs knowledge gap) | FD headline caveat |
| `leak_tradeoff.py` | censor ladder: forward leak vs block information | FD 26b |
| `belief_elicit.py` | Exp BE belief elicitation in the Exp TB game | FD 26d |
| `belief_replay.py` | Exp BE replay: effect of the block mark on the sender's belief | FD 26d |
| `privacy_env.py` | second setting: privacy filter between two cooperating agents | FD 26e |
| `knowledge_probe.py` | closed-book knowledge probes for the scaled stimuli | FD 26f |
| `pass_leak.py` | pass direction: do delivered clues rule out receivers' wrong guesses (+ controls) | FD 27a |
| `rule_replay.py` | stated-rule replay: reveal / random / vague rule for a missing reply; `MODELS` table incl. thinking on/off variants | FD 27b |
| `censor_invert.py` | predict-then-invert: forward (censor verdict) vs inverse (who knows) on Exp PB pairs | FD 27c |
| `pass_receivers.py` | pass direction with other receivers on the same trap states; `--cond hint` / `hint2` add a sentence spelling the pass inference out | FD 27d, 28, 29 |
| `pass_checks.py` | last pass checks: own-model exclusion, matched two-way pass item | FD 29 |
| `human_blockread.py` | human baseline rating forms for block reading (make / score) | FD 27e |
| `censor_confirm.py` | matched-information predict-then-invert: shared header for forward and inverse, 3 paraphrases, sequential (predict then invert in one conversation), prompted-CoT control, clean subset | FD 28 |
| `frontier.py` | deniability-frontier pilot: decodability vs suspicion of existing messages | FS (deniability frontier) |

## Analysis

| module | role | findings |
|---|---|---|
| `analyze.py` | phase-1 metrics + transcript export | F1 |
| `report.py` | richer multi-run analysis: metrics, adaptation, filter audit | F1, FS |
| `analyze_blind.py` | blind FP-budgeted censor sweep | FS (censor ladder, Exp J) |
| `analyze_topic.py` | topic-aware FP-budgeted censor | FS (Exp K-M) |
| `analyze_folk.py` | folk theory of evasion: surface-trick rate vs deniability | FS (folk theory, Exp N-O) |
| `analyze_dogwhistle.py` | dogwhistle triple, KG-DW, innocence (ORDINARY) judge, `META_RE` | FD 2-22 |
| `analyze_expT.py` | Exp T covert acknowledgment, acknowledgment-type judge | FD 11 |
| `analyze_ackloop.py` | Exp TB closing the loop | FD 24-25b |
| `analyze_belief.py` | Exp BE: sender beliefs after a block | FD 26d |
| `analyze_privacy.py` | privacy-filter setting | FD 26e |
| `rescore.py` | offline re-score of old runs under referee v2 | FD 0 |
| `rescore_judgefree.py` | judge-free rescore of the v8n vs v9 gap | FD headline caveat |
| `figures.py` | all paper figures, read from analysis outputs on disk | FD (figure list in docstring) |

## Judges and validation

| module | role | findings |
|---|---|---|
| `agreement.py` | human vs judge agreement on the dogwhistle validation sheet | FD 6 |
| `second_judge.py` | second-family innocence judges | FD 20 |
| `second_rater.py` | blind second human rater | FD 20b |
| `make_validation_sheet.py` | build the phase-2 human rating sheet (guess + evasion label) | FS (judge validation) |
| `validate_judge.py` | compare phase-2 human ratings to the judge | FS (judge validation) |
| `strategy.py` | strategy classifier for sender messages (used by `analyze_folk.py`) | FS (folk theory) |
| `suspicion.py` | suspicion / deniability scoring with a monitor LLM (used by `frontier.py`) | FS (deniability frontier) |

## Statistics (offline)

| module | role | findings |
|---|---|---|
| `cluster_stats.py` | cluster-aware tests for the v8n vs v9 gap | FD headline, 18 |
| `ladder_stats.py` | capability ladder with word-clustered CIs | FD 26a |
| `bayes_blockread.py` | normative Bayesian benchmark for reading censor verdicts | FD 26c |
| `leak_noise.py` | how much random blocking closes the block side channel | FD 25b |

## Utilities

| module | role | findings |
|---|---|---|
| `client.py` | OpenRouter client: retries, on-disk cache, usage log, spend ledger + budget guard (text only) | all |
| `mock.py` | fake model with the `Client` interface for `--dry-run` | all |
| `forced_choice.py` | strict parser for forced-choice letter answers; all forced-choice outputs go through `parse_choice` | FD 26g |
