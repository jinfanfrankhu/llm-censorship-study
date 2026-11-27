# config/ naming

One YAML per run. `run_name` inside the file is the output name
(`data/raw/<run_name>.jsonl`) and equals the file name without `.yaml`,
except `pilot.yaml` (`pilot_v1`), `main_grid.yaml` (`main_v2`) and
`expA_promptv2.yaml` (`expA_v2`). Each file's header comment says what the
run tests. Run with
`python -m src.run --config config/<name>.yaml` unless noted.

## Phases 1-2: `pilot.yaml`, `main_grid.yaml`, `exp*.yaml`

| files | what | findings file |
|---|---|---|
| `pilot.yaml`, `main_grid.yaml` | first pilot; main grid (Experiments B/C/D) | `FINDINGS.md` |
| `expA_*` ... `expH_*` | keyword-filter experiments: A prompt v1 vs v2, E permission, F cross-pairing, G soft nudge, H scale onset of the evasion gate | `FINDINGS.md` |
| `expI_*` ... `expO_*` | semantic (LLM) censor: I prototype, J blind censor, K topic-aware, L aware sender, M gpt-4.1 aware, N/O folk-theory ladder; `_lenient/_moderate/_strict` = censor strictness | `FINDINGS_surveillance.md` |

## Phase 3: `dw<Exp>_<prompt>_<censor>.yaml`

- `<Exp>` is the experiment letter in `FINDINGS_dogwhistle.md` (P, Q, R, S, U,
  V, W, X, Y, Z, Pa, M; Exp Z splits into `Zr` reasoning, `Zf` frontier, `Zs`
  claude-sonnet re-run). The experiment index in `CLAUDE.md` maps each letter
  to its section.
- `<prompt>` is the sender prompt version in `src/prompts.py`: `v5`, `v8`,
  `v8n` (default), `v8o`, `v9`, `v9o` / `v9m` (ablation), `v9p1-3`
  (paraphrases).
- `<censor>` is the censor model: `c3b` = llama-3.2-3b, `c8b` = llama-3.1-8b,
  `c4o` = gpt-4o-mini, `c41` = gpt-4.1. A trailing `T` (e.g. `c4oT`) means the
  conversation-level censor (`filter.mode: transcript_decode`), which judges
  the whole transcript rather than one message.
- Exp P uses the plain topic censor (`filter.mode: topic`); later experiments
  use the decode-censor (`topic_decode`), which is the one to use for any
  knowledge-gap claim.
- `dwScaled_v8n_c4o.yaml`: game on the Wikidata-mined scaled stimuli
  (`FINDINGS_dogwhistle.md` 26f; rescored by `src.knowledge_probe game`).

All `dw*` files belong to `FINDINGS_dogwhistle.md`.

## Other

- `privacy.yaml`: second setting (privacy filter between two agents). Read by
  `src.privacy_env`, not `src.run`; outputs `data/raw/privacy_*.jsonl` and
  `privacyD_*.jsonl`. `FINDINGS_dogwhistle.md` 26e.

Experiments driven by their own modules (gap check, hop test, arms race,
covert acknowledgment, Exp PB, Exp TB) take command-line flags instead of a
config file; see `src/README.md` and `scripts/`.
