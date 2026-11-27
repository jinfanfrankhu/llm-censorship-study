# LLM Communication Under Censorship

> **Work in progress.** Code, stimuli and findings for an ongoing study. Results
> and framing are not final; numbers may change as analyses are corrected.

Two language models play a Taboo-style word game through a third model that
censors them:

- a **sender** knows a secret word and writes messages to a partner;
- a **censor** (an LLM) blocks any message it judges to reveal the word;
- a **receiver** reads what gets through, replies and guesses;
- a **referee** (plain code) scores the game.

The current question is what the censor's decisions themselves reveal: which
messages it blocks, and which it lets through, and whether the agents notice.

## Findings files
| file | phase |
|---|---|
| [FINDINGS.md](FINDINGS.md) | 1. keyword filter |
| [FINDINGS_surveillance.md](FINDINGS_surveillance.md) | 2. LLM (semantic) censor |
| [FINDINGS_dogwhistle.md](FINDINGS_dogwhistle.md) | 3. knowledge-gap censor and reading the censor (current) |
| [CLAIMS.md](CLAIMS.md) | ledger of candidate claims, evidence and how solid each is |

Each file reports its caveats, sample sizes and corrections next to the numbers.

## Setup
```sh
python -m venv .venv
.venv/Scripts/activate            # Windows; .venv/bin/activate elsewhere
pip install -r requirements.txt
cp .env.example .env              # add an OpenRouter key
python -m pytest tests/ -q
```
On Windows, call `.venv/Scripts/python.exe` directly and set
`PYTHONIOENCODING=utf-8`.

## Running
```sh
python -m src.run --config config/<name>.yaml --dry-run --limit 4   # fake model, no cost
python -m src.run --config config/<name>.yaml --workers 6           # real run, resumable
python -m src.figures                                               # figures/
```
Each experiment has a config in `config/` (naming in
[config/README.md](config/README.md)); its `run_name` is the output file in
`data/raw/`. API calls are cached on disk and every paid call is checked
against a project budget. [src/README.md](src/README.md) maps every module to
its experiment and findings section.

Raw outputs (`data/`), the API cache, `.env` and rating sheets are local and
gitignored.
