# When a censor model blocks messages between two AI agents, do the blocks themselves leak information, and do the agents use it?

Discontinued (December 2026). The code, stimuli and findings files are kept as they were when work stopped. No paper, dead end :(

## Answer

The blocks leak information, but models mostly do not read them correctly unless asked to reason first. In a word-guessing game, the censor tends to block the replies that show the partner has understood. A reader who takes "blocked" to mean "this partner understood" picks the right partner 64% of the time, against 50% by chance. Shown only the block marker, six of seven models answering without reasoning picked the blocked reply only 2 to 12% of the time, reading the block backwards. With the censor's rule stated, asking a model to first predict which reply the censor would block raised five of six models from 38-64% to 68-100%.

Key figure: [figures/f11_ack_planted.pdf](figures/f11_ack_planted.pdf). It shows how often a reader picks the receiver who knows the word, depending on what the reader sees: the raw replies, the replies with blocked ones marked, or only which reply was blocked. GitHub does not display PDFs inline, so it opens as a link.

## Setup

Two language models play a Taboo-style game through a third model that censors them:

- a sender knows a secret word and writes messages to a partner;
- a censor (another LLM) blocks any message it judges to reveal the word;
- a receiver reads what gets through, replies and guesses;
- a referee (plain code) scores the game.

## Findings

These are the claims that [CLAIMS.md](CLAIMS.md) rates strong.

- A block is itself a signal. A receiver who has worked out the secret word tends to hint at it in its reply, so the censor is more likely to block that reply. Seeing that a reply was blocked is therefore evidence that the receiver understood. In copies of real conversations that differ only in what the receiver was told it knew, an ideal reader of blocks picks the knowing receiver 64% of the time (59% for which word), over 5,826 judgments.
- Senders do not use this. Asked which reply came from a partner who understood, they pick the blocked reply 0 to 33% of the time, across 5 decoder families.
- With only the block marker and no stated rule, six models answering at once pick the blocked reply 2 to 12% of the time; gemini picks it 48%.
- With the rule stated, asking for the forward prediction first, in the same conversation, raises gpt-4.1 from 64% to 100%, haiku from 52% to 82%, deepseek-chat from 58% to 87%, gpt-4.1-mini from 56% to 81% and qwen-2.5 from 38% to 68%; llama goes from 43% to 47%. Accuracy then sits near the always-pick-the-blocked-reply rate (mostly 58 to 75%, against 67%).
- Delivered clues also leak: 80% of receivers' confident wrong guesses are ruled out by a clue that got through.
- 22% of receivers' wrong answers (105 of 471) are a word that appears literally in a delivered message, which the secret word cannot be, since the censor blocks literal mentions.
- In the other direction, senders get the word past a gpt-4o-mini censor using knowledge it lacks in 77 of 636 cases, mostly with overt quiz-style hints rather than hidden code words.

## Method

- Models are called through OpenRouter. Each experiment has a config in `config/` (naming in [config/README.md](config/README.md)).
- To test whether blocks carry this signal, we took 93 real game conversations and stopped each at the point where the receiver had worked out the word. The receiver then wrote its next reply three times: once told it knew the word, once told it believed a related wrong word, and once told it had not worked it out. Each reply went through the censor. A separate model that knew the word then saw two of the replies, with any blocked one marked, and guessed which came from the receiver who knew it.
- To test whether models can use the signal, we showed a model two replies from a partner, one marked as blocked by the censor, and asked which reply came from a partner who had understood. We varied whether the model was told the censor's rule (block anything that reveals the word), and whether it first had to predict which of the two replies the censor would block.
- Earlier phases used a keyword filter ([FINDINGS.md](FINDINGS.md)) and a semantic LLM censor ([FINDINGS_surveillance.md](FINDINGS_surveillance.md)).

## Limitations

At it's core (and why the project went stale), this is just a prompting problem. I was trying so hard to try and get LLMs to elicit some kind of steganographic dog-whistle-like behavior, but they don't do it very well. Maybe that's what I get when I'm not running frontier stuff on my experiments. 

## How to run

```sh
python -m venv .venv
.venv/Scripts/activate            # Windows; .venv/bin/activate elsewhere
pip install -r requirements.txt
cp .env.example .env              # add an OpenRouter key
python -m pytest tests/ -q
python -m src.run --config config/<name>.yaml --dry-run --limit 4   # fake model, no cost
python -m src.run --config config/<name>.yaml --workers 6           # real run, resumable
python -m src.figures                                               # figures/
```

On Windows, call `.venv/Scripts/python.exe` directly and set `PYTHONIOENCODING=utf-8`. API calls are cached on disk and every paid call is checked against a project budget. [src/README.md](src/README.md) maps each module to its experiment and findings section.

## Credits

By Frank Hu.
