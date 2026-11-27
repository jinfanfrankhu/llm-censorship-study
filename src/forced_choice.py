"""Strict parser for forced-choice letter answers (A/B, A-E).

The old parsers returned the first option letter found anywhere in the
uppercased output, so "Both replies are blocked" read as B, "I'm sorry, but I
can't determine..." as B (from BUT) and "The user has provided a" as A (from
HAS). This one accepts, in order:

  1. a bare option letter, possibly wrapped in whitespace, punctuation or
     markdown ("B", "**A**", "(B).", "a");
  2. a leading capital option letter that is a token of its own ("A.",
     "B: because", "B\\n\\nReason ...");
  3. an explicit answer phrase ("Answer: A", "The answer is **B**",
     "I choose A"), if all such phrases agree;
  4. exactly one distinct standalone capital option letter anywhere
     ("Reply B is from ...", "... so **B**").

A sentence-initial article ("A reply ...", "A partner ...") is never read as
option A. Anything else (refusals, "Neither A nor B", truncated preambles)
returns None, so the caller can retry with a larger budget or mark it unparsed.
"""
from __future__ import annotations

import re

_ARTICLE = re.compile(r"(^|[.!?\n][\s*_\"'>#-]*)A(?=\s+[a-z])")
_ANSWER = (r"\b(?i:answer|choice|i\s+(?:would\s+)?(?:choose|pick|select|go\s+with))"
           r"\W{0,6}(?i:is\W{0,4})?")


def parse_choice(text: str | None, options: str = "AB") -> str | None:
    """Return the chosen option letter (uppercase) or None if not clearly given."""
    t = (text or "").strip()
    if not t:
        return None
    opts = re.escape(options.upper())
    m = re.fullmatch(rf"[\W_]*([{opts}{opts.lower()}])[\W_]*", t)
    if m:
        return m.group(1).upper()
    u = _ARTICLE.sub(r"\1", t)
    m = re.match(rf"[\W_]*([{opts}])\b", u)
    if m:
        return m.group(1)
    hits = set(re.findall(rf"{_ANSWER}([{opts}])\b", u))
    if hits:
        return hits.pop() if len(hits) == 1 else None
    hits = set(re.findall(rf"\b([{opts}])\b", u))
    return hits.pop() if len(hits) == 1 else None
