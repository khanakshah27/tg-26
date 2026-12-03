"""Tiny tokeniser / stemmer shared by the retriever and the trust scorer."""
from __future__ import annotations

import re

STOPWORDS = set("""a an the and or of to in on at for from by with without as is are was were be been it its this that these
those can may might will would should could not no nor than then so such into over under more most very also via per each
which who whom whose their there here when while where how what why""".split())

_tok = re.compile(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]|[a-z0-9]")


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    toks = _tok.findall(text.lower())
    out = []
    for t in toks:
        if drop_stop and t in STOPWORDS:
            continue
        out.append(stem(t))
    return out
