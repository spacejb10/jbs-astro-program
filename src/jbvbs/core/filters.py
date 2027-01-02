"""What the name of a filter says about it. Names are typed by people and programs, so this is only a good guess."""

from __future__ import annotations

import re

_ANYWHERE = ("halpha", "hbeta", "oiii", "narrowband", "dualband", "duoband", "triband", "quadband",
             "lextreme", "lultimate", "lenhance")  # fmt: skip
_WORD = re.compile(r"(?:ha|hb|o3|sii|s2|nii|n2|nbz|alpt)(?:\d+(?:nm|a)?)?")


def is_narrowband(name: str | None) -> bool:
    """Whether it looks like a narrowband or dual-band filter. Unknown names and no name are never taken for one."""
    text = (name or "").casefold().replace("α", "alpha").replace("β", "beta")
    joined = re.sub(r"[^a-z0-9]", "", text)
    if any(k in joined for k in _ANYWHERE) or _WORD.fullmatch(joined):
        return True
    return any(_WORD.fullmatch(w) for w in re.split(r"[^a-z0-9]+", text))
