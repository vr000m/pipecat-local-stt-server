"""The shared ``language`` contract, in two stages.

Stage 1 (:func:`normalize_language`) needs no backend knowledge: a string is
trimmed, and blank or ``"auto"`` (any case) mean "detect", returned as ``None``;
``None`` stays ``None``; anything else is a ``TypeError``. The server runs it on
``session.update`` (a non-string is ``INVALID_CONFIG`` there) and again when it
opens a stream, so a backend only ever receives a trimmed string or ``None``.

Stage 2 (:func:`match_language`) needs the backend's capability set, which the
server cannot know (Nemotron's exists only once its model has loaded). Each
backend that uses ``language`` declares a :class:`LanguageSet` as data, and this
one matcher applies the same ladder to every set:

1. an exact code or alias;
2. else the unique case-insensitive match;
3. else, if ``cut_region``, steps 1 and 2 on the primary subtag (cut at the
   first ``-`` or ``_``);
4. else, if ``prefix_match``, the unique key starting ``<code>-`` (any case).

No match, or more than one at a step, raises :class:`UnsupportedLanguageError`,
whose message never quotes the client's string (the server logs it and sends it
to the client). No backend carries matching code of its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

#: The cross-backend "detect the language" sentinel (compared case-insensitively).
AUTO = "auto"

_REGION_SEP = re.compile(r"[-_]")


class UnsupportedLanguageError(ValueError):
    """A ``language`` outside the backend's :class:`LanguageSet`.

    The message names the backend and its supported codes, never the client's
    value. The server maps it to ``BACKEND_ERROR`` for that decode only.
    """

    def __init__(self, backend: str, supported: Iterable[str] = ()) -> None:
        codes = sorted(supported)
        listed = f" (supported: {codes})" if codes else ""
        super().__init__(f"{backend}: unsupported language{listed}")
        self.backend = backend
        self.supported = tuple(codes)

    def __reduce__(self):
        # ``args`` holds the message, not the constructor arguments: without this a
        # ``copy`` or ``pickle`` round trip would rebuild the message around itself.
        return (type(self), (self.backend, self.supported))


def normalize_language(value: object) -> str | None:
    """Stage 1: ``None``/blank/``"auto"`` -> ``None``; a string -> trimmed; else ``TypeError``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"language must be a string or null, not {type(value).__name__}")
    text = value.strip()
    if not text or text.lower() == AUTO:
        return None
    return text


@dataclass(frozen=True)
class LanguageSet:
    """The codes one backend accepts, as data for :func:`match_language`.

    ``codes`` are the values the backend passes on (returned unchanged on a
    match). ``aliases`` map another accepted spelling (mlx-whisper's language
    names) onto one of ``codes``.
    """

    backend: str
    codes: frozenset[str]
    # ``hash=False``: a mapping is unhashable, and the frozen dataclass would
    # otherwise raise ``TypeError`` on ``hash(LanguageSet(...))``. ``eq`` still
    # compares it.
    aliases: Mapping[str, str] = field(default_factory=dict, hash=False)
    cut_region: bool = False
    prefix_match: bool = False


class _Ambiguous(Exception):
    pass


def _lookup(lang: str, lset: LanguageSet) -> str | None:
    """Ladder steps 1 and 2 for ``lang``; ``_Ambiguous`` when step 2 is not unique."""
    if lang in lset.codes:
        return lang
    if lang in lset.aliases:
        return lset.aliases[lang]
    folded = lang.lower()
    hits = {code for code in lset.codes if code.lower() == folded}
    hits |= {code for alias, code in lset.aliases.items() if alias.lower() == folded}
    if len(hits) > 1:
        raise _Ambiguous
    return next(iter(hits), None)


def match_language(lang: str, lset: LanguageSet) -> str:
    """Stage 2: resolve a stage-1 string against ``lset`` (see the module docstring)."""
    try:
        found = _lookup(lang, lset)
        if found is not None:
            return found
        if lset.cut_region:
            primary = _REGION_SEP.split(lang, maxsplit=1)[0]
            if primary and primary != lang:
                found = _lookup(primary, lset)
                if found is not None:
                    return found
        if lset.prefix_match:
            prefix = f"{lang.lower()}-"
            hits = [code for code in lset.codes if code.lower().startswith(prefix)]
            if len(hits) == 1:
                return hits[0]
    except _Ambiguous:
        pass
    raise UnsupportedLanguageError(lset.backend, lset.codes)


def resolve_language(value: object, lset: LanguageSet) -> str | None:
    """Both stages: ``None`` for "detect", else the backend's own code.

    Stage 1 is idempotent, so a backend may call this on what the server already
    normalised (and a direct caller of ``open_stream`` gets the same rule).
    """
    lang = normalize_language(value)
    return None if lang is None else match_language(lang, lset)
