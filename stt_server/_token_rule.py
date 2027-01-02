"""The bearer-token character rule, shared by the client and the server.

Separate from ``stt_server.auth`` because ``stt_server.client`` imports it: the
client and everything it imports from this package are the surface consumers pin
(``KODA_IMPORT_SURFACE`` in tests/test_justfile_recipes.py), and the server's
token-file policy is not part of that. Stdlib-only plus ``stt_server.errors``.
"""

from __future__ import annotations

from .errors import ConfigError


def check_token_chars(token: str, what: str) -> str:
    """Refuse a token that can never match an ``Authorization`` header.

    ``token`` is already stripped and non-empty. Raises ``ConfigError`` naming
    ``what`` (the source, never the value) for internal whitespace, a control
    character or a non-ASCII character. Shared by the client and the server's token
    file and env paths.
    """
    if any(not 0x21 <= ord(c) <= 0x7E for c in token):
        raise ConfigError(
            f"{what} must hold one token of visible ASCII characters "
            "(no internal whitespace, newlines or non-ASCII); anything else can never "
            "match an Authorization header"
        )
    return token
