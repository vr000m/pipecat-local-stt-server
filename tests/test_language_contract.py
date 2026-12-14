"""The shared ``language`` contract (``stt_server.backends._language``) and the
``backend_options`` validator (``stt_server.backend.check_backend_options``).

Stage 1 (``normalize_language``) is backend-agnostic; stage 2 (``match_language``)
applies one ladder to each backend's declared ``LanguageSet``. The per-backend cells
take their expected values from sources independent of the code under test:

* mlx-whisper's own ``tokenizer.LANGUAGES`` / ``TO_LANGUAGE_CODE`` (installed 0.4.3);
* Nemotron's real ``prompt_dictionary`` (``tests/_nemotron_prompt_keys.py``, copied
  from the pinned snapshot) and mlx-audio's own prompt-key resolver.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from _nemotron_prompt_keys import NEMOTRON_PINNED_REVISION, NEMOTRON_PROMPT_DICTIONARY

from stt_server.backend import OptionsBackend, check_backend_options, option_schema_of
from stt_server.backends._language import (
    LanguageSet,
    UnsupportedLanguageError,
    match_language,
    normalize_language,
    resolve_language,
)

# ---------------------------------------------------------------------------
# Stage 1: no backend knowledge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("  ", None),
        ("\t\n", None),
        ("auto", None),
        ("AUTO", None),
        (" auto ", None),
        ("Auto", None),
        ("en", "en"),
        (" en ", "en"),
        ("EN", "EN"),
        ("en-US", "en-US"),
        ("en_US", "en_US"),
        ("xx", "xx"),
    ],
)
def test_stage_one_trims_and_maps_blank_and_auto_to_none(value, expected):
    assert normalize_language(value) == expected


@pytest.mark.parametrize("value", [5, 1.5, True, False, ["en"], {"x": 1}, b"en"])
def test_stage_one_rejects_a_non_string(value):
    with pytest.raises(TypeError) as exc:
        normalize_language(value)
    assert repr(value) not in str(exc.value)


def test_stage_one_is_idempotent():
    for value in (None, "", " auto ", " en-US ", "EN"):
        once = normalize_language(value)
        assert normalize_language(once) == once


# ---------------------------------------------------------------------------
# Stage 2: one ladder over declared data
# ---------------------------------------------------------------------------


def _lset(*codes, aliases=None, cut_region=False, prefix_match=False):
    return LanguageSet(
        "stub",
        frozenset(codes),
        aliases=aliases or {},
        cut_region=cut_region,
        prefix_match=prefix_match,
    )


@pytest.mark.parametrize(
    ("lang", "lset", "expected"),
    [
        # step 1: exact code or alias, returned as the backend's own code
        ("en", _lset("en", "fr"), "en"),
        ("english", _lset("en", aliases={"english": "en"}), "en"),
        # an exact key wins even when a case-folded sibling exists
        ("enGB", _lset("enGB", "engb"), "enGB"),
        # step 2: the unique case-insensitive match
        ("EN", _lset("en", "fr"), "en"),
        ("English", _lset("en", aliases={"english": "en"}), "en"),
        ("es-es", _lset("es-ES", "esES"), "es-ES"),
        # step 3: region cut on '-' or '_' (only with cut_region)
        ("en-US", _lset("en", cut_region=True), "en"),
        ("en_US", _lset("en", cut_region=True), "en"),
        ("EN-us", _lset("en", cut_region=True), "en"),
        ("zh-Hans-CN", _lset("zh", cut_region=True), "zh"),
        # step 4: unique '<code>-' prefix (only with prefix_match)
        ("de", _lset("de-DE", "fr-FR", prefix_match=True), "de-DE"),
        ("DE", _lset("de-DE", "fr-FR", prefix_match=True), "de-DE"),
        # an exact match is taken before the prefix step
        ("de", _lset("de", "de-DE", prefix_match=True), "de"),
    ],
)
def test_matcher_ladder_hits(lang, lset, expected):
    assert match_language(lang, lset) == expected


@pytest.mark.parametrize(
    ("lang", "lset"),
    [
        ("xx", _lset("en", "fr", cut_region=True, prefix_match=True)),
        # no region cut without the flag
        ("en-US", _lset("en")),
        ("en_US", _lset("en", prefix_match=True)),
        # no prefix match without the flag
        ("de", _lset("de-DE", cut_region=True)),
        # ambiguous case-insensitive match
        ("EN", _lset("en", "En")),
        # ambiguous prefix
        ("ja", _lset("ja-JP", "ja-JA", prefix_match=True)),
        # a prefix must end at '-': 'en' is not a prefix of 'enGB'
        ("en", _lset("enGB", prefix_match=True)),
        # a cut primary subtag that is itself ambiguous
        ("en-US", _lset("En", "EN", cut_region=True)),
        # an empty set accepts nothing
        ("en", _lset()),
    ],
)
def test_matcher_ladder_misses(lang, lset):
    with pytest.raises(UnsupportedLanguageError):
        match_language(lang, lset)


def test_unsupported_language_error_is_a_value_error_naming_the_backend():
    with pytest.raises(ValueError) as exc:
        match_language("xx", LanguageSet("somebackend", frozenset({"en", "fr"})))
    assert isinstance(exc.value, UnsupportedLanguageError)
    assert exc.value.backend == "somebackend"
    assert "somebackend" in str(exc.value)
    assert "'en'" in str(exc.value) and "'fr'" in str(exc.value)


def test_unsupported_language_error_survives_copy_and_pickle():
    import copy
    import pickle

    original = UnsupportedLanguageError("somebackend", {"en", "fr"})
    # Round trip of an object built here, not data from an untrusted source.
    for clone in (copy.copy(original), pickle.loads(pickle.dumps(original))):
        assert str(clone) == str(original)
        assert clone.backend == "somebackend" and clone.supported == ("en", "fr")


_HOSTILE = [
    "xx-secret-lang",
    "y" * 10_000,
    "hi\nFORGED log line",
    "h\x1b[31mi",
    "x'y",
    "ħi",
    "qq_zz",
]


@pytest.mark.parametrize("raw", _HOSTILE)
@pytest.mark.parametrize(
    "lset",
    [_lset("en", "fr"), _lset("en", cut_region=True), _lset("en-US", prefix_match=True)],
)
def test_error_message_never_contains_the_client_string(raw, lset):
    with pytest.raises(UnsupportedLanguageError) as exc:
        resolve_language(raw, lset)
    message = str(exc.value)
    assert raw.strip() not in message
    assert repr(raw.strip()) not in message
    primary = raw.strip().replace("_", "-").split("-", 1)[0]
    assert repr(primary) not in message
    assert all(c.isprintable() for c in message)


def test_resolve_language_runs_both_stages():
    lset = _lset("en", cut_region=True)
    assert resolve_language(None, lset) is None
    assert resolve_language(" AUTO ", lset) is None
    assert resolve_language(" en-GB ", lset) == "en"
    with pytest.raises(TypeError):
        resolve_language(5, lset)


# ---------------------------------------------------------------------------
# mlx-whisper: the checked-in tables equal mlx-whisper's own
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def whisper_tokenizer():
    return pytest.importorskip("mlx_whisper.tokenizer")


@pytest.fixture(scope="module")
def whisper_tables():
    """The checked-in tables, shaped like mlx-whisper's ``LANGUAGES`` and
    ``TO_LANGUAGE_CODE``. ``test_whisper_tables_equal_mlx_whisper_s_own`` pins them
    to mlx-whisper's own, so the cells below need no MLX import (and no Metal)."""
    from stt_server.backends._whisper_languages import (
        WHISPER_LANGUAGE_EXTRA_NAMES,
        WHISPER_LANGUAGES,
    )

    to_code = {name: code for code, name in WHISPER_LANGUAGES.items()}
    to_code.update(WHISPER_LANGUAGE_EXTRA_NAMES)
    return WHISPER_LANGUAGES, to_code


def test_whisper_tables_equal_mlx_whisper_s_own(whisper_tokenizer):
    from stt_server.backends._whisper_languages import (
        WHISPER_LANGUAGE_EXTRA_NAMES,
        WHISPER_LANGUAGES,
    )

    assert WHISPER_LANGUAGES == whisper_tokenizer.LANGUAGES
    names = set(whisper_tokenizer.LANGUAGES.values())
    assert WHISPER_LANGUAGE_EXTRA_NAMES == {
        name: code for name, code in whisper_tokenizer.TO_LANGUAGE_CODE.items() if name not in names
    }


def test_every_code_and_name_mlx_whisper_accepts_resolves_to_its_code(whisper_tokenizer):
    from stt_server.backends.mlx_whisper import _normalize_language

    for code in whisper_tokenizer.LANGUAGES:
        assert _normalize_language(code) == code
        assert _normalize_language(code.upper()) == code
    for name, code in whisper_tokenizer.TO_LANGUAGE_CODE.items():
        assert _normalize_language(name) == code
        assert _normalize_language(name.title()) == code


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("auto", None),
        ("AUTO", None),
        (" en ", "en"),
        ("en", "en"),
        ("EN", "en"),
        ("en-US", "en"),
        ("en_US", "en"),
        ("english", "en"),
        ("English", "en"),
        ("castilian", "es"),
        ("haitian creole", "ht"),
        ("es-ES", "es"),
        ("yue-HK", "yue"),
    ],
)
def test_mlx_cells(whisper_tables, value, expected):
    from stt_server.backends.mlx_whisper import _normalize_language

    assert _normalize_language(value) == expected
    if expected is not None:
        assert expected in whisper_tables[0]


@pytest.mark.parametrize("value", ["xx", "xx-US", "klingon", "e", "englishh"])
def test_mlx_unsupported_cells(whisper_tables, value):
    from stt_server.backends.mlx_whisper import _normalize_language

    assert value.lower() not in whisper_tables[1]
    with pytest.raises(UnsupportedLanguageError):
        _normalize_language(value)


def test_mlx_non_string_raises_type_error():
    from stt_server.backends.mlx_whisper import _normalize_language

    with pytest.raises(TypeError):
        _normalize_language(5)


# ---------------------------------------------------------------------------
# Cohere: 14 codes, region cut, None/blank/auto -> its own "auto"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        (" AUTO ", "auto"),
        ("en", "en"),
        ("EN", "en"),
        ("en-US", "en"),
        ("en_us", "en"),
        ("zh-TW", "zh"),
        (" pt-BR ", "pt"),
    ],
)
def test_cohere_cells(value, expected):
    from stt_server.backends.cohere import _normalize_language

    assert _normalize_language(value) == expected


@pytest.mark.parametrize("value", ["hi", "xx", "english", "hi-IN"])
def test_cohere_unsupported_cells(value):
    from stt_server.backends.cohere import _normalize_language

    with pytest.raises(UnsupportedLanguageError):
        _normalize_language(value)


# ---------------------------------------------------------------------------
# Nemotron: the real prompt_dictionary keys, no region cut, unique prefix
# ---------------------------------------------------------------------------


@pytest.fixture
def nemotron_backend():
    """Build a ``NemotronBackend`` with a loaded model's language set; aborts every
    one it built, since each constructor creates a private temp dir."""
    from stt_server.backends.nemotron import NemotronBackend, nemotron_language_set

    built = []

    def build(prompt_dictionary, **model_attrs):
        backend = NemotronBackend(model="fake")
        built.append(backend)
        backend._language_set = nemotron_language_set(
            SimpleNamespace(prompt_dictionary=prompt_dictionary, **model_attrs)
        )
        return backend

    yield build
    for backend in built:
        backend.abort()


def test_fixture_matches_the_pinned_snapshot_when_cached():
    """The checked-in fixture is the real ``prompt_dictionary`` (skipped offline)."""
    hub = pytest.importorskip("huggingface_hub")
    from stt_server.backends import DEFAULT_NEMOTRON_MODEL, pinned_revision

    assert pinned_revision(DEFAULT_NEMOTRON_MODEL) == NEMOTRON_PINNED_REVISION
    path = hub.try_to_load_from_cache(
        DEFAULT_NEMOTRON_MODEL, "config.json", revision=NEMOTRON_PINNED_REVISION
    )
    if not isinstance(path, str):
        pytest.skip("pinned Nemotron snapshot not in the local Hub cache")
    config = json.loads(Path(path).read_text())
    real = config["prompt"]["prompt_dictionary"]
    assert list(real.items()) == list(NEMOTRON_PROMPT_DICTIONARY.items())


def test_fixture_shape():
    keys = set(NEMOTRON_PROMPT_DICTIONARY)
    assert len(NEMOTRON_PROMPT_DICTIONARY) == 121
    assert {"ja-JP", "ja-JA", "zh-CN", "zh-ZH", "zh-TW", "enGB", "auto"} <= keys
    assert "ja" not in keys and "zh" not in keys


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        (" AUTO ", "auto"),
        ("ja-JP", "ja-JP"),
        ("ja-JA", "ja-JA"),
        ("zh-CN", "zh-CN"),
        ("zh-TW", "zh-TW"),
        ("en-GB", "en-GB"),
        ("pt-BR", "pt-BR"),
        ("es-ES", "es-ES"),
        (" es-ES ", "es-ES"),
        ("en", "en"),
        ("EN", "en"),
        ("enGB", "enGB"),
        ("ENGB", "enGB"),
        ("EN-gb", "en-GB"),
        ("fr-ca", "fr-CA"),
        # unique '<code>-' prefix
        ("th", "th-TH"),
        ("TH", "th-TH"),
        ("haw", "haw-US"),
    ],
)
def test_nemotron_cells(nemotron_backend, value, expected):
    backend = nemotron_backend(NEMOTRON_PROMPT_DICTIONARY)
    assert backend._resolve_language(value) == expected
    assert expected in NEMOTRON_PROMPT_DICTIONARY


@pytest.mark.parametrize(
    "value",
    [
        "ja",  # ja-JP and ja-JA: ambiguous prefix
        "zh",  # zh-CN, zh-ZH, zh-TW: ambiguous prefix
        "en_US",  # no region cut, and '_' is not a key separator
        "xx",
        "ja_JP",
        "english",
    ],
)
def test_nemotron_unsupported_cells(nemotron_backend, value):
    backend = nemotron_backend(NEMOTRON_PROMPT_DICTIONARY)
    with pytest.raises(UnsupportedLanguageError):
        backend._resolve_language(value)


def test_nemotron_without_prompt_dictionary_passes_the_trimmed_string_through(nemotron_backend):
    backend = nemotron_backend({})
    assert backend._language_set is None
    assert backend._resolve_language(" xx-anything ") == "xx-anything"
    assert backend._resolve_language(" auto ") == "auto"
    assert backend._resolve_language(None) == "auto"


# From mlx-audio 0.6.10 on the resolver accepts prompt keys case-sensitively; the
# ``hasattr`` check below detects the private method, not the version.
NEMOTRON_RESOLVER_MIN_MLX_AUDIO = (0, 6, 10)


def _skip_unless_required(reason: str):
    """Skip, except where CI sets ``REQUIRE_MLX_AUDIO=1``: there a missing or old
    mlx-audio is a failure, so the parity check below cannot silently stop running."""
    if os.environ.get("REQUIRE_MLX_AUDIO") == "1":
        pytest.fail(f"REQUIRE_MLX_AUDIO=1 but the parity check cannot run: {reason}")
    pytest.skip(reason)


def test_nemotron_agrees_with_mlx_audio_s_own_resolver(nemotron_backend):
    """Wherever mlx-audio's prompt-key rule accepts an input, the shared matcher
    resolves it to a key with the same prompt index; mlx-audio's rule is the
    case-sensitive subset of ours."""
    import importlib

    from stt_server.backends._mlx_audio import installed_version, meets_floor

    try:
        mod = importlib.import_module("mlx_audio.stt.models.nemotron_asr.nemotron_asr")
    except ImportError as exc:
        _skip_unless_required(f"mlx-audio's Nemotron module is not importable: {exc}")
    version = installed_version()
    if version is None or not meets_floor(version, NEMOTRON_RESOLVER_MIN_MLX_AUDIO):
        _skip_unless_required(f"mlx-audio {version} predates the 0.6.10 prompt-key resolver")
    if not hasattr(getattr(mod, "Model", None), "_resolve_prompt_index"):
        _skip_unless_required("this mlx-audio has no private _resolve_prompt_index")
    model = SimpleNamespace(prompt_dictionary=NEMOTRON_PROMPT_DICTIONARY, default_language="auto")
    backend = nemotron_backend(NEMOTRON_PROMPT_DICTIONARY)
    candidates = set(NEMOTRON_PROMPT_DICTIONARY)
    candidates |= {k.split("-", 1)[0] for k in NEMOTRON_PROMPT_DICTIONARY}
    candidates |= {"xx", "en_US", "ja", "zh", "EN", "th"}
    compared = 0
    for lang in sorted(candidates):
        try:
            index = mod.Model._resolve_prompt_index(model, lang)
        except ValueError:
            # Only a non-exact spelling may be rejected upstream: every exact key
            # is one the server passes on as is.
            assert lang not in NEMOTRON_PROMPT_DICTIONARY, lang
            continue
        assert NEMOTRON_PROMPT_DICTIONARY[backend._resolve_language(lang)] == index, lang
        compared += 1
    assert compared, "mlx-audio's resolver accepted no candidate, so nothing was compared"


@pytest.mark.parametrize("auto_key", ["auto", "AUTO", "Auto", None])
@pytest.mark.parametrize("value", [None, "", " ", "auto", "AUTO", " Auto "])
def test_nemotron_no_language_selects_the_checkpoints_own_auto_key(
    nemotron_backend, auto_key, value
):
    """The checkpoint's own spelling of the auto key, so a mixed-case ``AUTO`` prompt
    is not bypassed; ``""`` (mlx-audio's "no language") only when no key matches."""
    keys = {"en": 1, "fr": 2}
    if auto_key is not None:
        keys[auto_key] = 0
    backend = nemotron_backend(keys)
    assert backend._resolve_language(value) == (auto_key if auto_key is not None else "")
    assert backend._default_language() == (auto_key if auto_key is not None else "")


@pytest.mark.parametrize("value", [None, "", "auto", "AUTO"])
@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["auto", "en"], "auto"),
        (["AUTO", "en"], "AUTO"),
        (["Auto", "en"], "Auto"),
        (["auto", "Auto"], "auto"),  # the exact spelling wins, as in mlx-audio
        (["AUTO", "Auto"], ""),  # ambiguous: left to the checkpoint default
        (["auto-US", "fr"], ""),  # a prefix match would pick the regional key
        (["en", "fr"], ""),
    ],
)
def test_nemotron_default_language_is_an_exact_key_never_a_prefix_match(
    nemotron_backend, keys, expected, value
):
    backend = nemotron_backend({k: i for i, k in enumerate(keys)})
    assert backend._resolve_language(value) == expected
    assert backend._default_language() == expected


@pytest.mark.parametrize(
    ("model_attrs", "ignored"),
    [
        ({}, False),  # a model double without the attribute
        ({"prompt_kernel": [object()]}, False),
        ({"prompt_kernel": None}, True),  # prompt.num_prompts == 0
    ],
)
def test_nemotron_ignores_the_language_when_mlx_audio_does(nemotron_backend, model_attrs, ignored):
    """``apply_prompt`` returns before resolving the language when ``prompt_kernel`` is
    ``None``, so a checkpoint keeping a dictionary there still decodes any hint."""
    backend = nemotron_backend({"en": 0}, **model_attrs)
    if ignored:
        assert backend._language_set is None
        assert backend._resolve_language(" fr ") == "fr"
        assert backend._resolve_language(None) == "auto"
    else:
        assert backend._language_set is not None
        with pytest.raises(UnsupportedLanguageError):
            backend._resolve_language("fr")


# ---------------------------------------------------------------------------
# Moonshine: no detection; unserved codes fail unless language_fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "served", "expected"),
    [
        ("auto", ["es", "en"], "en"),
        (None, ["es", "en"], "en"),
        ("", ["es", "de"], "es"),
        ("ES-mx", ["en", "es"], "es"),
        ("zh_CN", ["en", "zh"], "zh"),
    ],
)
def test_moonshine_cells(value, served, expected):
    from stt_server.backends.moonshine import pick_served_language as moonshine_resolve

    assert moonshine_resolve(value, served) == (expected, None)


def test_moonshine_unserved_fails_unless_language_fallback():
    from stt_server.backends.moonshine import pick_served_language as moonshine_resolve

    with pytest.raises(UnsupportedLanguageError):
        moonshine_resolve("fr", ["en", "es"])
    code, note = moonshine_resolve("fr", ["en", "es"], fallback=True)
    assert code == "en" and note


# ---------------------------------------------------------------------------
# backend_options: strict structure and types
# ---------------------------------------------------------------------------

_SCHEMA = {"flag": bool, "count": int, "ratio": float, "name": str}


@pytest.mark.parametrize(
    "value",
    [{}, {"flag": True}, {"flag": False, "count": 0, "ratio": 0.5, "name": "x"}, {"count": -3}],
)
def test_check_backend_options_accepts_exact_types_and_copies(value):
    out = check_backend_options(value, _SCHEMA, "stub")
    assert out == value
    assert out is not value


@pytest.mark.parametrize(
    "value",
    [
        {"flag": "true"},  # a string is not a boolean
        {"flag": 1},  # an integer is not a boolean
        {"flag": None},
        {"count": True},  # a boolean is not an integer
        {"count": 1.0},  # a float is not an integer
        {"count": "1"},
        {"ratio": 1},  # an integer is not a float
        {"name": 5},
        {"flag": True, "unknown": 1},
    ],
)
def test_check_backend_options_rejects_wrong_types_and_unknown_keys(value):
    with pytest.raises(ValueError):
        check_backend_options(value, _SCHEMA, "stub")


_INF, _NAN = float("inf"), float("nan")
_OPTION_TYPES = {"float": float, "int": int, "bool": bool, "str": str}
_OPTION_VALUES = {
    "float": 0.5,
    "int": 3,
    "bool": True,
    "str": "x",
    "inf": _INF,
    "-inf": -_INF,
    "nan": _NAN,
}


@pytest.mark.parametrize("value_name", list(_OPTION_VALUES))
@pytest.mark.parametrize("option_name", list(_OPTION_TYPES))
def test_check_backend_options_whole_space(option_name, value_name):
    """Every (value, declared type) cell: only an exact type passes, and a float must
    be finite, since ``inf`` and ``nan`` echo as invalid JSON in ``session.updated``."""
    declared = _OPTION_TYPES[option_name]
    value = _OPTION_VALUES[value_name]
    accepted = type(value) is declared and (type(value) is not float or math.isfinite(value))
    if accepted:
        assert check_backend_options({"k": value}, {"k": declared}, "stub") == {"k": value}
        return
    with pytest.raises(ValueError) as exc:
        check_backend_options({"k": value}, {"k": declared}, "stub")
    assert "inf" not in str(exc.value) and "nan" not in str(exc.value)


def test_a_parsed_overflowing_float_is_rejected():
    parsed = json.loads('{"ratio": 1e400}')
    assert parsed["ratio"] == _INF
    with pytest.raises(ValueError):
        check_backend_options(parsed, _SCHEMA, "stub")


@pytest.mark.parametrize("value", [None, [], ["flag"], "flag", 5, True])
def test_check_backend_options_rejects_a_non_object(value):
    with pytest.raises(TypeError):
        check_backend_options(value, _SCHEMA, "stub")


def test_check_backend_options_message_lists_accepted_keys_never_client_ones():
    with pytest.raises(ValueError) as exc:
        check_backend_options({"secret_key_zz": "secret_val_zz"}, _SCHEMA, "stub")
    message = str(exc.value)
    assert "secret_key_zz" not in message and "secret_val_zz" not in message
    for key in _SCHEMA:
        assert key in message
    with pytest.raises(ValueError) as exc:
        check_backend_options({"name": 123456789}, _SCHEMA, "stub")
    assert "123456789" not in str(exc.value)
    with pytest.raises(TypeError) as exc:
        check_backend_options(["secret_item_zz"], _SCHEMA, "stub")
    assert "secret_item_zz" not in str(exc.value)


def test_an_empty_schema_accepts_no_key():
    assert check_backend_options({}, {}, "stub") == {}
    with pytest.raises(ValueError):
        check_backend_options({"language_fallback": True}, {}, "stub")


def test_option_schema_of_a_backend_without_one_is_empty():
    class _Plain:
        async def open_stream(self, *, language=None):
            return None

    class _WithOptions:
        option_schema = {"flag": bool}

        async def open_stream(self, *, language=None, options=None):
            return None

    assert not isinstance(_Plain(), OptionsBackend)
    assert dict(option_schema_of(_Plain())) == {}
    assert isinstance(_WithOptions(), OptionsBackend)
    assert dict(option_schema_of(_WithOptions())) == {"flag": bool}


# ---------------------------------------------------------------------------
# docs/backends.md: every documented example matches the code
# ---------------------------------------------------------------------------

_BACKENDS_DOC = Path(__file__).resolve().parent.parent / "docs" / "backends.md"
_MOONSHINE_DOC_SERVED = ["en", "es"]  # the doc's `--model medium-streaming@en,es`


def _documented_examples() -> list[tuple[str, str, str | None]]:
    """The rows of the ``| Backend | `language` | Result |`` table in
    ``docs/backends.md`` as (backend, input, expected code or ``None`` for
    "fails")."""
    rows: list[tuple[str, str, str | None]] = []
    in_table = False
    for line in _BACKENDS_DOC.read_text(encoding="utf-8").splitlines():
        if line.startswith("| Backend | `language` | Result |"):
            in_table = True
            continue
        if not in_table:
            continue
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0].startswith("---"):
            continue
        backend, value, result = (c.strip("`") for c in cells)
        rows.append((backend, value, None if result == "fails" else result))
    return rows


def test_the_documented_examples_table_is_found_and_covers_every_matching_backend():
    rows = _documented_examples()
    assert {backend for backend, _, _ in rows} == {"mlx", "cohere", "nemotron", "moonshine"}
    assert any(expected is None for _, _, expected in rows)
    assert any(expected is not None for _, _, expected in rows)


@pytest.mark.parametrize(("backend", "value", "expected"), _documented_examples())
def test_documented_example_matches_the_code(nemotron_backend, backend, value, expected):
    def run():
        if backend == "mlx":
            from stt_server.backends.mlx_whisper import _normalize_language

            return _normalize_language(value)
        if backend == "cohere":
            from stt_server.backends.cohere import _normalize_language

            return _normalize_language(value)
        if backend == "nemotron":
            return nemotron_backend(NEMOTRON_PROMPT_DICTIONARY)._resolve_language(value)
        if backend == "moonshine":
            from stt_server.backends.moonshine import pick_served_language

            return pick_served_language(value, _MOONSHINE_DOC_SERVED)[0]
        raise AssertionError(f"documented backend {backend!r} has no checker")

    if expected is None:
        with pytest.raises(UnsupportedLanguageError):
            run()
    else:
        assert run() == expected
