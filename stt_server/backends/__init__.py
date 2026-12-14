"""Optional backend implementations. Import lazily to avoid hard deps.

``BACKENDS`` is the single registry of ``--backend`` names: the CLI's choices,
the backend-aware ``--model`` default, the constructor, and the ``prefetch``
module map are all derived from it. Stdlib-only (no backend module is imported
here), so the CLI can read it at every launch without pulling ``mlx_whisper``
(numpy) or an optional extra.

A backend module named here must define the class named in its entry and a
module-level ``prefetch_specs(model) -> list[SnapshotSpec]`` (see
``stt_server.backend`` for the optional hooks a backend may implement).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from ..errors import ConfigError

# Default model per backend: single definitions, re-exported by each backend
# module (``backends.parakeet.DEFAULT_PARAKEET_MODEL`` etc.).
DEFAULT_MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
# ``parakeet-tdt-0.6b-v3`` is the package's own CLI default.
DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
DEFAULT_NEMOTRON_MODEL = "mlx-community/nemotron-3.5-asr-streaming-0.6b"
DEFAULT_KYUTAI_MODEL = "kyutai/stt-1b-en_fr-mlx"
# Moonshine's ``--model`` is a spec, not a repo id: ``[<arch>][@<lang>[,<lang>...]]``
# (see ``backends.moonshine.parse_model_spec``).
DEFAULT_MOONSHINE_MODEL = "medium-streaming@en"
# Cohere Transcribe 2 (2B). ``cohere-transcribe-2.0-nano`` (450M) is the small variant.
DEFAULT_COHERE_MODEL = "CohereLabs/cohere-transcribe-2.0"
COHERE_NANO_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"

# Hub commit each pinned default loads, so a push to the repo's ``main`` cannot
# change the weights under a released server. Keyed by the exact repo id: any
# other ``--model`` (including a local path) is unpinned and follows ``main``.
# Bump a SHA only after re-running the live decode tests against it.
# ``moonshine`` has deliberately NO entry: its weights do not come from the Hub,
# so the pin is the exact ``moonshine-voice`` version in ``pyproject.toml`` (which
# fixes the model URLs), not a commit SHA.
PINNED_REVISIONS: dict[str, str] = {
    DEFAULT_MLX_MODEL: "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
    DEFAULT_KYUTAI_MODEL: "2b995724eef1e964b7ccb6a762b35a665c4abe0d",
    DEFAULT_PARAKEET_MODEL: "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15",
    DEFAULT_NEMOTRON_MODEL: "e550040c0478027ed679b2b6b0d055502c103663",
    # Both Cohere checkpoints were live-decoded (2B and Nano, auto and en) on
    # mlx-audio 0.6.10; Nano is pinned too because it is the documented small variant.
    DEFAULT_COHERE_MODEL: "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b",
    COHERE_NANO_MODEL: "bb5db01cc62986c11ea68c7e141ca95a262cc35b",
}


# Cohere ``transcript_mode`` values: "clean" drops fillers and most stutters,
# "verbatim" keeps them. Here, not in ``backends.cohere``, so the plist renderer
# validates ``PIPECAT_STT_COHERE_TRANSCRIPT_MODE`` with the backend's own rule
# without importing the backend.
COHERE_TRANSCRIPT_MODES = ("clean", "verbatim")
DEFAULT_COHERE_TRANSCRIPT_MODE = "clean"


def normalize_cohere_transcript_mode(raw: str | None) -> str:
    """``raw`` stripped and lower-cased; blank or ``None`` is the default mode.

    Raises :class:`~stt_server.errors.ConfigError` for anything else, so a bad
    value is reported as configuration, not as a backend failure.
    """
    if raw is not None and not isinstance(raw, str):
        raise ConfigError(f"cohere transcript mode must be a string, not {type(raw).__name__}")
    mode = (raw or "").strip().lower() or DEFAULT_COHERE_TRANSCRIPT_MODE
    if mode not in COHERE_TRANSCRIPT_MODES:
        raise ConfigError(
            f"cohere transcript mode must be one of {', '.join(COHERE_TRANSCRIPT_MODES)}, "
            f"not {raw!r} (PIPECAT_STT_COHERE_TRANSCRIPT_MODE)"
        )
    return mode


# mlx-whisper's language table (``mlx_whisper.tokenizer.LANGUAGES``, code -> name)
# and the extra names its ``TO_LANGUAGE_CODE`` accepts, copied from mlx-whisper
# 0.4.3 so the registry stays stdlib-only. ``transcribe`` accepts exactly these
# codes and names; ``backends.mlx_whisper`` declares them as its ``LanguageSet``.
WHISPER_LANGUAGES: dict[str, str] = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
    "yue": "cantonese",
}
WHISPER_LANGUAGE_EXTRA_NAMES: dict[str, str] = {
    "burmese": "my",
    "valencian": "ca",
    "flemish": "nl",
    "haitian": "ht",
    "letzeburgesch": "lb",
    "pushto": "ps",
    "panjabi": "pa",
    "moldavian": "ro",
    "moldovan": "ro",
    "sinhalese": "si",
    "castilian": "es",
    "mandarin": "zh",
}


def pinned_revision(model: str | None) -> str | None:
    """The pinned Hub commit for ``model``, or ``None`` when it is not a pinned default."""
    return PINNED_REVISIONS.get(model) if model else None


@dataclass(frozen=True)
class BackendEntry:
    """How the CLI reaches one backend without importing it up front."""

    #: Dotted module path, or ``None`` for the built-in echo backend.
    module: str | None
    #: Backend class name inside ``module``.
    class_name: str | None
    #: The ``--model`` default when none is given (``None``: the backend has none).
    default_model: str | None
    #: Whether ``prefetch --model <local dir>`` is supported.
    local_model_paths: bool = True


BACKENDS: dict[str, BackendEntry] = {
    "echo": BackendEntry(None, None, None),
    "mlx": BackendEntry("stt_server.backends.mlx_whisper", "MLXWhisperBackend", DEFAULT_MLX_MODEL),
    "parakeet": BackendEntry(
        "stt_server.backends.parakeet", "ParakeetBackend", DEFAULT_PARAKEET_MODEL
    ),
    "nemotron": BackendEntry(
        "stt_server.backends.nemotron", "NemotronBackend", DEFAULT_NEMOTRON_MODEL
    ),
    "cohere": BackendEntry("stt_server.backends.cohere", "CohereBackend", DEFAULT_COHERE_MODEL),
    # The kyutai loader fetches by Hub repo id (``_hub.file_download``) only.
    "kyutai": BackendEntry(
        "stt_server.backends.kyutai",
        "KyutaiBackend",
        DEFAULT_KYUTAI_MODEL,
        local_model_paths=False,
    ),
    # Weights come from the ``moonshine-voice`` package's CDN (sizes and CRC32C from
    # its wheel), not a local dir.
    "moonshine": BackendEntry(
        "stt_server.backends.moonshine",
        "MoonshineBackend",
        DEFAULT_MOONSHINE_MODEL,
        local_model_paths=False,
    ),
}


_EXPLICIT_PATH_PREFIXES = ("/", "./", "../", "~")


def model_is_local(model: str, backend: str | None = None) -> bool:
    """True when ``model`` names a local directory rather than a Hub repo id, for
    ``backend`` (``None``: a backend that takes local paths). The one
    local-or-Hub decision, for ``prefetch`` and every backend that resolves a
    Hub snapshot (``snapshot.local_model_path`` turns a local one into a path):

    - An explicit path form (``/``, ``./``, ``../``, ``~``) is always local.
    - A pinned default is always a Hub id, even when a directory of that name
      exists in the working directory: the pin is what the release was tested
      against, and a stray directory must not replace it.
    - A backend that takes no local paths (``local_model_paths=False``:
      moonshine, kyutai) takes a name, never a bare path.
    - Otherwise a bare name is local when it exists.
    """
    if model.startswith(_EXPLICIT_PATH_PREFIXES):
        return True
    entry = BACKENDS.get(backend) if backend is not None else None
    if model in PINNED_REVISIONS or (entry is not None and not entry.local_model_paths):
        return False
    return Path(model).exists()


def local_reference(model: str) -> str:
    """``model`` as an explicit local path: unchanged when it already has a path
    form (``/``, ``./``, ``../``, ``~``), else ``./<model>``. For a caller that
    already knows the user asked for a local directory, so the one local-or-Hub
    decision (``model_is_local``) cannot turn a bare name into a Hub id."""
    return model if model.startswith(_EXPLICIT_PATH_PREFIXES) else f"./{model}"


def local_paths_refused(backend: str) -> ConfigError:
    """The one refusal of a local ``--model`` path by a backend that takes none
    (``local_model_paths=False``), raised by ``prefetch`` and by the backend
    itself, so both report the same ``ConfigError``."""
    return ConfigError(f"the {backend} backend does not support local model paths")


@dataclass(frozen=True)
class LoadedBackend:
    """A registry entry with its module imported (``import_backend``'s result)."""

    name: str
    entry: BackendEntry
    #: The imported backend module, or ``None`` for the built-in echo backend.
    module: ModuleType | None

    @property
    def cls(self) -> type | None:
        """The backend class (``None`` for echo)."""
        if self.module is None:
            return None
        return getattr(self.module, self.entry.class_name)


def import_backend(name: str) -> LoadedBackend:
    """Look ``--backend name`` up and import its module lazily.

    The one registry lookup for the CLI constructor and ``prefetch``: callers
    read the entry, module and class from the result instead of indexing
    ``BACKENDS`` again. An unknown name raises :class:`~stt_server.errors.ConfigError`
    (the CLI boundary turns it into its exit message / error event).
    """
    try:
        entry = BACKENDS[name]
    except KeyError:
        raise ConfigError(f"unknown backend: {name!r}") from None
    if entry.module is None:
        return LoadedBackend(name, entry, None)
    import importlib

    return LoadedBackend(name, entry, importlib.import_module(entry.module))
