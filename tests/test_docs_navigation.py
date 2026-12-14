"""Documentation ownership, navigation, and README landing-page checks."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
GUIDES = sorted((REPO_ROOT / "docs").glob("*.md"))
DOCS = sorted((REPO_ROOT / "docs").rglob("*.md"))
MARKDOWN = [README, *DOCS]

_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\((<[^>]+>|[^\s)]+)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_EXPLICIT_ANCHOR_RE = re.compile(r'<a id="([^"]+)"></a>')


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _anchors(path: Path) -> set[str]:
    """Return heading slugs and explicit anchors outside fenced code blocks."""
    anchors: set[str] = set()
    counts: Counter[str] = Counter()
    fenced = False
    for line in _text(path).splitlines():
        if line.startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        anchors.update(_EXPLICIT_ANCHOR_RE.findall(line))
        if (match := _HEADING_RE.match(line)) is None:
            continue
        heading = re.sub(r"<[^>]+>", "", match.group(2)).replace("`", "")
        slug = re.sub(r"[^\w\- ]", "", heading.lower(), flags=re.UNICODE)
        slug = re.sub(r"\s+", "-", slug.strip())
        suffix = counts[slug]
        counts[slug] += 1
        anchors.add(f"{slug}-{suffix}" if suffix else slug)
    return anchors


def _link_failures(sources: list[Path], root: Path = REPO_ROOT) -> list[str]:
    failures: list[str] = []
    for source in sources:
        for line_number, line in enumerate(_text(source).splitlines(), 1):
            for raw_target in _LINK_RE.findall(line):
                target = raw_target.removeprefix("<").removesuffix(">")
                parsed = urlsplit(target)
                if parsed.scheme or parsed.netloc:
                    continue
                relative = unquote(parsed.path)
                destination = (source.parent / relative).resolve() if relative else source
                if not destination.exists():
                    failures.append(f"{source.relative_to(root)}:{line_number}: missing {target}")
                    continue
                if parsed.fragment and destination.is_file():
                    anchor = unquote(parsed.fragment)
                    if anchor not in _anchors(destination):
                        failures.append(
                            f"{source.relative_to(root)}:{line_number}: "
                            f"missing anchor #{anchor} in "
                            f"{destination.relative_to(root)}"
                        )
    return failures


def test_relative_markdown_links_and_anchors_resolve() -> None:
    failures = _link_failures(MARKDOWN)
    assert failures == [], "\n".join(failures)


def test_changelog_links_and_anchors_resolve() -> None:
    failures = _link_failures([CHANGELOG])
    assert failures == [], "\n".join(failures)


def test_changelog_links_timings_to_their_owning_benchmark_page() -> None:
    # docs/testing.md keeps a compatibility anchor, so only the target text can
    # show the changelog points at the page that owns the numbers.
    text = _text(CHANGELOG)
    assert "docs/benchmarks.md#nemotron-decode-timings" in text
    assert "docs/testing.md#nemotron-decode-timings" not in text


def test_link_check_rejects_a_missing_file_and_a_missing_anchor(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Real heading\n", encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "[ok](docs/guide.md#real-heading)\n"
        "[no file](docs/gone.md)\n"
        "[no anchor](docs/guide.md#absent)\n",
        encoding="utf-8",
    )
    assert _link_failures([changelog], root=tmp_path) == [
        "CHANGELOG.md:2: missing docs/gone.md",
        "CHANGELOG.md:3: missing anchor #absent in docs/guide.md",
    ]


def test_readme_is_a_compact_safe_landing_page() -> None:
    text = _text(README)
    assert len(text.splitlines()) <= 180
    assert len(text.split()) <= 1_200
    assert "uv run --no-sync python -m stt_server serve" in text
    assert "--socket-path ~/Library/Caches/pipecat-stt/stt.sock" in text
    assert "--host 127.0.0.1 --port 9900" in text
    assert "Loopback TCP has no peer-uid check" in text
    assert "--auth-token-file /absolute/path/to/token" in text
    assert "python -m stt_server <serve flags>" in text

    for anchor in (
        "v1-scope",
        "running-the-server",
        "managing-agents-with-just",
        "smoke-tests",
        "choosing-a-backend-and-model",
        "prefetching-models",
        "supervised-mode",
        "error-codes-per-repo",
        "adding-a-backend",
    ):
        assert f'<a id="{anchor}"></a>' in text


def test_moved_testing_topics_keep_their_previous_anchors() -> None:
    testing_anchors = _anchors(REPO_ROOT / "docs" / "testing.md")
    assert {
        "testing-and-benchmarks",
        "timeouts-and-interruption",
        "launchd-harness-isolation",
        "checking-real-agents-remain-unchanged",
        "teardown-and-spare-resources",
        "ab-benchmark-whisper-vs-parakeet",
        "cohere-decode-timings",
        "nemotron-decode-timings",
    } <= testing_anchors
    assert "latency-benchmark" in _anchors(REPO_ROOT / "docs" / "backends.md")


def test_detailed_guides_do_not_depend_on_readme_anchors() -> None:
    offenders = [path.name for path in GUIDES if re.search(r"(?:\.\./)?README\.md#", _text(path))]
    assert offenders == []


def test_detailed_topics_have_one_canonical_owner() -> None:
    expected = {
        "## Prefetching and cache checks": "backends.md",
        "## Whisper hallucination suppression": "backends.md",
        "### Stable process error codes": "architecture.md",
        "## Implementation checklist": "contributing.md",
    }
    for heading, owner in expected.items():
        actual = [path.name for path in GUIDES if heading in _text(path)]
        assert actual == [owner], f"{heading!r} owners: {actual}"


def test_relocated_contract_tokens_are_preserved() -> None:
    backends = _text(REPO_ROOT / "docs" / "backends.md")
    architecture = _text(REPO_ROOT / "docs" / "architecture.md")
    contributing = _text(REPO_ROOT / "docs" / "contributing.md")

    for token in (
        "PINNED_REVISIONS",
        "mlx-community/whisper-large-v3-turbo",
        "mlx-community/parakeet-tdt-0.6b-v3",
        "mlx-community/nemotron-3.5-asr-streaming-0.6b",
        "kyutai/stt-1b-en_fr-mlx",
        "medium-streaming@en",
        "ModelInvalidError",
        "PIPECAT_STT_WHISPER_CONDITION_ON_PREVIOUS_TEXT",
        "PIPECAT_STT_WHISPER_DEGENERATE_TOKEN_RATIO",
        "`1`/`true`/`yes`/`on`",
        "Kyutai accepts Hub repository IDs only",
    ):
        assert token in backends
    assert backends.count("raw utterance audio (PII)") == 2

    for code in (
        "EADDRINUSE",
        "EACCES",
        "ModuleNotFoundError",
        "ModelDownloadError",
        "ModelInvalidError",
        "ConfigError",
        "BackendStartError",
    ):
        assert code in architecture

    for token in (
        "TranscriptionBackend",
        "SnapshotSpec",
        "DecodeGuardMixin",
        "snapshot.download_phase()",
        "BackendEntry",
        "tests/test_backend_registry.py",
    ):
        assert token in contributing


# A direct installer run defaults to backend mlx and label pipecat.stt-server, so
# an installer command shown next to the Cohere-only transcript-mode variable
# must name the Cohere agent itself or it reinstalls the default Whisper agent.
# Invariant: in every doc and help text, each installer invocation in a paragraph
# that mentions the variable sets PIPECAT_STT_BACKEND=cohere and the Cohere
# label `just stt-install cohere` uses.
_COHERE_MODE_VAR = "PIPECAT_STT_COHERE_TRANSCRIPT_MODE"
_INSTALL_RE = re.compile(r"install_stt_agent\.sh\s+install\b")
_HELP_SOURCES = [
    CHANGELOG,
    REPO_ROOT / "justfile",
    *sorted((REPO_ROOT / "scripts").glob("*.sh")),
    *sorted((REPO_ROOT / "scripts").glob("*.py")),
]


def _cohere_label() -> str:
    match = re.search(r'cohere\)\s+label="([^"]+)"', _text(REPO_ROOT / "justfile"))
    assert match, "justfile _resolve has no cohere label"
    return match.group(1)


def _paragraphs(text: str) -> list[str]:
    """Blank-line separated blocks (a comment-only line counts as blank), each
    with comment markers stripped and whitespace collapsed."""
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if not stripped:
            if current:
                blocks.append(" ".join(current))
            current = []
        else:
            current.append(stripped)
    if current:
        blocks.append(" ".join(current))
    return blocks


def _installer_commands(paragraph: str) -> list[str]:
    """Each installer invocation with the environment assignments before it: the
    enclosing inline code span, else the paragraph text up to the invocation."""
    commands = []
    for match in _INSTALL_RE.finditer(paragraph):
        start = paragraph.rfind("`", 0, match.start())
        end = paragraph.find("`", match.end())
        inside_span = start != -1 and paragraph.count("`", 0, match.start()) % 2 == 1
        if inside_span and end != -1:
            commands.append(paragraph[start + 1 : end])
        else:
            commands.append(paragraph[: match.end()])
    return commands


def test_documented_cohere_installer_runs_name_the_cohere_agent() -> None:
    label = _cohere_label()
    checked = 0
    for path in [*MARKDOWN, *_HELP_SOURCES]:
        for paragraph in _paragraphs(_text(path)):
            if _COHERE_MODE_VAR not in paragraph:
                continue
            for command in _installer_commands(paragraph):
                checked += 1
                where = f"{path.relative_to(REPO_ROOT)}: {command!r}"
                assert "PIPECAT_STT_BACKEND=cohere" in command, where
                assert f"PIPECAT_STT_LABEL={label}" in command, where
    assert checked, "no documented direct installer run for the cohere transcript mode"


def test_installer_command_check_rejects_a_bare_invocation() -> None:
    bare = (
        f"Export {_COHERE_MODE_VAR} before `just stt-install cohere` (or "
        "`scripts/install_stt_agent.sh install`)."
    )
    (command,) = _installer_commands(_paragraphs(bare)[0])
    assert "PIPECAT_STT_BACKEND=cohere" not in command
