"""``python -m stt_server prefetch`` (lean).

Nothing touches the network or the real Hugging Face cache: the download seam
``stt_server._hub.snapshot_download`` (the seam serve-time resolution shares)
builds fake snapshot folders under ``tmp_path``, and the progress seams (``_remote_files``, ``_repo_cache_dir``)
are stubbed.
"""

from __future__ import annotations

import fnmatch
import json
import sys
from pathlib import Path

import pytest

from stt_server import __main__ as M
from stt_server import _hub
from stt_server import prefetch as PF
from stt_server.backends import PINNED_REVISIONS

# The files each fake snapshot gets (enough to satisfy every backend's ``required``).
_FILES = {
    # Kyutai's loader reads these names from config.json (moshi_name defaults to
    # model.safetensors); Nemotron requires its own model_type; mlx and parakeet
    # need only a JSON object.
    "config.json": b'{"model_type": "nemotron_asr", "mimi_name": "mimi-x@1.safetensors", '
    b'"tokenizer_name": "tokenizer.model"}',
    "weights.safetensors": b"w" * 100,
    "model.safetensors": b"m" * 200,
    "mimi-x@1.safetensors": b"i" * 50,
    "tokenizer.model": b"t" * 10,
}


def _run(monkeypatch, capsys, *argv: str) -> tuple[int, list[dict], str]:
    monkeypatch.setattr(sys, "argv", ["stt_server", "prefetch", *argv])
    code = 0
    try:
        M.main()
    except SystemExit as exc:
        code = int(exc.code or 0)
    out, err = capsys.readouterr()
    return code, [json.loads(line) for line in out.splitlines() if line.strip()], err


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Stub the hub. ``cached`` holds repo ids already "on disk"."""
    cached: set[str] = set()
    calls: list[tuple[str, bool]] = []

    def fake(spec, *, local_files_only):
        calls.append((spec.repo_id, local_files_only))
        snap = tmp_path / "hub" / spec.repo_id.replace("/", "--")
        if local_files_only and spec.repo_id not in cached:
            raise FileNotFoundError(f"{spec.repo_id} not cached")
        if not local_files_only:
            snap.mkdir(parents=True, exist_ok=True)
            for name, data in _FILES.items():
                (snap / name).write_bytes(data)
            cached.add(spec.repo_id)
        return str(snap)

    monkeypatch.setattr(_hub, "snapshot_download", fake)
    monkeypatch.setattr(
        PF, "_remote_files", lambda spec: [(n, len(d), f"blob-{n}") for n, d in _FILES.items()]
    )
    monkeypatch.setattr(
        PF, "_repo_cache_dir", lambda repo: tmp_path / "cache" / repo.replace("/", "--")
    )
    return cached, calls


def test_specs_echo_needs_nothing():
    assert PF.specs_for("echo", None) == []


@pytest.mark.parametrize(
    ("backend", "repo"),
    [
        ("mlx", "mlx-community/whisper-large-v3-turbo"),
        ("parakeet", "mlx-community/parakeet-tdt-0.6b-v3"),
        ("nemotron", "mlx-community/nemotron-3.5-asr-streaming-0.6b"),
        ("kyutai", "kyutai/stt-1b-en_fr-mlx"),
    ],
)
def test_specs_default_repos(backend, repo):
    (spec,) = PF.specs_for(backend, None)
    assert spec.repo_id == repo
    assert spec.required, "every model spec names the files that make it complete"


def test_specs_parakeet_fetches_only_its_two_files():
    (spec,) = PF.specs_for("parakeet", None)
    assert spec.allow_patterns == ("config.json", "model.safetensors")


def test_specs_explicit_model_wins():
    (spec,) = PF.specs_for("mlx", "mlx-community/whisper-small")
    assert spec.repo_id == "mlx-community/whisper-small"


def test_mlx_default_matches_cli_default():
    from stt_server.backends.mlx_whisper import DEFAULT_MLX_MODEL

    assert DEFAULT_MLX_MODEL == M._DEFAULT_MLX_MODEL


def test_check_json_uncached_then_cached(fake_hub, monkeypatch, capsys):
    _cached, calls = fake_hub
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 0
    assert [e["event"] for e in events] == ["check", "summary"]
    assert events[-1]["cached"] is False
    assert all(local for _repo, local in calls)  # --check never goes online

    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--json")
    assert code == 0
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    summary = events[-1]
    assert summary["cached"] is True
    assert summary["size_bytes"] == sum(len(d) for d in _FILES.values())


def test_check_incomplete_snapshot_is_not_cached(fake_hub, tmp_path, monkeypatch, capsys):
    cached, _ = fake_hub
    snap = tmp_path / "hub" / "kyutai--stt-1b-en_fr-mlx"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")  # an interrupted download: no weights
    cached.add("kyutai/stt-1b-en_fr-mlx")
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 0 and events[-1]["cached"] is False


def _quantized_kyutai_hub(tmp_path, monkeypatch):
    """A fake hub whose Kyutai repo names a q4 LM and also holds other weights."""
    config = (
        b'{"mimi_name": "mimi-x.safetensors", "moshi_name": "model.q4.safetensors",'
        b' "tokenizer_name": "tok.model"}'
    )
    remote = {
        "config.json": config,
        "mimi-x.safetensors": b"i" * 50,
        "model.q4.safetensors": b"q" * 40,
        "model.q8.safetensors": b"8" * 80,
        "model.safetensors": b"m" * 200,
        "tok.model": b"t" * 10,
    }
    snap = tmp_path / "hub" / "kyutai-q4"
    downloaded: list[tuple[str, ...]] = []

    def fake(spec, *, local_files_only):
        if local_files_only:
            if not snap.exists():
                raise FileNotFoundError("not cached")
            return str(snap)
        downloaded.append(spec.allow_patterns)
        snap.mkdir(parents=True, exist_ok=True)
        for name, data in remote.items():
            if any(fnmatch.fnmatch(name, p) for p in spec.allow_patterns or ("*",)):
                (snap / name).write_bytes(data)
        return str(snap)

    monkeypatch.setattr(_hub, "snapshot_download", fake)
    monkeypatch.setattr(
        PF,
        "_remote_files",
        lambda spec: [
            (n, len(d), f"blob-{n}")
            for n, d in remote.items()
            if any(fnmatch.fnmatch(n, p) for p in spec.allow_patterns or ("*",))
        ],
    )
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: tmp_path / "cache" / "kyutai-q4")
    return snap, downloaded


def test_kyutai_prefetch_follows_quantized_moshi_name(tmp_path, monkeypatch, capsys):
    snap, downloaded = _quantized_kyutai_hub(tmp_path, monkeypatch)
    code, events, _ = _run(
        monkeypatch, capsys, "--backend", "kyutai", "--model", "kyutai/q4", "--json"
    )
    assert code == 0, events
    # config first, then exactly the files config.json names -- not every *.safetensors.
    assert downloaded[0] == ("config.json",)
    assert set(downloaded[1]) == {
        "config.json",
        "mimi-x.safetensors",
        "model.q4.safetensors",
        "tok.model",
    }
    assert sorted(p.name for p in snap.iterdir()) == sorted(downloaded[1])
    assert not (snap / "model.safetensors").exists()
    assert not (snap / "model.q8.safetensors").exists()
    progress = [e for e in events if e["event"] == "progress"]
    assert progress[-1]["files_total"] == 4  # config + mimi + q4 + tokenizer, not all six

    code, events, _ = _run(
        monkeypatch, capsys, "--backend", "kyutai", "--model", "kyutai/q4", "--check", "--json"
    )
    assert code == 0 and events[-1]["cached"] is True


def test_kyutai_check_uses_named_weights_not_model_safetensors(tmp_path, monkeypatch, capsys):
    snap, _ = _quantized_kyutai_hub(tmp_path, monkeypatch)
    snap.mkdir(parents=True)
    (snap / "config.json").write_bytes(
        b'{"mimi_name": "mimi-x.safetensors", "moshi_name": "model.q4.safetensors",'
        b' "tokenizer_name": "tok.model"}'
    )
    for name in ("mimi-x.safetensors", "tok.model", "model.safetensors"):
        (snap / name).write_bytes(b"x")
    # model.safetensors is present but the config names the q4 file, which is not.
    code, events, _ = _run(
        monkeypatch, capsys, "--backend", "kyutai", "--model", "kyutai/q4", "--check", "--json"
    )
    assert code == 0 and events[-1]["cached"] is False
    (snap / "model.q4.safetensors").write_bytes(b"x")
    code, events, _ = _run(
        monkeypatch, capsys, "--backend", "kyutai", "--model", "kyutai/q4", "--check", "--json"
    )
    assert events[-1]["cached"] is True


def test_check_echo_is_always_cached(monkeypatch, capsys):
    code, events, _ = _run(monkeypatch, capsys, "--backend", "echo", "--check", "--json")
    assert code == 0
    assert events == [
        {"event": "summary", "backend": "echo", "model": None, "cached": True, "size_bytes": 0}
    ]


@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize("model", ["/definitely/missing/model", "some/repo"])
def test_echo_refuses_an_explicit_model(monkeypatch, capsys, check, model):
    """Echo takes no model: an explicit ``--model`` (local path or repo id) is
    a ConfigError in check and fetch, never silently dropped and reported
    cached / complete."""
    argv = ["--backend", "echo", "--model", model, "--json"]
    if check:
        argv.append("--check")
    code, events, _ = _run(monkeypatch, capsys, *argv)
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ConfigError"
    assert not any(e["event"] in ("summary", "complete") for e in events)


def test_fetch_json_event_order(fake_hub, monkeypatch, capsys):
    monkeypatch.setattr(PF, "_PROGRESS_INTERVAL_S", 0.01)
    code, events, _ = _run(monkeypatch, capsys, "--backend", "parakeet", "--json")
    assert code == 0
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and kinds[-2:] == ["done", "complete"]
    assert set(kinds) <= {"start", "progress", "done", "complete"}
    for e in events:
        if e["event"] == "progress":
            assert 0 <= e["downloaded_bytes"] <= e["total_bytes"]
    assert events[-1]["backend"] == "parakeet" and events[-1]["cached"] is True


def test_fetch_progress_counts_only_uncached_and_reaches_total(tmp_path, monkeypatch, capsys):
    """Already-cached blobs are excluded from total/files_total (TTS semantics);
    a partial .incomplete blob counts toward downloaded; the last progress event
    before ``done`` is complete."""
    monkeypatch.setattr(PF, "_PROGRESS_INTERVAL_S", 0.01)
    cache = tmp_path / "cache" / "mlx-community--parakeet-tdt-0.6b-v3"
    blobs = cache / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "blob-config.json").write_bytes(b"{}")  # already cached
    (blobs / "blob-model.safetensors.incomplete").write_bytes(b"m" * 80)  # interrupted
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: cache)
    monkeypatch.setattr(
        PF,
        "_remote_files",
        lambda spec: [
            ("config.json", 2, "blob-config.json"),
            ("model.safetensors", 200, "blob-model.safetensors"),
        ],
    )

    def fake(spec, *, local_files_only):
        # Let the reporter observe the partial blob, then finish the download.
        import time

        time.sleep(0.1)
        (blobs / "blob-model.safetensors.incomplete").rename(blobs / "blob-model.safetensors")
        (blobs / "blob-model.safetensors").write_bytes(b"m" * 200)
        snap = tmp_path / "hub" / "p"
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_bytes(b"{}")
        (snap / "model.safetensors").write_bytes(b"x")
        return str(snap)

    monkeypatch.setattr(_hub, "snapshot_download", fake)
    code, events, _ = _run(monkeypatch, capsys, "--backend", "parakeet", "--json")
    assert code == 0
    progress = [e for e in events if e["event"] == "progress"]
    assert progress, events
    assert all(e["total_bytes"] == 200 and e["files_total"] == 1 for e in progress)
    assert progress[0]["downloaded_bytes"] == 80 and progress[0]["files_done"] == 0
    last = progress[-1]
    assert last["downloaded_bytes"] == last["total_bytes"] == 200
    assert last["files_done"] == last["files_total"] == 1
    assert [e["event"] for e in events[-3:]] == ["progress", "done", "complete"]


def test_fetch_progress_unknown_blob_ids_still_reach_total(fake_hub, monkeypatch, capsys):
    monkeypatch.setattr(PF, "_remote_files", lambda spec: [("model.safetensors", 200)])
    code, events, _ = _run(monkeypatch, capsys, "--backend", "parakeet", "--json")
    assert code == 0
    last = [e for e in events if e["event"] == "progress"][-1]
    assert last["downloaded_bytes"] == last["total_bytes"] == 200
    assert last["files_done"] == last["files_total"] == 1


def test_fetch_failure_is_error_event(monkeypatch, capsys):
    class _HubError(Exception):
        pass

    _HubError.__module__ = "huggingface_hub.errors"

    def broken(spec, *, local_files_only):
        raise _HubError("503 Service Unavailable")

    monkeypatch.setattr(_hub, "snapshot_download", broken)
    monkeypatch.setattr(PF, "_remote_files", lambda spec: [])
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: Path("/nonexistent"))
    code, events, _ = _run(monkeypatch, capsys, "--backend", "mlx", "--json")
    assert code == 1
    err = events[-1]
    assert err["event"] == "error" and err["code"] == "ModelDownloadError"
    assert err["repo"] == "mlx-community/whisper-large-v3-turbo"


def test_fetch_builtin_connection_error_is_download_error(monkeypatch, capsys):
    """A bare ConnectionError during a fetch is a download failure (phase-tagged)."""

    def reset(spec, *, local_files_only):
        raise ConnectionResetError("peer reset")

    monkeypatch.setattr(_hub, "snapshot_download", reset)
    monkeypatch.setattr(PF, "_remote_files", lambda spec: [])
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: Path("/nonexistent"))
    code, events, _ = _run(monkeypatch, capsys, "--backend", "mlx", "--json")
    assert code == 1 and events[-1]["code"] == "ModelDownloadError"


def test_missing_huggingface_hub_is_clean_error(monkeypatch, capsys):
    def no_hub(spec, *, local_files_only):
        raise ModuleNotFoundError("No module named 'huggingface_hub'", name="huggingface_hub")

    monkeypatch.setattr(_hub, "snapshot_download", no_hub)
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ModuleNotFoundError"


@pytest.mark.parametrize("check", [True, False])
def test_malformed_repo_id_is_config_error_in_check_and_fetch(monkeypatch, capsys, check):
    """``--check`` must not turn a malformed Hub repo id into ``cached: false``
    (exit 0): both prefetch paths report ``ConfigError``."""

    class HFValidationError(ValueError):
        pass

    HFValidationError.__module__ = "huggingface_hub.errors"

    def invalid(spec, *, local_files_only):
        raise HFValidationError("Repo id must be in the form 'repo_name'")

    monkeypatch.setattr(_hub, "snapshot_download", invalid)
    monkeypatch.setattr(PF, "_remote_files", lambda spec: [])
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: Path("/nonexistent"))
    args = ["--backend", "mlx", "--model", "bad repo", "--json"] + (["--check"] if check else [])
    code, events, _ = _run(monkeypatch, capsys, *args)
    assert code == 1
    assert [e["event"] for e in events if e["event"] in ("check", "summary")] == []
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ConfigError"
    assert events[-1]["repo"] == "bad repo"


def _complete_local_model(path: Path) -> Path:
    path.mkdir()
    for name, data in _FILES.items():
        (path / name).write_bytes(data)
    return path


@pytest.mark.parametrize("backend", ["mlx", "parakeet", "nemotron"])
def test_complete_local_model_path_needs_no_download(
    fake_hub, tmp_path, monkeypatch, capsys, backend
):
    _cached, calls = fake_hub
    model = _complete_local_model(tmp_path / backend)
    code, events, _ = _run(
        monkeypatch, capsys, "--backend", backend, "--model", str(model), "--check", "--json"
    )
    assert code == 0 and events[-1]["cached"] is True and calls == []


@pytest.mark.parametrize("state", ["missing", "incomplete"])
@pytest.mark.parametrize("check", [True, False])
def test_invalid_local_model_path_is_uncached_or_fetch_error(
    fake_hub, tmp_path, monkeypatch, capsys, state, check
):
    _cached, calls = fake_hub
    model = tmp_path / state
    if state == "incomplete":
        model.mkdir()
        (model / "config.json").write_text("{}")
    argv = ["--backend", "mlx", "--model", str(model), "--json"]
    if check:
        argv.append("--check")

    code, events, _ = _run(monkeypatch, capsys, *argv)

    if check:
        assert code == 0
        assert events[-1]["event"] == "summary"
        assert events[-1]["cached"] is False
    else:
        assert code == 1
        assert events[-1]["event"] == "error"
        assert not any(event["event"] == "complete" for event in events)
    assert calls == []


@pytest.mark.parametrize("check", [True, False])
def test_kyutai_rejects_local_model_paths(tmp_path, monkeypatch, capsys, check):
    model = _complete_local_model(tmp_path / "kyutai")
    argv = ["--backend", "kyutai", "--model", str(model), "--json"]
    if check:
        argv.append("--check")

    code, events, _ = _run(monkeypatch, capsys, *argv)

    assert code == 1
    assert events[-1]["event"] == "error"
    assert "local" in events[-1]["message"].lower()


def test_local_model_uses_backend_required_patterns(tmp_path, monkeypatch, capsys):
    model = tmp_path / "custom"
    model.mkdir()
    (model / "sentinel.bin").write_bytes(b"ok")
    monkeypatch.setattr(
        PF,
        "_module_specs",
        lambda loaded, selected: [PF.SnapshotSpec(selected, required=("sentinel.bin",))],
    )

    code, events, _ = _run(
        monkeypatch, capsys, "--backend", "mlx", "--model", str(model), "--check", "--json"
    )

    assert code == 0
    assert events[-1]["cached"] is True


@pytest.mark.parametrize(
    "weights,cached",
    [
        ("weights.safetensors", True),
        ("weights.npz", True),
        ("weights.txt", False),  # matches ``weights.*``; mlx_whisper never reads it
        ("sub/weights.safetensors", False),  # the loader opens model_path / name only
    ],
)
def test_mlx_complete_means_the_files_its_loader_opens(
    tmp_path, monkeypatch, capsys, weights, cached
):
    """An mlx snapshot is complete only with ``config.json`` and
    ``weights.safetensors`` or ``weights.npz`` (the only two weight files
    ``mlx_whisper.load_models.load_model`` opens); no ``weights.*`` glob."""
    model = tmp_path / "custom"
    (model / weights).parent.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text("{}")
    (model / weights).write_bytes(b"w")
    _code, events, _ = _run(
        monkeypatch, capsys, "--backend", "mlx", "--model", str(model), "--check", "--json"
    )
    assert events[-1]["cached"] is cached


def test_human_check_output(fake_hub, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["stt_server", "prefetch", "--backend", "parakeet", "--check"])
    M.main()
    out = capsys.readouterr().out
    pin = PINNED_REVISIONS["mlx-community/parakeet-tdt-0.6b-v3"]
    assert f"mlx-community/parakeet-tdt-0.6b-v3@{pin}: missing" in out
    assert "parakeet: not cached" in out


def test_prefetch_requires_backend(monkeypatch, capsys):
    code, _events, err = _run(monkeypatch, capsys)
    assert code == 2 and "--backend" in err


def _fake_hub_with_config(tmp_path, monkeypatch, config: bytes | None, drop: str | None = None):
    files = dict(_FILES)
    if config is None:
        files.pop("config.json")
    else:
        files["config.json"] = config
    if drop:
        files.pop(drop)

    def fake(spec, *, local_files_only):
        snap = tmp_path / "hub" / spec.repo_id.replace("/", "--")
        snap.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (snap / name).write_bytes(data)
        return str(snap)

    monkeypatch.setattr(_hub, "snapshot_download", fake)
    monkeypatch.setattr(PF, "_remote_files", lambda spec: [])
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: tmp_path / "cache")


@pytest.mark.parametrize(
    ("backend", "config", "drop"),
    [
        ("parakeet", _FILES["config.json"], "model.safetensors"),  # incomplete snapshot
        ("kyutai", b"{not json", None),  # corrupt config.json
        ("kyutai", b'{"tokenizer_name": "tokenizer.model"}', None),  # missing mimi_name
        ("kyutai", b'{"mimi_name": "*.safetensors", "tokenizer_name": "t.model"}', None),
        ("kyutai", b"null", None),  # valid JSON, not an object
        ("kyutai", b"[1, 2]", None),
    ],
)
def test_unusable_snapshot_is_model_invalid_not_download_error(
    tmp_path, monkeypatch, capsys, backend, config, drop
):
    """Nothing network-related failed: neither ModelDownloadError nor the
    generic BackendStartError/ConfigError (prefetch never starts a backend)."""
    _fake_hub_with_config(tmp_path, monkeypatch, config, drop)
    code, events, _ = _run(monkeypatch, capsys, "--backend", backend, "--json")
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ModelInvalidError"


@pytest.mark.parametrize("check", [True, False])
def test_invalid_local_model_is_model_invalid(tmp_path, monkeypatch, capsys, check):
    model = tmp_path / "incomplete"
    model.mkdir()
    (model / "config.json").write_text("{}")
    argv = ["--backend", "mlx", "--model", str(model), "--json"]
    if check:
        argv.append("--check")
    code, events, _ = _run(monkeypatch, capsys, *argv)
    if check:
        assert code == 0 and events[-1]["cached"] is False
    else:
        assert code == 1 and events[-1]["code"] == "ModelInvalidError"


@pytest.mark.parametrize(
    "name",
    [
        "*.safetensors",
        "../evil.safetensors",
        "sub/model.safetensors",
        "m[1].bin",
        "x|config.json",
        "",
        7,
    ],
)
def test_kyutai_config_names_must_be_plain_filenames(name):
    from stt_server.backends import kyutai as K

    config = {"mimi_name": name, "tokenizer_name": "tokenizer.model"}
    with pytest.raises(ValueError):
        K.weight_files(config)
    config = {"mimi_name": "mimi@1.safetensors", "tokenizer_name": "t.model", "moshi_name": name}
    with pytest.raises(ValueError):
        K.weight_files(config)


def test_kyutai_glob_config_never_reads_as_cached(tmp_path, monkeypatch, capsys):
    """A config naming ``*.safetensors`` must not match whatever ``.safetensors``
    file exists while the literal file the loader requests is absent."""
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps({"mimi_name": "*.safetensors", "tokenizer_name": "tokenizer.model"})
    )
    (snap / "model.safetensors").write_bytes(b"m")
    (snap / "tokenizer.model").write_bytes(b"t")
    monkeypatch.setattr(_hub, "snapshot_download", lambda spec, *, local_files_only: str(snap))
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 0 and events[-1]["cached"] is False


@pytest.mark.parametrize("check", [True, False])
def test_unexpandable_tilde_model_is_a_missing_local_model(monkeypatch, capsys, check):
    """``~nobody/x`` (``expanduser`` raises ``RuntimeError``) is a missing
    local model, not a BackendStartError."""
    argv = ["--backend", "mlx", "--model", "~no_such_user_7f3a_r8/model", "--json"]
    if check:
        argv.append("--check")
    code, events, _ = _run(monkeypatch, capsys, *argv)
    if check:
        assert code == 0 and events[-1]["event"] == "summary"
        assert events[-1]["cached"] is False
    else:
        assert code == 1 and events[-1]["code"] == "ModelInvalidError"


def test_kyutai_pipe_name_never_reads_as_cached(tmp_path, monkeypatch, capsys):
    """``|`` is not an alternatives delimiter: a config naming
    ``model.q8.safetensors|config.json`` never passes completeness on
    ``config.json`` alone (the loader requests the literal name)."""
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps(
            {
                "mimi_name": "mimi.safetensors",
                "moshi_name": "model.q8.safetensors|config.json",
                "tokenizer_name": "tokenizer.model",
            }
        )
    )
    (snap / "mimi.safetensors").write_bytes(b"i")
    (snap / "tokenizer.model").write_bytes(b"t")
    monkeypatch.setattr(_hub, "snapshot_download", lambda spec, *, local_files_only: str(snap))
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 0 and events[-1]["cached"] is False
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--json")
    assert code == 1 and events[-1]["code"] == "ModelInvalidError"


def test_required_string_entry_is_one_literal_name(tmp_path):
    """A plain string entry is one literal name, never split; ordered
    alternatives are a ``FirstExisting`` entry."""
    from stt_server.snapshot import FirstExisting, SnapshotSpec, snapshot_complete

    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        SnapshotSpec("org/x", required=("x|config.json",))
    assert snapshot_complete(tmp_path, (FirstExisting(("x", "config.json")),)) is True


def _mlx_hub(tmp_path, monkeypatch, weights: str):
    """A fake hub whose mlx repo holds ``config.json`` + ``weights`` only."""
    files = {"config.json": b"{}", weights: b"w" * 7}

    def fake(spec, *, local_files_only):
        snap = tmp_path / "hub" / spec.repo_id.replace("/", "--")
        if not local_files_only:
            snap.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                (snap / name).write_bytes(data)
        elif not snap.is_dir():
            raise FileNotFoundError("not cached")
        return str(snap)

    monkeypatch.setattr(_hub, "snapshot_download", fake)
    monkeypatch.setattr(
        PF, "_remote_files", lambda spec: [(n, len(d), f"blob-{n}") for n, d in files.items()]
    )
    monkeypatch.setattr(PF, "_repo_cache_dir", lambda repo: tmp_path / "cache")


@pytest.mark.parametrize(("weights", "ok"), [("weights.npz", True), ("weights.txt", False)])
def test_mlx_weight_alternatives_through_hub_check_and_fetch(
    tmp_path, monkeypatch, capsys, weights, ok
):
    """The ``weights.safetensors``/``weights.npz`` alternative holds for every
    consumer (Hub fetch validation, Hub check), not only a local
    ``--check``."""
    _mlx_hub(tmp_path, monkeypatch, weights)
    code, events, _ = _run(monkeypatch, capsys, "--backend", "mlx", "--json")
    if ok:
        assert code == 0 and events[-1]["event"] == "complete"
    else:
        assert code == 1 and events[-1]["code"] == "ModelInvalidError"
    code, events, _ = _run(monkeypatch, capsys, "--backend", "mlx", "--check", "--json")
    assert code == 0 and events[-1]["cached"] is ok


@pytest.mark.parametrize(("weights", "ok"), [("weights.npz", True), ("weights.txt", False)])
def test_mlx_weight_alternatives_through_local_fetch(tmp_path, monkeypatch, capsys, weights, ok):
    model = tmp_path / "custom"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / weights).write_bytes(b"w")
    code, events, _ = _run(monkeypatch, capsys, "--backend", "mlx", "--model", str(model), "--json")
    if ok:
        assert code == 0 and events[-1]["event"] == "complete"
    else:
        assert code == 1 and events[-1]["code"] == "ModelInvalidError"
        assert (
            "weights.safetensors (or, when it does not exist, weights.npz)"
            in (events[-1]["message"])
        )


@pytest.mark.parametrize("config", [b"null", b"[]", b'"x"', b"3"])
def test_kyutai_check_non_object_config_is_not_cached(tmp_path, monkeypatch, capsys, config):
    """``--check`` reports a cached config.json that is valid JSON but not an
    object as ``cached: false`` (an incomplete snapshot), not a crash
    classified as BackendStartError."""
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_bytes(config)
    monkeypatch.setattr(_hub, "snapshot_download", lambda spec, *, local_files_only: str(snap))
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 0 and events[-1]["event"] == "summary" and events[-1]["cached"] is False


@pytest.mark.parametrize("check", [True, False])
def test_prefetch_unknown_or_unsupported_backend_input_is_config_error(
    tmp_path, monkeypatch, capsys, check
):
    """ConfigError is now raised explicitly (a bare ValueError no longer maps to
    it): a local path for a backend that cannot load one stays a ConfigError."""
    model = tmp_path / "local"
    model.mkdir()
    argv = ["--backend", "kyutai", "--model", str(model), "--json"]
    if check:
        argv.append("--check")
    code, events, _ = _run(monkeypatch, capsys, *argv)
    assert code == 1 and events[-1]["code"] == "ConfigError"


# ---------------------------------------------------------------------------
# moonshine: ``SnapshotSpec`` check/fetch callables over a fake
# ``moonshine_voice.download`` (no wheel, no network)
# ---------------------------------------------------------------------------

_MS_DEFAULT_REPO = "moonshine-voice/medium-streaming-en"


@pytest.fixture
def fake_moonshine(monkeypatch, tmp_path):
    from _fake_moonshine import install

    return install(monkeypatch, tmp_path / "moonshine-cache")


def _ms(monkeypatch, capsys, *argv: str):
    return _run(monkeypatch, capsys, "--backend", "moonshine", *argv)


def test_hf_specs_keep_no_callables():
    """The shared contract: Hugging Face specs leave ``check``/``fetch`` unset."""
    from stt_server.snapshot import SnapshotSpec

    assert SnapshotSpec("a/b").check is None and SnapshotSpec("a/b").fetch is None
    for backend in ("mlx", "parakeet", "nemotron", "kyutai"):
        for spec in PF.specs_for(backend, None):
            assert spec.check is None and spec.fetch is None


def test_snapshot_spec_check_and_fetch_come_as_a_pair():
    """``prefetch`` treats ``check`` and ``fetch`` as a pair, so one alone is rejected."""
    from stt_server.snapshot import SnapshotSpec

    def check(spec):
        return None

    def fetch(spec, progress):
        return "/x"

    assert SnapshotSpec("a/b", check=check, fetch=fetch).check is check
    assert SnapshotSpec("a/b").fetch is None
    with pytest.raises(ValueError, match="both check and fetch"):
        SnapshotSpec("a/b", check=check)
    with pytest.raises(ValueError, match="both check and fetch"):
        SnapshotSpec("a/b", fetch=fetch)


def test_moonshine_uncached_then_cached(fake_moonshine, monkeypatch, capsys):
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 0
    assert [e["event"] for e in events] == ["check", "summary"]
    assert events[0]["repo"] == _MS_DEFAULT_REPO
    assert events[0]["revision"] == fake_moonshine.version
    assert events[-1]["cached"] is False
    assert fake_moonshine.downloads == [], "--check never goes online"

    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 0 and events[-1]["event"] == "complete" and events[-1]["cached"] is True
    assert fake_moonshine.downloads == [("en", "medium-streaming")]

    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 0
    assert events[0]["cached"] is True and events[-1]["cached"] is True
    assert events[-1]["size_bytes"] == fake_moonshine.total_size("en", "medium-streaming")
    assert fake_moonshine.downloads == [("en", "medium-streaming")], "--check did not refetch"


def test_moonshine_fetches_the_whole_served_set(fake_moonshine, monkeypatch, capsys):
    code, events, _ = _ms(monkeypatch, capsys, "--model", "small-streaming@en,es", "--json")
    assert code == 0
    starts = [e["repo"] for e in events if e["event"] == "start"]
    assert starts == ["moonshine-voice/small-streaming-en", "moonshine-voice/small-streaming-es"]
    assert sorted(fake_moonshine.downloads) == [
        ("en", "small-streaming"),
        ("es", "small-streaming"),
    ]


@pytest.mark.parametrize("damage", ["missing-file", "truncated-file"])
def test_moonshine_incomplete_snapshot_is_not_cached(fake_moonshine, monkeypatch, capsys, damage):
    root = Path(fake_moonshine.write_model("en", "medium-streaming"))
    victim = sorted(root.iterdir())[0]
    if damage == "missing-file":
        victim.unlink()
    else:
        victim.write_bytes(victim.read_bytes()[:-3])
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 0
    assert events[0]["cached"] is False and events[-1]["cached"] is False
    assert fake_moonshine.downloads == []


def test_moonshine_check_with_a_populated_cache_but_one_language_missing(
    fake_moonshine, monkeypatch, capsys
):
    fake_moonshine.write_model("en", "small-streaming")
    code, events, _ = _ms(
        monkeypatch, capsys, "--model", "small-streaming@en,es", "--check", "--json"
    )
    assert code == 0
    cached = {e["repo"]: e["cached"] for e in events if e["event"] == "check"}
    assert cached == {
        "moonshine-voice/small-streaming-en": True,
        "moonshine-voice/small-streaming-es": False,
    }
    assert events[-1]["cached"] is False


def test_moonshine_fetch_event_order_and_fields(fake_moonshine, monkeypatch, capsys):
    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 0
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and kinds[-2:] == ["done", "complete"]
    assert set(kinds[1:-2]) <= {"progress"}
    start, done, complete = events[0], events[-2], events[-1]
    assert start["repo"] == _MS_DEFAULT_REPO
    assert start["revision"] == fake_moonshine.version and start["kind"] == "model"
    assert done["repo"] == _MS_DEFAULT_REPO
    assert done["size_bytes"] == fake_moonshine.total_size("en", "medium-streaming")
    assert Path(done["path"]).is_dir()
    assert complete["backend"] == "moonshine" and complete["cached"] is True
    assert complete["size_bytes"] == done["size_bytes"]
    for e in events[1:-2]:
        assert {"repo", "downloaded_bytes", "total_bytes", "files_done", "files_total"} <= set(e)


def test_moonshine_fetch_failure_reports_the_repo(fake_moonshine, monkeypatch, capsys):
    fake_moonshine.raise_on_download = RuntimeError("cdn returned 503")
    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["repo"] == _MS_DEFAULT_REPO
    assert events[-1]["event"] != "complete" and "complete" not in [e["event"] for e in events]


def test_moonshine_connection_error_is_a_download_error(fake_moonshine, monkeypatch, capsys):
    fake_moonshine.raise_on_download = ConnectionResetError("peer reset")
    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 1 and events[-1]["code"] == "ModelDownloadError"
    assert events[-1]["repo"] == _MS_DEFAULT_REPO


def test_moonshine_failed_fetch_leaves_the_set_not_cached(fake_moonshine, monkeypatch, capsys):
    fake_moonshine.raise_on_download = RuntimeError("cdn returned 503")
    _ms(monkeypatch, capsys, "--json")
    fake_moonshine.raise_on_download = None
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 0 and events[-1]["cached"] is False


def test_moonshine_corrupt_snapshot_after_fetch_is_model_invalid(
    fake_moonshine, monkeypatch, capsys
):
    """Same size, wrong bytes: the library's size-only acceptance would pass it, so the
    check must compute CRC32C itself and report ``ModelInvalidError``."""
    fake_moonshine.corrupt_downloads = True
    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ModelInvalidError"
    assert events[-1]["repo"] == _MS_DEFAULT_REPO


def test_moonshine_prefetch_repairs_a_size_matching_corrupt_file_once(
    fake_moonshine, monkeypatch, capsys
):
    """Same size, bad CRC32C: the library would accept it, so prefetch deletes the bad file
    and downloads it again (once); the snapshot then verifies and reads as cached."""
    root = Path(fake_moonshine.write_model("en", "medium-streaming", corrupt=True))
    good = fake_moonshine.file_bytes("en", "medium-streaming", "decoder.onnx")
    assert (root / "decoder.onnx").read_bytes() != good
    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 0 and events[-1]["event"] == "complete"
    assert fake_moonshine.downloads == [("en", "medium-streaming")], "exactly one re-download"
    assert (root / "decoder.onnx").read_bytes() == good
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 0 and events[-1]["cached"] is True
    assert fake_moonshine.downloads == [("en", "medium-streaming")]


def test_moonshine_prefetch_still_corrupt_after_one_redownload_names_the_path(
    fake_moonshine, monkeypatch, capsys
):
    """The library's post-download CRC32C check raises naming only the file name (and
    leaves nothing on disk); prefetch's error names the full destination path."""
    root = Path(fake_moonshine.write_model("en", "medium-streaming", corrupt=True))
    fake_moonshine.corrupt_downloads = True  # the CDN copy is bad too
    code, events, _ = _ms(monkeypatch, capsys, "--json")
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ModelInvalidError"
    assert events[-1]["repo"] == _MS_DEFAULT_REPO
    # the first file the download reaches; every cached file was corrupt and removed
    assert str(root / "encoder.onnx") in events[-1]["message"], "the full path is named"
    assert "CRC32C mismatch for encoder.onnx" in events[-1]["message"]
    assert not (root / "encoder.onnx").exists(), "the bad copy is never kept"
    assert fake_moonshine.downloads == [("en", "medium-streaming")], "one re-download, no loop"


def test_moonshine_check_reports_corruption_with_the_path_and_deletes_nothing(
    fake_moonshine, monkeypatch, capsys
):
    root = Path(fake_moonshine.write_model("en", "medium-streaming", corrupt=True))
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 1 and events[-1]["code"] == "ModelInvalidError"
    assert str(root) in events[-1]["message"]
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    assert fake_moonshine.downloads == []


def test_moonshine_corrupt_cached_snapshot_is_never_reported_cached(
    fake_moonshine, monkeypatch, capsys
):
    fake_moonshine.write_model("en", "medium-streaming", corrupt=True)
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    # either a clean "not cached" summary or a model-invalid error, never ``cached: true``
    assert events[-1].get("cached") is not True
    if events[-1]["event"] == "error":
        assert code == 1 and events[-1]["code"] == "ModelInvalidError"
    else:
        assert code == 0 and events[-1]["cached"] is False


def test_moonshine_missing_extra_is_a_clean_error_without_the_hub_hint(monkeypatch, capsys):
    import builtins

    real = builtins.__import__

    def blocked(name, *a, **k):
        if name == "moonshine_voice" or name.startswith("moonshine_voice."):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return real(name, *a, **k)

    for m in [m for m in sys.modules if m.split(".")[0] == "moonshine_voice"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.delitem(sys.modules, "stt_server.backends.moonshine", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked)
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ModuleNotFoundError"
    assert "huggingface_hub" not in events[-1]["message"], "the hint is conditional"
    assert "moonshine" in events[-1]["message"]


def test_moonshine_missing_transitive_dependency_has_no_hub_hint(
    fake_moonshine, monkeypatch, capsys
):
    """The hint is keyed on the spec type (``check``/``fetch`` set), not on message text: a
    moonshine spec never gets it, whichever module is missing."""
    import stt_server.backends.moonshine as MS

    def missing(*_a, **_k):
        raise ModuleNotFoundError("No module named 'filelock'", name="filelock")

    monkeypatch.setattr(MS, "_import_package", missing)
    code, events, _ = _ms(monkeypatch, capsys, "--check", "--json")
    assert code == 1 and events[-1]["code"] == "ModuleNotFoundError"
    assert "filelock" in events[-1]["message"]
    assert "huggingface_hub" not in events[-1]["message"]


@pytest.mark.parametrize("check", [True, False])
def test_hf_missing_transitive_dependency_keeps_the_hub_hint(monkeypatch, capsys, check):
    """Unchanged since before the moonshine backend: any missing module on the Hugging Face
    path (here ``filelock``, which ``huggingface_hub`` needs) gets the hint."""

    def no_filelock(spec, *, local_files_only):
        raise ModuleNotFoundError("No module named 'filelock'", name="filelock")

    monkeypatch.setattr(_hub, "snapshot_download", no_filelock)
    argv = ("--backend", "kyutai", "--json") + (("--check",) if check else ())
    code, events, _ = _run(monkeypatch, capsys, *argv)
    assert code == 1 and events[-1]["code"] == "ModuleNotFoundError"
    assert "filelock" in events[-1]["message"]
    assert (
        "prefetch needs huggingface_hub, which every model extra installs"
        in (events[-1]["message"])
    )


def test_missing_huggingface_hub_hint_is_kept_for_hf_backends(monkeypatch, capsys):
    def no_hub(spec, *, local_files_only):
        raise ModuleNotFoundError("No module named 'huggingface_hub'", name="huggingface_hub")

    monkeypatch.setattr(_hub, "snapshot_download", no_hub)
    code, events, _ = _run(monkeypatch, capsys, "--backend", "kyutai", "--check", "--json")
    assert code == 1 and "huggingface_hub" in events[-1]["message"]


@pytest.mark.parametrize("check", [True, False])
def test_moonshine_local_model_path_is_refused(
    fake_moonshine, tmp_path, monkeypatch, capsys, check
):
    model = tmp_path / "some-dir"
    model.mkdir()
    argv = ["--model", str(model), "--json"] + (["--check"] if check else [])
    code, events, _ = _ms(monkeypatch, capsys, *argv)
    assert code == 1
    assert events[-1]["event"] == "error" and events[-1]["code"] == "ConfigError"
    assert fake_moonshine.downloads == []


@pytest.mark.parametrize("model", ["@ko", "@uk", "base@es", "bogus-arch", "@xx"])
@pytest.mark.parametrize("check", [True, False])
def test_moonshine_invalid_spec_is_a_config_error(
    fake_moonshine, monkeypatch, capsys, model, check
):
    argv = ["--model", model, "--json"] + (["--check"] if check else [])
    code, events, _ = _ms(monkeypatch, capsys, *argv)
    assert code == 1 and events[-1]["code"] == "ConfigError"
    assert fake_moonshine.downloads == []


@pytest.mark.parametrize(
    ("model", "bad_repo"),
    [
        # the first language is valid, a later one is not
        ("medium-streaming@en,es", "moonshine-voice/medium-streaming-es"),
        ("base@en,ja", "moonshine-voice/base-ja"),
        ("@en,xx", "moonshine-voice/default-xx"),
        ("@en,ko", "moonshine-voice/default-ko"),
        # the first language is the invalid one
        ("@xx,en", "moonshine-voice/default-xx"),
    ],
    ids=["medium-streaming@en,es", "base@en,ja", "@en,xx", "@en,ko", "@xx,en"],
)
@pytest.mark.parametrize("cache", ["empty", "corrupt", "healthy"])
@pytest.mark.parametrize("check", [True, False])
def test_moonshine_multi_language_spec_is_refused_before_any_download(
    fake_moonshine, monkeypatch, capsys, model, bad_repo, cache, check
):
    """A spec serve's ``build_served`` refuses at ``start()`` is refused by ``--check`` and by a
    fetch before any cached file is read or any language downloads, whatever the cache holds
    for the valid languages, and the error's ``repo`` names the language that is invalid."""
    import stt_server.backends.moonshine as MS

    arch, langs = MS.parse_model_spec(model)
    seeded: dict[Path, bytes] = {}
    for code in langs:
        if cache == "empty":
            break
        try:
            resolved = MS.resolve_arch(code, arch, fake_moonshine.catalog)
        except Exception:  # noqa: BLE001 - the invalid language has nothing to seed
            continue
        root = Path(fake_moonshine.write_model(code, resolved, corrupt=cache == "corrupt"))
        seeded.update({p: p.read_bytes() for p in root.iterdir()})
    crc_reads: list[str] = []
    dfile = sys.modules["moonshine_voice.download_file"]
    real_crc = dfile.crc32c_file
    monkeypatch.setattr(dfile, "crc32c_file", lambda p: crc_reads.append(str(p)) or real_crc(p))

    argv = ["--model", model, "--json"] + (["--check"] if check else [])
    code, events, _ = _ms(monkeypatch, capsys, *argv)

    assert code == 1 and events[-1]["code"] == "ConfigError", events[-1]
    assert events[-1]["repo"] == bad_repo
    assert repr(bad_repo.rsplit("-", 1)[1]) in events[-1]["message"]
    assert fake_moonshine.downloads == []
    assert crc_reads == [], "no cached file is read before the spec is refused"
    assert {p: p.read_bytes() for p in seeded} == seeded, "no cached file is touched"
    assert not any(e.get("event") in ("check", "progress", "done", "complete") for e in events)


def test_same_named_cwd_dir_is_a_model_name_for_a_backend_without_local_paths(
    tmp_path, monkeypatch, capsys
):
    """``base`` is a moonshine/whisper-style name; a ``./base`` directory in the cwd
    must not turn it into a local path (serve accepts the same spec)."""
    (tmp_path / "base").mkdir()
    monkeypatch.chdir(tmp_path)
    seen: list[tuple[str, str | None]] = []

    def specs_for(backend, model):
        seen.append((backend, model))
        return [
            PF.SnapshotSpec(
                "moonshine-voice/base-en",
                revision="1",
                check=lambda spec: ("/cache/base", 1),
                fetch=lambda spec, progress: "/cache/base",
            )
        ]

    monkeypatch.setattr(PF, "specs_for", specs_for)

    code, events, _ = _run(
        monkeypatch, capsys, "--backend", "moonshine", "--model", "base", "--check", "--json"
    )

    assert code == 0, events
    assert seen == [("moonshine", "base")]


def test_model_is_local_ignores_cwd_names_only_for_backends_without_local_paths(
    tmp_path, monkeypatch
):
    from stt_server.backends import model_is_local

    (tmp_path / "base").mkdir()
    monkeypatch.chdir(tmp_path)
    assert model_is_local("base") is True
    assert model_is_local("base", "mlx") is True
    assert model_is_local("base", "moonshine") is False
    assert model_is_local("base", "kyutai") is False
    assert model_is_local("./base", "moonshine") is True


def test_one_local_or_hub_rule_and_one_path_conversion():
    """``backends.model_is_local`` is the only local-or-Hub decision and
    ``snapshot.local_model_path`` the only local-reference-to-path conversion:
    no other module defines either or calls ``expanduser`` on a model."""
    import ast

    from stt_server import snapshot

    root = Path(snapshot.__file__).parent
    deciders, expanders = [], []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and (
                "is_local" in node.name or "local_model" in node.name
            ):
                deciders.append(f"{path.relative_to(root)}:{node.name}")
            if isinstance(node, ast.Attribute) and node.attr == "expanduser":
                expanders.append(str(path.relative_to(root)))
    assert sorted(deciders) == [
        "backends/__init__.py:model_is_local",
        "snapshot.py:local_model_path",
    ]
    # ``__main__`` and ``client`` expand socket paths, not model references.
    assert sorted(expanders) == ["__main__.py", "client.py", "snapshot.py"], expanders
    assert not hasattr(PF, "is_local_model")


# --- fetch_spec on a local directory goes through the one resolve ------------------


def _local_snapshot(root: Path, files: dict[str, bytes]) -> Path:
    root.mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


def test_fetch_spec_on_a_missing_local_directory_is_model_invalid(tmp_path):
    from stt_server import supervise

    missing = tmp_path / "nowhere"
    (spec,) = PF.local_specs_for("parakeet", str(missing))
    with pytest.raises(FileNotFoundError) as exc:
        PF.fetch_spec(spec, None, "parakeet")
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"


def test_fetch_spec_on_an_incomplete_local_directory_is_model_invalid(tmp_path):
    from stt_server import supervise

    snap = _local_snapshot(tmp_path / "partial", {"config.json": b"{}"})
    (spec,) = PF.local_specs_for("parakeet", str(snap))
    with pytest.raises(Exception) as exc:
        PF.fetch_spec(spec, None, "parakeet")
    assert supervise.classify_startup_error(exc.value)[0] == "ModelInvalidError"


def test_fetch_spec_on_a_complete_local_directory_emits_done_with_a_str_path(tmp_path):
    snap = _local_snapshot(
        tmp_path / "whole",
        {"config.json": _FILES["config.json"], "model.safetensors": _FILES["model.safetensors"]},
    )
    (spec,) = PF.local_specs_for("parakeet", str(snap))
    events: list[dict] = []
    row = PF.fetch_spec(spec, events.append, "parakeet")
    done = [e for e in events if e["event"] == "done"]
    assert len(done) == 1 and done[0] == row
    assert isinstance(row["path"], str) and Path(row["path"]) == snap.absolute()


# --- the prefetch-repo tag: one named attribute, set through one helper -------------


def test_tag_prefetch_repo_sets_the_named_attribute_and_overwrites():
    from stt_server.snapshot import PREFETCH_REPO_ATTR, tag_prefetch_repo

    exc = ValueError("boom")
    assert getattr(exc, PREFETCH_REPO_ATTR, None) is None
    tag_prefetch_repo(exc, "org/a")
    assert getattr(exc, PREFETCH_REPO_ATTR) == "org/a"
    tag_prefetch_repo(exc, "org/b")  # the default overwrites
    assert getattr(exc, PREFETCH_REPO_ATTR) == "org/b"


def test_tag_prefetch_repo_keep_existing_form():
    """``overwrite=False`` (the prefetch drivers' form) keeps a repo already tagged and
    tags an untagged exception."""
    from stt_server.snapshot import PREFETCH_REPO_ATTR, tag_prefetch_repo

    exc = ValueError("boom")
    tag_prefetch_repo(exc, "org/a", overwrite=False)
    assert getattr(exc, PREFETCH_REPO_ATTR) == "org/a"
    tag_prefetch_repo(exc, "org/b", overwrite=False)
    assert getattr(exc, PREFETCH_REPO_ATTR) == "org/a"


def test_prefetch_repo_attribute_is_stt_namespaced():
    """The tag lands on third-party exceptions, so it carries the ``_stt_`` prefix its
    sibling tags use."""
    import stt_server.snapshot as S

    assert S.PREFETCH_REPO_ATTR == "_stt_prefetch_repo"


def test_tag_prefetch_repo_leaves_an_exception_without_attributes_untagged():
    from stt_server.snapshot import PREFETCH_REPO_ATTR, tag_prefetch_repo

    class Frozen(Exception):
        def __setattr__(self, name, value):
            raise AttributeError(name)

    exc = Frozen("y")
    tag_prefetch_repo(exc, "org/a")  # must not raise over the error being reported
    assert getattr(exc, PREFETCH_REPO_ATTR, None) is None
