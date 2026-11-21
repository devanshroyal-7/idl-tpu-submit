"""Laptop CLI auth, port-forward parsing, and subcommands. No cluster calls."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest

import submit_tpu


def test_hub_token_is_sent_as_token_scheme(monkeypatch):
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "hub-tok")
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://unused")

    def boom(*_a, **_k):
        raise AssertionError("gcloud should not run inside a notebook pod")

    monkeypatch.setattr(submit_tpu.subprocess, "run", boom)
    assert submit_tpu._auth_header() == "token hub-tok"


def test_gcloud_identity_token(monkeypatch):
    monkeypatch.delenv("JUPYTERHUB_API_TOKEN", raising=False)
    monkeypatch.delenv("TPU_SUBMIT_AUDIENCE", raising=False)
    monkeypatch.setattr(submit_tpu, "_CACHED_GOOGLE_TOKEN", None)
    seen = []

    class Proc:
        stdout = "id-token\n"
        stderr = ""

    def run(cmd, **_kw):
        seen.append(cmd)
        return Proc()

    monkeypatch.setattr(submit_tpu.subprocess, "run", run)
    assert submit_tpu._auth_header() == "Bearer id-token"
    assert seen == [["gcloud", "auth", "print-identity-token", "--audiences=tpu-submit"]]
    # Cached for the process, so a log poll does not spawn gcloud again.
    assert submit_tpu._auth_header() == "Bearer id-token"
    assert len(seen) == 1


def test_gcloud_login_hint(monkeypatch):
    monkeypatch.delenv("JUPYTERHUB_API_TOKEN", raising=False)
    monkeypatch.setattr(submit_tpu, "_CACHED_GOOGLE_TOKEN", None)

    def run(cmd, **_kw):
        raise subprocess.CalledProcessError(1, cmd, stderr="no active account")

    monkeypatch.setattr(submit_tpu.subprocess, "run", run)
    with pytest.raises(submit_tpu.SubmitError, match="gcloud auth login"):
        submit_tpu._auth_header()


def test_missing_gcloud(monkeypatch):
    monkeypatch.delenv("JUPYTERHUB_API_TOKEN", raising=False)
    monkeypatch.setattr(submit_tpu, "_CACHED_GOOGLE_TOKEN", None)

    def run(*_a, **_k):
        raise FileNotFoundError("gcloud")

    monkeypatch.setattr(submit_tpu.subprocess, "run", run)
    with pytest.raises(submit_tpu.SubmitError, match="gcloud auth login"):
        submit_tpu._auth_header()


def test_port_forward_parses_local_url(monkeypatch):
    class Proc:
        def __init__(self):
            self.stdout = io.StringIO("Forwarding from 127.0.0.1:34567 -> 8080\n")
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(submit_tpu.subprocess, "Popen", lambda *_a, **_k: Proc())
    url = submit_tpu._PortForward("cmu-idl").start()
    assert url == "http://127.0.0.1:34567"


def test_cli_run_packs_cwd_and_follow(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("print(1)\n")
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://example")
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "t")
    seen = {}

    def fake_submit(script, args=(), root=None, follow=False, dataset="default", **_kw):
        seen.update(script=script, args=list(args), root=str(root), follow=follow, dataset=dataset)
        return submit_tpu.Job("20260101-000000-abcd", {"id": "20260101-000000-abcd", "state": "queued"})

    monkeypatch.setattr(submit_tpu, "submit", fake_submit)
    assert submit_tpu.main(["run", "--entry", "train.py", "--config", "config.yaml", "--follow"]) == 0
    assert seen["script"] == "train.py"
    assert seen["args"] == ["--config", "config.yaml"]
    assert seen["root"] == str(tmp_path)
    assert seen["follow"] is True


def test_starter_template_client_matches_notebooks():
    root = Path(__file__).resolve().parents[1]
    notebook = (root / "notebooks" / "submit_tpu.py").read_bytes()
    starter = (root / "starter_template" / "submit_tpu.py").read_bytes()
    assert notebook == starter


def test_detach_message_names_the_cli(monkeypatch):
    monkeypatch.setattr(submit_tpu, "_CLI_MODE", True)
    monkeypatch.setattr(submit_tpu, "_CLI_PREFIX", " --port-forward")
    text = submit_tpu._detach_message("20260101-000000-abcd")
    assert "still running" in text
    assert "logs 20260101-000000-abcd --follow" in text
    assert "--port-forward" in text
    assert "cancel 20260101-000000-abcd" in text
