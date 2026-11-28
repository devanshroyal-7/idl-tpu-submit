"""Laptop CLI auth, port-forward parsing, and subcommands. No cluster calls."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest

import submit_tpu


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No real tpu_course.json, saved sign-in, or env from the machine running the tests."""
    for var in ("JUPYTERHUB_API_TOKEN", "TPU_SUBMIT_AUDIENCE", "TPU_SUBMIT_URL",
                "TPU_OAUTH_CLIENT_ID", "TPU_OAUTH_CLIENT_SECRET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("IDL_TPU_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(submit_tpu, "_course_config", lambda: {})
    monkeypatch.setattr(submit_tpu, "_CACHED_GOOGLE_TOKEN", None)
    monkeypatch.setattr(submit_tpu, "_CACHED_COURSE_TOKEN", None)


def _jwt(claims: dict) -> str:
    import base64
    import json

    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"h.{body}.sig"


class _Resp:
    def __init__(self, status, data):
        self.status_code = status
        self._data = data
        self.text = str(data)

    def json(self):
        return self._data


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
    # User accounts cannot choose an audience, so no --audiences unless one is set.
    assert seen == [["gcloud", "auth", "print-identity-token"]]
    # Cached for the process, so a log poll does not spawn gcloud again.
    assert submit_tpu._auth_header() == "Bearer id-token"
    assert len(seen) == 1


def test_gcloud_audience_only_when_set(monkeypatch):
    monkeypatch.setenv("TPU_SUBMIT_AUDIENCE", "tpu-submit")
    seen = []

    class Proc:
        stdout = "sa-token"
        stderr = ""

    monkeypatch.setattr(submit_tpu.subprocess, "run", lambda cmd, **_k: seen.append(cmd) or Proc())
    assert submit_tpu._auth_header() == "Bearer sa-token"
    assert seen == [["gcloud", "auth", "print-identity-token", "--audiences=tpu-submit"]]


def test_course_client_needs_login(monkeypatch):
    monkeypatch.setattr(submit_tpu, "_course_config", lambda: {"client_id": "cid", "client_secret": "s"})
    monkeypatch.setattr(submit_tpu.subprocess, "run", lambda *a, **k: pytest.fail("no gcloud with a course client"))
    with pytest.raises(submit_tpu.SubmitError, match="submit_tpu.py login"):
        submit_tpu._auth_header()


def test_course_token_refreshes_and_caches(monkeypatch):
    import time

    monkeypatch.setattr(submit_tpu, "_course_config", lambda: {"client_id": "cid", "client_secret": "s"})
    submit_tpu._save_refresh_token("cid", "refresh-1", "a@andrew.cmu.edu")
    token = _jwt({"email": "a@andrew.cmu.edu", "exp": time.time() + 3600})
    posts = []

    def post(url, data, timeout):
        posts.append(data)
        return _Resp(200, {"id_token": token})

    monkeypatch.setattr(submit_tpu.requests, "post", post)
    assert submit_tpu._auth_header() == f"Bearer {token}"
    assert submit_tpu._auth_header() == f"Bearer {token}"
    assert len(posts) == 1
    assert posts[0]["grant_type"] == "refresh_token" and posts[0]["refresh_token"] == "refresh-1"
    # A refresh token saved for another client is ignored.
    monkeypatch.setattr(submit_tpu, "_course_config", lambda: {"client_id": "other"})
    assert submit_tpu._load_refresh_token("other") is None


def test_revoked_refresh_token_asks_for_login(monkeypatch):
    monkeypatch.setattr(submit_tpu, "_course_config", lambda: {"client_id": "cid"})
    submit_tpu._save_refresh_token("cid", "old", "a@andrew.cmu.edu")
    monkeypatch.setattr(submit_tpu.requests, "post", lambda *a, **k: _Resp(400, {"error": "invalid_grant"}))
    with pytest.raises(submit_tpu.SubmitError, match="login"):
        submit_tpu._course_identity_token()


def test_saved_credentials_are_private(monkeypatch, tmp_path):
    submit_tpu._save_refresh_token("cid", "r", "a@andrew.cmu.edu")
    path = tmp_path / "cfg" / "credentials.json"
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    submit_tpu.logout()
    assert not path.exists()


def test_login_loopback_flow(monkeypatch):
    import threading
    import time
    import urllib.parse
    import urllib.request

    monkeypatch.setattr(submit_tpu, "_course_config", lambda: {"client_id": "cid", "client_secret": "s"})
    id_token = _jwt({"email": "a@andrew.cmu.edu", "exp": time.time() + 3600})
    exchanged = {}

    def fake_browser(url):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert q["scope"] == ["openid email"] and q["code_challenge_method"] == ["S256"]
        target = f"{q['redirect_uri'][0]}/?code=abc&state={q['state'][0]}"
        threading.Thread(target=lambda: urllib.request.urlopen(target, timeout=5).read(), daemon=True).start()
        return True

    def post(url, data, timeout):
        exchanged.update(data)
        return _Resp(200, {"id_token": id_token, "refresh_token": "r-1"})

    monkeypatch.setattr("webbrowser.open", fake_browser)
    monkeypatch.setattr(submit_tpu.requests, "post", post)
    assert submit_tpu.login(timeout=10) == "a@andrew.cmu.edu"
    assert exchanged["code"] == "abc" and exchanged["grant_type"] == "authorization_code"
    assert exchanged["code_verifier"]
    assert submit_tpu._load_refresh_token("cid")["refresh_token"] == "r-1"


def test_cli_follow_is_default(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://example")
    seen = {}
    monkeypatch.setattr(
        submit_tpu, "submit",
        lambda script, args=(), root=None, follow=False, dataset="default", **_k: seen.update(follow=follow),
    )
    submit_tpu.main(["run", "--entry", "train.py"])
    assert seen["follow"] is True
    submit_tpu.main(["run", "--entry", "train.py", "--no-follow"])
    assert seen["follow"] is False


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


def test_starter_client_matches_source():
    root = Path(__file__).resolve().parents[1]
    source = (root / "client" / "submit_tpu.py").read_bytes()
    starter = (root / "starter" / "submit_tpu.py").read_bytes()
    assert source == starter, "run `make starter-sync` after editing client/submit_tpu.py"


def test_detach_message_names_the_cli(monkeypatch):
    monkeypatch.setattr(submit_tpu, "_CLI_MODE", True)
    monkeypatch.setattr(submit_tpu, "_CLI_PREFIX", " --port-forward")
    text = submit_tpu._detach_message("20260101-000000-abcd")
    assert "still running" in text
    assert "logs 20260101-000000-abcd --follow" in text
    assert "--port-forward" in text
    assert "cancel 20260101-000000-abcd" in text


def test_session_bypasses_proxy_for_loopback_only(monkeypatch):
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "tok")
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://127.0.0.1:18080")
    assert submit_tpu._session().trust_env is False

    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://localhost:8080")
    assert submit_tpu._session().trust_env is False

    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "https://submit.example.edu")
    assert submit_tpu._session().trust_env is True


def test_cli_run_passes_resume_from_and_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("print(1)\n")
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://example")
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "t")
    seen = {}

    def fake_submit(script, args=(), env=None, dataset="default", resume_from=None, root=None, follow=False):
        seen.update(
            script=script, args=list(args), env=env, dataset=dataset,
            resume_from=resume_from, root=str(root), follow=follow,
        )
        return submit_tpu.Job("20260101-000000-abcd", {"id": "20260101-000000-abcd", "state": "queued"})

    monkeypatch.setattr(submit_tpu, "submit", fake_submit)
    rc = submit_tpu.main([
        "run", "--entry", "train.py", "--dataset", "none",
        "--resume-from", "20260101-000000-prev",
        "--env", "WANDB_PROJECT=hw4p2",
        "--env", "EXTRA=a=b",
    ])
    assert rc == 0
    assert seen["dataset"] == "none"
    assert seen["resume_from"] == "20260101-000000-prev"
    assert seen["env"] == {"WANDB_PROJECT": "hw4p2", "EXTRA": "a=b"}


def test_cli_run_rejects_malformed_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("print(1)\n")
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://example")
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "t")
    with pytest.raises(submit_tpu.SubmitError, match="KEY=VAL"):
        submit_tpu.main(["run", "--entry", "train.py", "--env", "NO_EQUALS"])


def test_cli_files_and_pull_subcommands(monkeypatch, capsys):
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://example")
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "t")
    monkeypatch.setattr(
        submit_tpu, "files",
        lambda job_id=None: [{"path": "expts/submission.csv", "size": 42}],
    )
    pulled = {}

    def fake_pull(job_id=None, dest=None, pattern="*"):
        pulled.update(job_id=job_id, dest=dest, pattern=pattern)
        return Path(dest or "tpu_runs/x")

    monkeypatch.setattr(submit_tpu, "pull", fake_pull)
    assert submit_tpu.main(["files", "20260101-000000-abcd"]) == 0
    assert "expts/submission.csv" in capsys.readouterr().out

    assert submit_tpu.main([
        "pull", "20260101-000000-abcd", "--out", "./out", "--pattern", "*.csv",
    ]) == 0
    assert pulled == {"job_id": "20260101-000000-abcd", "dest": "./out", "pattern": "*.csv"}


def test_cli_no_follow_prints_logs_hint(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text("print(1)\n")
    monkeypatch.setattr(submit_tpu, "SERVICE_URL", "http://127.0.0.1:8080")
    monkeypatch.setenv("JUPYTERHUB_API_TOKEN", "t")
    monkeypatch.setattr(submit_tpu, "_CLI_MODE", True)
    monkeypatch.setattr(submit_tpu, "_CLI_PREFIX", " --port-forward")

    def fake_call(method, path, **kw):
        if path == "/api/preflight":
            return _Resp(200, {"ok": True})
        if path == "/api/uploads":
            return _Resp(200, {"upload_id": "u1"})
        if path == "/api/jobs":
            return _Resp(200, {"id": "20260101-000000-abcd", "state": "queued"})
        raise AssertionError(f"unexpected {method} {path}")

    monkeypatch.setattr(submit_tpu, "_call", fake_call)
    submit_tpu.submit("train.py", follow=False)
    out = capsys.readouterr().out
    assert "python submit_tpu.py logs 20260101-000000-abcd --port-forward --follow" in out
