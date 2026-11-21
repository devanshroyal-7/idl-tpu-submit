"""Run a training script on a TPU chip from a CPU notebook, like sbatch.

Your notebook has no accelerator. submit() packs the folder your script lives in, sends
it to the course's TPU submission service, and the service queues a job on the shared
v5e pool. When a chip is free the job unpacks your folder and the dataset on the chip's
machine (or mounts /tartan/11785 read-only), runs your script, and keeps uploading its
log and expts/ folder (checkpoints, results.csv) so you can watch it and download the
results here.

    import submit_tpu
    job = submit_tpu.submit("train.py", args=["--config", "config.yaml"])
    submit_tpu.watch(job)    # live log; stopping this cell does NOT stop the job
    submit_tpu.status()      # your jobs, and your place in line
    submit_tpu.pull(job)     # copy expts/ and job.log into ./tpu_runs/<job id>/
    submit_tpu.cancel(job)   # stop it and give the chip back

The same file is a local CLI. Inside a notebook pod it still uses JUPYTERHUB_API_TOKEN.
On a laptop it uses `gcloud auth print-identity-token` (run `gcloud auth login` first):

    python submit_tpu.py run --entry train.py --config config.yaml --port-forward --follow
    python submit_tpu.py logs JOB_ID --follow
    python submit_tpu.py status JOB_ID
    python submit_tpu.py cancel JOB_ID
    python submit_tpu.py download JOB_ID --file submission.csv --out ./outputs

Ctrl+C while following logs only stops the stream. The Kubernetes Job keeps running.

The chip is held only while your job runs. You can have one job queued or running at a
time. A job pushed off its chip by the cluster restarts on its own and resumes from the
last checkpoint it uploaded. To continue a finished or failed run, submit again with
resume_from=<old job>.

Credentials in /home/jovyan/.env (WANDB_API_KEY, KAGGLE_API_TOKEN, HF_TOKEN, etc.) or
~/.kaggle/kaggle.json are automatically forwarded to your TPU job as environment
variables via a per-job Kubernetes Secret—never bundled into the uploaded code archive.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import queue
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import requests

SERVICE_URL = os.environ.get("TPU_SUBMIT_URL", "").rstrip("/")
MAX_SNAPSHOT_MB = int(os.environ.get("TPU_MAX_SNAPSHOT_MB", "100"))
_CACHED_GOOGLE_TOKEN: str | None = None
_CLI_MODE = False
_CLI_PREFIX = ""

EXCLUDE_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".ipynb_checkpoints", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".venv", "venv", "node_modules", ".cache",
    ".local", ".config", ".jupyter", ".ipython", ".kaggle", ".ssh",
    "expts", "checkpoints", "wandb", "tpu_runs", "img_cache",
}
# Only at the top of the snapshot: code packages like hw3lib/data/ must still be sent.
EXCLUDE_TOP_DIRS = ("data", "dataset", "datasets", "hw*_data", "hw*-data", "hw*_data_subset")
EXCLUDE_FILES = (
    "*.ipynb", "kaggle.json", ".env", ".env.*", "*.env", ".netrc", "_netrc",
    "*.key", "*.pem", "id_rsa*", "id_ed25519*", "credentials*.json",
    "*.pyc", ".DS_Store", "*.tar.gz.part",
    "*.npy", "*.npz", "*.zip",
)

_CREDENTIAL_KEYS = (
    "WANDB_API_KEY",
    "WANDB_PROJECT",
    "WANDB_ENTITY",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)


class SubmitError(RuntimeError):
    """The service refused the request. The message says why."""


@dataclass
class Job:
    id: str
    info: dict

    def __str__(self) -> str:
        return self.id

    def __repr__(self) -> str:
        return f"Job({self.id!r}, state={self.info.get('state')!r})"


# ----------------------------------------------------------------- credentials

def _load_dotenv_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a .env file, skipping comments and empty values."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val:
                out[key] = val
    except OSError:
        pass
    return out


def _discover_credentials(extra_env: dict | None = None) -> dict[str, str]:
    """Auto-discover student API keys from .env files, ~/.kaggle/kaggle.json, and os.environ.

    Precedence (highest wins):
      1. Explicit `extra_env` passed to submit(env=...)
      2. Current notebook process environment (os.environ)
      3. Local .env files (/home/jovyan/.env, ~/.env, ./.env)
      4. ~/.kaggle/kaggle.json
    """
    creds: dict[str, str] = {}

    # 4. ~/.kaggle/kaggle.json
    for kaggle_path in (Path("/home/jovyan/.kaggle/kaggle.json"), Path.home() / ".kaggle" / "kaggle.json"):
        if kaggle_path.is_file():
            try:
                kdata = json.loads(kaggle_path.read_text(encoding="utf-8"))
                if kdata.get("username"):
                    creds["KAGGLE_USERNAME"] = str(kdata["username"])
                if kdata.get("key"):
                    creds["KAGGLE_KEY"] = str(kdata["key"])
                    creds.setdefault("KAGGLE_API_TOKEN", str(kdata["key"]))
            except Exception:
                pass
            break

    # 3. .env files
    seen_paths: set[Path] = set()
    for env_path in (Path("/home/jovyan/.env"), Path.home() / ".env", Path(".env")):
        try:
            resolved = env_path.resolve()
        except OSError:
            continue
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        for k, v in _load_dotenv_file(resolved).items():
            if k in _CREDENTIAL_KEYS and v:
                creds[k] = v

    # 2. Process environment variables
    for k in _CREDENTIAL_KEYS:
        val = os.environ.get(k, "").strip()
        if val:
            creds[k] = val

    # Ensure KAGGLE_KEY and KAGGLE_API_TOKEN mirror each other if only one is set
    if "KAGGLE_API_TOKEN" in creds and "KAGGLE_KEY" not in creds:
        creds["KAGGLE_KEY"] = creds["KAGGLE_API_TOKEN"]
    elif "KAGGLE_KEY" in creds and "KAGGLE_API_TOKEN" not in creds:
        creds["KAGGLE_API_TOKEN"] = creds["KAGGLE_KEY"]

    # 1. Explicit env overrides
    if extra_env:
        for k, v in extra_env.items():
            creds[str(k)] = str(v)

    return creds


# --------------------------------------------------------------------------- HTTP

def _gcloud_identity_token(force: bool = False) -> str:
    """Identity token for the laptop CLI. Notebooks never call this."""
    global _CACHED_GOOGLE_TOKEN
    if _CACHED_GOOGLE_TOKEN and not force:
        return _CACHED_GOOGLE_TOKEN
    audience = os.environ.get("TPU_SUBMIT_AUDIENCE", "tpu-submit")
    cmd = ["gcloud", "auth", "print-identity-token", f"--audiences={audience}"]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        raise SubmitError(
            "gcloud is not installed. Install the Google Cloud SDK, then run: gcloud auth login"
        ) from None
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or e.stdout or "").strip()
        raise SubmitError(
            "Could not get a Google identity token. Run `gcloud auth login` and try again."
            + (f"\n{detail}" if detail else "")
        ) from None
    token = (proc.stdout or "").strip()
    if not token:
        raise SubmitError(
            "gcloud auth print-identity-token returned an empty token. Run `gcloud auth login`."
        )
    _CACHED_GOOGLE_TOKEN = token
    return token


def _auth_header() -> str:
    """Notebook pods send their hub token. Everywhere else, a Google identity token."""
    hub = os.environ.get("JUPYTERHUB_API_TOKEN", "").strip()
    if hub:
        return f"token {hub}"
    return f"Bearer {_gcloud_identity_token()}"


def _session() -> requests.Session:
    if not SERVICE_URL:
        raise SubmitError(
            "TPU_SUBMIT_URL is not set. Inside the hub it is injected automatically. "
            "On a laptop, pass --port-forward or export TPU_SUBMIT_URL=http://127.0.0.1:8080."
        )
    s = requests.Session()
    s.headers["Authorization"] = _auth_header()
    return s


def _call(method: str, path: str, *, timeout=(10, 120), stream=False, **kw) -> requests.Response:
    global _CACHED_GOOGLE_TOKEN
    retried = False
    while True:
        try:
            resp = _session().request(method, SERVICE_URL + path, timeout=timeout, stream=stream, **kw)
        except requests.ConnectionError as e:
            raise SubmitError(
                f"Could not reach the TPU submission service at {SERVICE_URL}. "
                f"It may be restarting; try again in a minute. ({e.__class__.__name__})"
            ) from None
        # A laptop token lasts about an hour. Refresh once, then surface the error.
        if (
            resp.status_code == 401
            and not retried
            and not os.environ.get("JUPYTERHUB_API_TOKEN", "").strip()
        ):
            retried = True
            resp.close()
            _CACHED_GOOGLE_TOKEN = None
            _gcloud_identity_token(force=True)
            continue
        if resp.status_code >= 400:
            try:
                message = resp.json().get("error") or resp.text
            except ValueError:
                message = resp.text or resp.reason
            raise SubmitError(f"{message} (HTTP {resp.status_code})")
        return resp


def _job_id(job) -> str:
    if isinstance(job, Job):
        return job.id
    if isinstance(job, dict):
        return job["id"]
    return str(job)


def _latest(active_only: bool = False) -> str:
    jobs_ = _call("GET", "/api/jobs").json()["jobs"]
    for j in jobs_:
        if not active_only or j["state"] in ("queued", "starting", "running"):
            return j["id"]
    raise SubmitError("You have no active jobs." if active_only else "You have no jobs yet.")


# ---------------------------------------------------------------------- packing

def _excluded(rel: Path, is_dir: bool) -> bool:
    name = rel.name
    if is_dir:
        if len(rel.parts) == 1 and any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE_TOP_DIRS):
            return True
        return name in EXCLUDE_DIRS
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE_FILES)


def collect_files(root: str | os.PathLike) -> list[tuple[Path, int]]:
    """Files submit() would send from root, as (relative path, size). Symlinks are skipped."""
    root = Path(root)
    out: list[tuple[Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if not (base / d).is_symlink() and not _excluded((base / d).relative_to(root), True)
        )
        for fname in sorted(filenames):
            path = base / fname
            rel = path.relative_to(root)
            if path.is_symlink() or not path.is_file() or _excluded(rel, False):
                continue
            out.append((rel, path.stat().st_size))
    return out


def pack(root: str | os.PathLike, dest: str | os.PathLike, max_mb: int = MAX_SNAPSHOT_MB) -> list[Path]:
    """Write root's sendable files to dest as .tar.gz. Returns the paths packed."""
    root = Path(root)
    files = collect_files(root)
    total = sum(size for _, size in files)
    if total > max_mb * 1024 * 1024:
        biggest = sorted(files, key=lambda f: f[1], reverse=True)[:5]
        listing = "\n".join(f"  {size / 2**20:8.1f} MB  {rel}" for rel, size in biggest)
        raise SubmitError(
            f"{root} has {total / 2**20:.0f} MB of files to send; the limit is {max_mb} MB. "
            f"Largest:\n{listing}\nMove data and old outputs out of this folder, or into a "
            f"folder named data/ or expts/, which are never sent."
        )

    def reset(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 1000
        info.uname = info.gname = ""
        return info

    with tarfile.open(dest, "w:gz", compresslevel=6) as tar:
        for rel, _ in files:
            tar.add(root / rel, arcname=rel.as_posix(), recursive=False, filter=reset)
    return [rel for rel, _ in files]


# ------------------------------------------------------------------- public API

def submit(
    script: str,
    args=(),
    env: dict | None = None,
    dataset: str | None = "default",
    resume_from=None,
    root: str | None = None,
    follow: bool = False,
) -> Job:
    """Queue `python <script> <args>` on one TPU chip. Returns the Job.

    script       path to the .py file, relative to the current folder or absolute
    args         command-line arguments for the script
    env          extra environment variables, e.g. {"WANDB_API_KEY": key}
                 (keys in /home/jovyan/.env or ~/.kaggle/kaggle.json are auto-discovered)
    dataset      which course dataset to unpack on the chip ("default", a name, or None)
    resume_from  an earlier job whose expts/ folder this job starts from
    root         folder to send; defaults to the script's folder
    follow       watch the log right away
    """
    script_path = Path(script).expanduser().resolve()
    if not script_path.is_file():
        raise SubmitError(f"{script} does not exist.")
    root_path = Path(root).expanduser().resolve() if root else script_path.parent
    try:
        rel_script = script_path.relative_to(root_path).as_posix()
    except ValueError:
        raise SubmitError(f"{script} is not inside {root_path}.") from None
    if _excluded(Path(rel_script), False):
        raise SubmitError(f"{rel_script} matches an excluded pattern and would not be sent.")

    merged_env = _discover_credentials(env)
    spec = {
        "script": rel_script,
        "args": [str(a) for a in args],
        "env": merged_env,
        "dataset": dataset,
        "resume_from": _job_id(resume_from) if resume_from else None,
    }
    if any(not v for v in spec["env"].values()):
        empty = [k for k, v in spec["env"].items() if not v]
        print(f"warning: env {', '.join(empty)} is empty", file=sys.stderr)

    _call("POST", "/api/preflight", json=spec)

    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "snapshot.tar.gz"
        packed = pack(root_path, snapshot)
        size = snapshot.stat().st_size
        print(f"packed {len(packed)} files from {root_path} ({size / 2**20:.1f} MB)", flush=True)
        with snapshot.open("rb") as fh:
            upload = _call(
                "PUT", "/api/uploads", data=fh, timeout=(10, 600),
                headers={"Content-Type": "application/gzip"},
            ).json()

    info = _call("POST", "/api/jobs", json={**spec, "upload_id": upload["upload_id"]}).json()
    job = Job(info["id"], info)
    print(f"submitted job {job.id}: python {rel_script} {' '.join(spec['args'])}".rstrip(), flush=True)
    if follow:
        watch(job)
    else:
        print(f"watch it with submit_tpu.watch('{job.id}')", flush=True)
    return job


def status(job=None) -> dict | list[dict]:
    """With a job: its status. Without: print and return all your jobs."""
    if job is not None:
        return _call("GET", f"/api/jobs/{_job_id(job)}").json()
    jobs_ = _call("GET", "/api/jobs").json()["jobs"]
    me = usage()
    if not jobs_:
        print("no jobs yet")
    for j in jobs_:
        extra = f"  #{j['position']} in line" if j.get("position") else ""
        print(f"{j['id']}  {j['state']:<10} {j['chip_hours']:6.2f} chip-h  {j['script']}{extra}")
    budget = me.get("chip_hour_budget")
    used = me.get("chip_hours_used", 0)
    print(f"chip-hours used: {used:.2f}" + (f" of {budget:g}" if budget else ""))
    return jobs_


def jobs() -> list[dict]:
    """Your jobs, newest first, without printing."""
    return _call("GET", "/api/jobs").json()["jobs"]


def usage() -> dict:
    """Chip-hours used, your budget, and the datasets available."""
    return _call("GET", "/api/me").json()


def cancel(job=None) -> dict:
    """Stop a job (default: your active one). Its uploaded files stay downloadable."""
    job_id = _job_id(job) if job is not None else _latest(active_only=True)
    info = _call("DELETE", f"/api/jobs/{job_id}").json()
    print(f"job {job_id}: {info['state']}")
    return info


def logs(job=None) -> str:
    """The whole log so far, as a string."""
    job_id = _job_id(job) if job is not None else _latest()
    return _call("GET", f"/api/jobs/{job_id}/logs").json()["data"]


def watch(job=None, poll: float = 10.0) -> dict:
    """Print the job's log as it arrives until it finishes. Returns the final status.

    Stopping this cell only stops watching. The job keeps running; cancel() stops it.
    """
    job_id = _job_id(job) if job is not None else _latest()
    offset, pod, last_line = 0, None, None
    try:
        while True:
            r = _call("GET", f"/api/jobs/{job_id}/logs", params={"offset": offset, "pod": pod or ""}).json()
            info = r["job"]
            if r["pod"] != pod and r["source"] == "pod" and pod is not None:
                print(f"\n--- job restarted on a new chip ({r['pod']}); resuming from its last checkpoint ---\n", flush=True)
            if r["data"]:
                sys.stdout.write(r["data"])
                sys.stdout.flush()
            offset, pod = r["offset"], r["pod"]
            line = f"[{job_id}] {info['state']}"
            if info.get("position"):
                line += f", #{info['position']} in line"
            if line != last_line:
                print(line, flush=True)
                last_line = line
            if r["done"]:
                if info.get("detail"):
                    print(info["detail"], flush=True)
                print(f"finished: {info['state']} after {info['chip_hours']:.2f} chip-hours. "
                      f"submit_tpu.pull('{job_id}') downloads the results.", flush=True)
                return info
            time.sleep(poll)
    except KeyboardInterrupt:
        print(_detach_message(job_id), flush=True)
        return status(job_id)


def _detach_message(job_id: str) -> str:
    """Ctrl+C stops the local stream only. The Job is not deleted."""
    if _CLI_MODE:
        return (
            f"\nstopped watching. Job {job_id} is still running on the cluster.\n"
            f"Re-attach: python submit_tpu.py{_CLI_PREFIX} logs {job_id} --follow\n"
            f"Cancel:    python submit_tpu.py{_CLI_PREFIX} cancel {job_id}"
        )
    return (
        f"\nstopped watching. Job {job_id} is still running; "
        f"submit_tpu.cancel('{job_id}') stops it."
    )


def download(job=None, file: str = "submission.csv", dest: str | os.PathLike | None = None) -> Path:
    """Download one uploaded artifact (default submission.csv) into dest.

    The service looks up the exact path, then expts/<file>, then a unique basename.
    """
    job_id = _job_id(job) if job is not None else _latest()
    dest = Path(dest) if dest else Path("outputs")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / Path(file).name
    tmp = target.with_name(target.name + ".part")
    with _call(
        "GET", f"/api/jobs/{job_id}/download", params={"file": file}, stream=True, timeout=(10, 600),
    ) as resp:
        with tmp.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    out.write(chunk)
    tmp.replace(target)
    print(f"downloaded {file} to {target}", flush=True)
    return target


def _print_job(j: dict) -> None:
    extra = f"  #{j['position']} in line" if j.get("position") else ""
    phase = f"  pod {j['pod_phase']}" if j.get("pod_phase") else ""
    hours = j.get("chip_hours") or 0
    print(f"{j['id']}  {j['state']:<10} {hours:6.2f} chip-h  {j.get('script', '')}{extra}{phase}")


def files(job=None) -> list[dict]:
    """Files the job has uploaded so far (job.log and expts/...)."""
    job_id = _job_id(job) if job is not None else _latest()
    return _call("GET", f"/api/jobs/{job_id}/files").json()["files"]


def pull(job=None, dest: str | os.PathLike | None = None, pattern: str = "*") -> Path:
    """Download the job's uploaded files into dest (default ./tpu_runs/<job id>/).

    Files already downloaded at the same size are skipped, so pulling again during a run
    fetches only what changed. `pattern` filters paths, e.g. "*results.csv".
    """
    job_id = _job_id(job) if job is not None else _latest()
    dest = Path(dest) if dest else Path("tpu_runs") / job_id
    listing = [f for f in files(job_id) if fnmatch.fnmatch(f["path"], pattern)]
    fetched = 0
    for f in listing:
        target = dest / f["path"]
        if target.is_file() and target.stat().st_size == f["size"] and f["path"] != "job.log":
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        with _call("GET", f"/api/jobs/{job_id}/files/{f['path']}", stream=True, timeout=(10, 600)) as r:
            with tmp.open("wb") as out:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    out.write(chunk)
        tmp.replace(target)
        fetched += 1
    print(f"{fetched} new or changed files of {len(listing)} in {dest}", flush=True)
    return dest


# ---------------------------------------------------- backward-compatible shims

def run(
    code: str,
    timeout: int = 28800,
    keep: bool = False,
    env: dict | None = None,
    dataset: str | None = None,
) -> str:
    """Run a self-contained Python snippet on a TPU chip and return its console output.

    Provided for quick experiments and backward compatibility with earlier notebooks.
    For multi-file projects and checkpointing, prefer `submit_tpu.submit("train.py")`.
    """
    del timeout, keep  # Deadline and TTL are enforced server-side by tpu-submit
    with tempfile.TemporaryDirectory() as tmp:
        script_file = Path(tmp) / "snippet.py"
        script_file.write_text(code, encoding="utf-8")
        job = submit(str(script_file), env=env, dataset=dataset, root=tmp, follow=True)
    info = status(job)
    out = logs(job)
    if info.get("state") != "succeeded":
        raise RuntimeError(f"TPU job {job.id} ended in state {info.get('state')!r}:\n{out}")
    return out


def train(
    script: str,
    assignment: str | None = None,
    dataset: str | None = None,
    extra_env: dict[str, str] | None = None,
    args=(),
    resume_from=None,
    timeout: int = 28800,
    keep: bool = False,
) -> str:
    """Submit a training script file (or inline code string), stream logs, and pull results.

    Compatible with Tartan HW2/HW0 notebooks (`submit_tpu.train("train.py", assignment="hw2p2")`).
    """
    del timeout, keep
    chosen_dataset = dataset if dataset is not None else (assignment or "default")
    cand = Path(script).expanduser()
    if "\n" not in script and cand.is_file():
        job = submit(
            str(cand),
            args=args,
            env=extra_env,
            dataset=chosen_dataset,
            resume_from=resume_from,
            follow=True,
        )
    else:
        return run(script, env=extra_env, dataset=chosen_dataset)

    info = status(job)
    out = logs(job)
    try:
        pull(job)
    except Exception:
        pass
    if info.get("state") != "succeeded":
        raise RuntimeError(f"TPU job {job.id} ended in state {info.get('state')!r}:\n{out}")
    return out


# ------------------------------------------------------------------- local CLI

class _PortForward:
    """kubectl port-forward to svc/tpu-submit. Dies with this process; the Job does not."""

    def __init__(self, namespace: str):
        self.namespace = namespace
        self.proc: subprocess.Popen | None = None

    def start(self) -> str:
        port = _free_local_port()
        cmd = [
            "kubectl", "-n", self.namespace, "port-forward", "svc/tpu-submit",
            f"127.0.0.1:{port}:8080",
        ]
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
        except FileNotFoundError:
            raise SubmitError(
                "kubectl is not installed, so --port-forward cannot reach the cluster."
            ) from None
        assert self.proc.stdout is not None
        lines: queue.Queue[str | None] = queue.Queue()

        def reader() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        deadline = time.time() + 30
        collected = ""
        while time.time() < deadline:
            try:
                line = lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                break
            if line is None:
                break
            collected += line
            for token in line.replace("->", " ").split():
                if token.startswith("127.0.0.1:"):
                    return "http://" + token.rstrip(":")
        self.stop()
        detail = collected.strip() or "no output"
        raise SubmitError(
            f"kubectl port-forward did not start ({detail}). "
            "Point kubectl at the course cluster and try again."
        )

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _free_local_port() -> int:
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _cli_prefix(args) -> str:
    parts = []
    if getattr(args, "port_forward", False):
        parts.append("--port-forward")
        namespace = getattr(args, "namespace", "") or ""
        if namespace and namespace != "cmu-idl":
            parts.append(f"--namespace {namespace}")
    if getattr(args, "audience", None):
        parts.append(f"--audience {args.audience}")
    return (" " + " ".join(parts)) if parts else ""


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--port-forward", action="store_true",
        help="kubectl port-forward svc/tpu-submit (no DNS or Ingress change)",
    )
    parser.add_argument(
        "--namespace",
        default=os.environ.get("TPU_NAMESPACE") or os.environ.get("NS") or "cmu-idl",
        help="namespace for --port-forward (default: cmu-idl or $TPU_NAMESPACE)",
    )
    parser.add_argument(
        "--audience", default=None,
        help="Google identity token audience (default: tpu-submit or $TPU_SUBMIT_AUDIENCE)",
    )


def main(argv=None) -> int:
    """Local CLI. Library callers (notebooks) do not go through here."""
    global SERVICE_URL, _CLI_MODE, _CLI_PREFIX
    _CLI_MODE = True
    parser = argparse.ArgumentParser(
        prog="submit_tpu.py",
        description="Submit and watch a TPU job from a laptop or a hub notebook.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Pack the working directory and queue a job")
    _add_common(p_run)
    p_run.add_argument("--entry", required=True, help="Python file to run, e.g. train.py")
    p_run.add_argument("--config", default=None, help="Passed as --config <file>")
    p_run.add_argument("--follow", action="store_true", help="Stream logs until the job finishes")
    p_run.add_argument("--root", default=None, help="Directory to pack (default: working directory)")
    p_run.add_argument("--dataset", default="default")
    p_run.add_argument("script_args", nargs=argparse.REMAINDER, help="Extra script args after --")

    p_logs = sub.add_parser("logs", help="Print or follow a job log")
    _add_common(p_logs)
    p_logs.add_argument("job_id")
    p_logs.add_argument("--follow", action="store_true")

    p_status = sub.add_parser("status", help="Queue position, state, and pod phase")
    _add_common(p_status)
    p_status.add_argument("job_id", nargs="?")

    p_cancel = sub.add_parser("cancel", help="Delete a queued or running job")
    _add_common(p_cancel)
    p_cancel.add_argument("job_id")

    p_dl = sub.add_parser("download", help="Copy one artifact back to this machine")
    _add_common(p_dl)
    p_dl.add_argument("job_id")
    p_dl.add_argument("--file", default="submission.csv")
    p_dl.add_argument("--out", default="./outputs")

    args = parser.parse_args(argv)
    if args.audience:
        os.environ["TPU_SUBMIT_AUDIENCE"] = args.audience
    _CLI_PREFIX = _cli_prefix(args)
    forward = None
    try:
        if args.port_forward:
            forward = _PortForward(args.namespace)
            SERVICE_URL = forward.start().rstrip("/")
            print(f"forwarding {SERVICE_URL} -> svc/tpu-submit.{args.namespace}", flush=True)
        elif not SERVICE_URL:
            SERVICE_URL = os.environ.get("TPU_SUBMIT_URL", "").rstrip("/")
        if args.cmd == "run":
            extra = list(args.script_args or [])
            if extra[:1] == ["--"]:
                extra = extra[1:]
            if args.config:
                extra = ["--config", args.config, *extra]
            submit(
                args.entry,
                args=extra,
                dataset=args.dataset,
                root=args.root or os.getcwd(),
                follow=args.follow,
            )
        elif args.cmd == "logs":
            if args.follow:
                watch(args.job_id)
            else:
                sys.stdout.write(logs(args.job_id))
        elif args.cmd == "status":
            if args.job_id:
                _print_job(status(args.job_id))
            else:
                status()
        elif args.cmd == "cancel":
            cancel(args.job_id)
        elif args.cmd == "download":
            download(args.job_id, file=args.file, dest=args.out)
    finally:
        if forward is not None:
            forward.stop()
    return 0


__all__ = [
    "Job", "SubmitError", "submit", "watch", "status", "jobs", "usage", "cancel",
    "logs", "files", "pull", "download", "collect_files", "pack", "run", "train", "main",
]


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SubmitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
