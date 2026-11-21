"""Service settings, read once from the environment at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping


def _csv(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.replace("\n", ",").split(",") if part.strip())


def _parse_datasets(raw: str) -> dict[str, str]:
    """Parse `name=gs://bucket/path.tar,other=gs://...` into a dict."""
    out: dict[str, str] = {}
    for part in raw.replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, uri = part.partition("=")
        if not sep or not name.strip() or not uri.strip():
            raise ValueError(f"DATASETS entry {part!r} is not name=uri")
        out[name.strip()] = uri.strip()
    return out


DEFAULT_TPU_IMAGE = "us-docker.pkg.dev/cloud-tpu-images/jax-ai-image/tpu:latest"

# Client id gcloud puts in `aud` for user accounts' ID tokens.
GCLOUD_CLIENT_ID = "32555940559.apps.googleusercontent.com"


@dataclass(frozen=True)
class Settings:
    namespace: str
    public_url: str
    # Stock JAX TPU image every job runs. Pin a tag in config.env; packages come from
    # the shared env below, so changing them never needs an image build.
    job_image: str = DEFAULT_TPU_IMAGE
    student_bucket: str = ""
    # Filesystem store instead of GCS. For local development and tests only.
    store_dir: str = ""
    # Shared Tartan bucket mounted read-only at tartan_mount_path (/tartan/11785) and /ocean.
    tartan_bucket: str = ""
    tartan_mount_path: str = "/tartan/11785"
    shared_env_name: str = "idlf26jax"
    # venv on Tartan built for job_image's Python (scripts/09_setup_shared_env.sh with
    # BASE_IMAGE). Jobs run /tartan/11785/envs/<name>/bin/python. Empty: image python3.
    tpu_env_name: str = ""
    # ConfigMap holding tpu_entrypoint.py, mounted at /opt/tpu (scripts/03_deploy_submit.sh).
    entrypoint_configmap: str = "tpu-entrypoint"
    # JupyterHub token auth. Empty (the default) accepts only Google ID tokens.
    hub_api_url: str = ""
    service_name: str = "tpu-submit"
    require_access_scope: bool = True
    job_service_account: str = "tpu-job"
    queue_name: str = "tpu"
    priority_class: str = "student-tpu-job"
    tpu_accelerator: str = "tpu-v5-lite-podslice"
    tpu_topology: str = "1x1"
    datasets: Mapping[str, str] = field(default_factory=dict)
    default_dataset: str = ""
    max_job_hours: float = 8.0
    # 0 disables the budget.
    chip_hour_budget: float = 0.0
    max_active_jobs: int = 1
    max_snapshot_mb: int = 100
    max_file_mb: int = 4096
    job_disk: str = "100Gi"
    sync_interval: int = 300
    # Finished Jobs count against the namespace's Job quota. State and logs are already
    # copied to the bucket, so the Job object is only needed briefly.
    job_ttl_seconds: int = 3600
    reconcile_interval: int = 60
    spool_dir: str = "/tmp"
    port: int = 8080
    # Accepted `aud` values: the course "Desktop app" OAuth client id the CLI signs in
    # with. Empty disables Google OIDC.
    oidc_audiences: tuple[str, ...] = ("tpu-submit",)
    # Also accept user ID tokens issued to gcloud (TA fallback). That audience is shared
    # by every gcloud user and purpose, so it is off by default.
    allow_gcloud_tokens: bool = False
    allowed_email_domains: tuple[str, ...] = ("andrew.cmu.edu",)
    allowed_emails: tuple[str, ...] = ()
    admin_emails: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env

        def get(name: str, default: str = "") -> str:
            return env.get(name, default).strip()

        namespace = get("NAMESPACE")
        if not namespace:
            raise ValueError("NAMESPACE is required")
        settings = cls(
            namespace=namespace,
            public_url=get("PUBLIC_URL", f"http://tpu-submit.{namespace}.svc.cluster.local:8080"),
            job_image=get("TPU_BASE_IMAGE") or get("TPU_JOB_IMAGE") or DEFAULT_TPU_IMAGE,
            student_bucket=get("STUDENT_BUCKET"),
            store_dir=get("STORE_DIR"),
            tartan_bucket=get("TARTAN_BUCKET", get("OCEAN_BUCKET")),
            tartan_mount_path=get("TARTAN_MOUNT_PATH", "/tartan/11785") or "/tartan/11785",
            shared_env_name=get("SHARED_ENV_NAME", "idlf26jax") or "idlf26jax",
            tpu_env_name=get("TPU_ENV_NAME"),
            entrypoint_configmap=get("ENTRYPOINT_CONFIGMAP", "tpu-entrypoint") or "tpu-entrypoint",
            hub_api_url=get("HUB_API_URL").rstrip("/"),
            service_name=get("SERVICE_NAME", "tpu-submit"),
            require_access_scope=get("REQUIRE_ACCESS_SCOPE", "true").lower() in ("1", "true", "yes"),
            job_service_account=get("JOB_SERVICE_ACCOUNT", "tpu-job"),
            queue_name=get("QUEUE_NAME", "tpu"),
            priority_class=get("PRIORITY_CLASS", "student-tpu-job"),
            tpu_accelerator=get("TPU_ACCELERATOR", "tpu-v5-lite-podslice"),
            tpu_topology=get("TPU_TOPOLOGY", "1x1"),
            datasets=_parse_datasets(get("DATASETS")),
            default_dataset=get("DEFAULT_DATASET"),
            max_job_hours=float(get("MAX_JOB_HOURS", "8")),
            chip_hour_budget=float(get("CHIP_HOUR_BUDGET", "0")),
            max_active_jobs=int(get("MAX_ACTIVE_JOBS", "1")),
            max_snapshot_mb=int(get("MAX_SNAPSHOT_MB", "100")),
            max_file_mb=int(get("MAX_FILE_MB", "4096")),
            job_disk=get("JOB_DISK", "100Gi"),
            sync_interval=int(get("SYNC_INTERVAL", "300")),
            job_ttl_seconds=int(get("JOB_TTL_SECONDS", "3600")),
            reconcile_interval=int(get("RECONCILE_INTERVAL", "60")),
            spool_dir=get("SPOOL_DIR", "/tmp"),
            port=int(get("PORT", "8080")),
            oidc_audiences=_csv(env["OIDC_AUDIENCES"]) if "OIDC_AUDIENCES" in env else ("tpu-submit",),
            allowed_email_domains=tuple(
                part.lower().lstrip("@") for part in (
                    _csv(env["ALLOWED_EMAIL_DOMAINS"]) if "ALLOWED_EMAIL_DOMAINS" in env
                    else ("andrew.cmu.edu",)
                )
            ),
            allowed_emails=tuple(part.lower() for part in _csv(env["ALLOWED_EMAILS"]))
            if "ALLOWED_EMAILS" in env else (),
            admin_emails=tuple(part.lower() for part in _csv(env["ADMIN_EMAILS"]))
            if "ADMIN_EMAILS" in env else (),
            allow_gcloud_tokens=get("ALLOW_GCLOUD_TOKENS", "false").lower() in ("1", "true", "yes"),
        )
        if settings.tpu_env_name and not settings.tartan_bucket:
            raise ValueError("TPU_ENV_NAME needs TARTAN_BUCKET: the env lives on the Tartan mount")
        if not settings.student_bucket and not settings.store_dir:
            raise ValueError("STUDENT_BUCKET is required")
        if (
            settings.default_dataset
            and settings.default_dataset not in settings.datasets
            and not settings.tartan_bucket
        ):
            raise ValueError(
                f"DEFAULT_DATASET {settings.default_dataset!r} is not one of DATASETS "
                f"({', '.join(settings.datasets) or 'none configured'})"
            )
        return settings

    @property
    def accepted_audiences(self) -> tuple[str, ...]:
        extra = (GCLOUD_CLIENT_ID,) if self.allow_gcloud_tokens else ()
        return tuple(dict.fromkeys((*self.oidc_audiences, *extra)))
