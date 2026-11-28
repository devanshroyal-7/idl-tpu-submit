#!/usr/bin/env bash
# ==============================================================================
# Script: 13_smoke_submit.sh
# Description: One real job through the TPU submission service, end to end.
#
# Uploads a tiny script folder, queues it, runs it on a v5e chip through the job
# wrapper, streams the log, and downloads expts/ again, with the same submit_tpu.py
# students use. It reaches the service through a port-forward, signed in as you:
#   * with the course client: TPU_OAUTH_CLIENT_ID/SECRET set and `submit_tpu.py login` done
#   * or a plain gcloud login, if tpu-submit runs with ALLOW_GCLOUD_TOKENS=true
# Set SMOKE_DATASET=<name> to also check that dataset is mounted on the chip.
# ==============================================================================
source "$(dirname "$0")/common.sh"
check_prereqs kubectl python3 curl
ensure_k8s_context

python3 -c "import requests" 2>/dev/null || { log_error "python3 needs requests (pip install requests)"; exit 1; }

PORT="${SMOKE_PORT:-18080}"
WORK=$(mktemp -d)
kubectl --context="${GKE_CTX}" -n "${NAMESPACE}" port-forward svc/tpu-submit "${PORT}:8080" >"${WORK}/pf.log" 2>&1 &
PF=$!
trap 'kill ${PF} 2>/dev/null; rm -rf "${WORK}"' EXIT
for _ in $(seq 1 30); do
  curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null || { cat "${WORK}/pf.log"; log_error "service not reachable"; exit 1; }

log_header "Submitting a smoke job through tpu-submit"
mkdir -p "${WORK}/smoke"
cat > "${WORK}/smoke/hello.py" <<'PY'
import os, pathlib
import sys
import jax
dev = jax.devices()[0]
print("python:", sys.executable)
print("devices:", jax.devices())
assert dev.platform == "tpu", f"expected a TPU, got {dev.platform}"
root = os.environ.get("DATA_ROOT")
if root:
    print("DATA_ROOT:", root, sorted(os.listdir(root))[:10])
out = pathlib.Path(os.environ["OUTPUT_DIR"]) / "smoke"
out.mkdir(parents=True, exist_ok=True)
(out / "ok.txt").write_text(str(dev))
print("smoke ok")
PY

if command -v gcloud >/dev/null 2>&1; then
  GCLOUD_ACCT=$(gcloud config get-value account 2>/dev/null || true)
  log_info "local gcloud account: ${GCLOUD_ACCT:-<none>}"
fi

set +e
env -u JUPYTERHUB_API_TOKEN -u TPU_SUBMIT_AUDIENCE \
  ${SMOKE_AUDIENCE:+TPU_SUBMIT_AUDIENCE="${SMOKE_AUDIENCE}"} \
  TPU_SUBMIT_URL="http://127.0.0.1:${PORT}" \
  PYTHONPATH="${REPO_ROOT}/client" SMOKE_WORK="${WORK}" python3 - <<'PY'
import os, sys
from pathlib import Path
import submit_tpu

if not submit_tpu._course_config().get("client_id"):
    try:
        tok = submit_tpu._gcloud_identity_token()
        claims = submit_tpu._jwt_claims(tok)
        print(
            f"gcloud token claims: email={claims.get('email')!r} "
            f"email_verified={claims.get('email_verified')!r} aud={claims.get('aud')!r}",
            flush=True,
        )
    except submit_tpu.SubmitError as exc:
        print(f"gcloud token check failed: {exc}", file=sys.stderr)
        sys.exit(2)

work = Path(os.environ["SMOKE_WORK"])
try:
    me = submit_tpu.usage()
except submit_tpu.SubmitError as exc:
    print(f"auth/service check failed: {exc}", file=sys.stderr)
    if "401" in str(exc):
        sys.exit(41)
    sys.exit(1)

print("service sees:", me)
job = submit_tpu.submit(str(work / "smoke" / "hello.py"),
                        dataset=os.environ.get("SMOKE_DATASET") or None)
info = submit_tpu.watch(job, poll=5)
if info["state"] != "succeeded":
    sys.exit(f"smoke job ended {info['state']}: {info.get('detail')}")
dest = submit_tpu.pull(job, dest=work / "out")
ok = dest / "expts" / "smoke" / "ok.txt"
if not ok.exists():
    sys.exit("job succeeded but expts/smoke/ok.txt was not uploaded")
print("downloaded:", ok.read_text())
PY
RC=$?
set -e

if [[ "${RC}" -eq 41 ]]; then
  log_error "tpu-submit returned HTTP 401 (Unauthorized)."
  echo "    Check config.env and re-deploy with \`make deploy\`:" >&2
  echo "      1. ALLOW_GCLOUD_TOKENS=true (for gcloud tokens during TA testing)" >&2
  echo "      2. Your gcloud email matches ALLOWED_EMAIL_DOMAINS (${ALLOWED_EMAIL_DOMAINS})," >&2
  echo "         ALLOWED_EMAILS (${ALLOWED_EMAILS:-<empty>}), or ADMIN_EMAILS (${ADMIN_EMAILS:-<empty>})" >&2
  echo "    Recent tpu-submit pod logs:" >&2
  kubectl --context="${GKE_CTX}" -n "${NAMESPACE}" logs deploy/tpu-submit --tail=20 >&2 || true
  exit 1
elif [[ "${RC}" -ne 0 ]]; then
  exit "${RC}"
fi
log_success "submission service smoke test passed"
