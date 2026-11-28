#!/usr/bin/env bash
# ==============================================================================
# Script: 10_build_tpu_env.sh
# Description: Build the Python env TPU jobs run, on Tartan, without a Docker build.
#
# Runs one CPU builder Job on the same stock image TPU jobs use (TPU_BASE_IMAGE) and
# creates /tartan/11785/envs/<TPU_ENV_NAME>:
#   * venv from that image's own python3, --system-site-packages, so jax, jaxlib,
#     libtpu, flax, optax, orbax come from the image
#   * those packages are frozen with a constraints file, so pip cannot move them
#   * requirements-tpu.txt installed in one pip run (torch, torchaudio, torchvision
#     from the CPU index together, so their versions match)
#   * env.lock (pip freeze) and base-image.txt written next to it
#   * imports checked before it is declared ready
#
# Envs are immutable: an existing name is refused. Build a new name (idlf26-tpu-2),
# point TPU_ENV_NAME at it, `make deploy`. Running jobs keep the env they started with.
#
# Usage:
#   make tpu-env TPU_ENV_NAME=idlf26-tpu-1
#   TPU_ENV_NAME=idlf26-tpu-2 REQ=requirements-tpu.txt bash scripts/10_build_tpu_env.sh
# ==============================================================================
source "$(dirname "$0")/common.sh"
require_project
check_prereqs kubectl gcloud
ensure_k8s_context

ENV_NAME="${TPU_ENV_NAME:-}"
REQ_FILE="${REQ:-${REPO_ROOT}/requirements-tpu.txt}"
IMAGE="${BASE_IMAGE:-${TPU_BASE_IMAGE}}"
K=(kubectl --context="${GKE_CTX}" -n "${NAMESPACE}")

if [[ -z "${ENV_NAME}" || ! "${ENV_NAME}" =~ ^[a-z0-9][a-z0-9._-]{0,62}$ ]]; then
  log_error "Set TPU_ENV_NAME to a new env name (lowercase letters, digits, . _ -), e.g. idlf26-tpu-1"
  exit 1
fi
[[ -f "${REQ_FILE}" ]] || { log_error "Requirements file ${REQ_FILE} not found."; exit 1; }
ENV_PATH="${TARTAN_MOUNT_PATH}/envs/${ENV_NAME}"
if gcloud storage ls "gs://${TARTAN_BUCKET}/envs/${ENV_NAME}/" >/dev/null 2>&1; then
  log_error "gs://${TARTAN_BUCKET}/envs/${ENV_NAME} already exists. Envs are immutable; pick a new TPU_ENV_NAME."
  exit 1
fi

JOB_NAME="build-tpu-env-$(echo "${ENV_NAME}" | tr '._' '--')-$(date +%s)"
JOB_NAME="${JOB_NAME:0:63}"
CM_NAME="${JOB_NAME}"

log_header "Building TPU env ${ENV_NAME}"
log_info "image:        ${IMAGE}"
log_info "target:       ${ENV_PATH}  (gs://${TARTAN_BUCKET}/envs/${ENV_NAME})"
log_info "requirements: ${REQ_FILE}"
[[ "${IMAGE}" == *":latest" ]] && log_warn "Building against :latest. Pin TPU_BASE_IMAGE so jobs and env agree."

cleanup() {
  "${K[@]}" delete configmap "${CM_NAME}" --ignore-not-found >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Writer identity for envs/ (Workload Identity binding: scripts/12_setup_storage.sh).
"${K[@]}" create serviceaccount env-builder --dry-run=client -o yaml | "${K[@]}" apply -f - >/dev/null
"${K[@]}" create configmap "${CM_NAME}" --from-file="requirements.txt=${REQ_FILE}" >/dev/null

"${K[@]}" apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: ${JOB_NAME}
spec:
  ttlSecondsAfterFinished: 3600
  backoffLimit: 0
  activeDeadlineSeconds: 3600
  template:
    metadata:
      annotations:
        gke-gcsfuse/volumes: "true"
    spec:
      serviceAccountName: env-builder
      restartPolicy: Never
      securityContext:
        runAsUser: 1000
        runAsGroup: 1000
        runAsNonRoot: true
      containers:
        - name: build
          image: ${IMAGE}
          env:
            - {name: HOME, value: /tmp}
            - {name: PIP_DISABLE_PIP_VERSION_CHECK, value: "1"}
            - {name: PIP_NO_CACHE_DIR, value: "1"}
          resources:
            requests: {cpu: "${ENV_BUILDER_CPU}", memory: "${ENV_BUILDER_MEMORY}", ephemeral-storage: "${ENV_BUILDER_STORAGE}"}
            limits: {cpu: "${ENV_BUILDER_CPU}", memory: "${ENV_BUILDER_MEMORY}", ephemeral-storage: "${ENV_BUILDER_STORAGE}"}
          securityContext:
            allowPrivilegeEscalation: false
            capabilities: {drop: ["ALL"]}
          command: ["bash", "-c"]
          args:
            - |
              set -euo pipefail
              ENV="${ENV_PATH}"
              [ ! -e "\$ENV" ] || { echo "\$ENV already exists"; exit 1; }
              echo "==> base python: \$(command -v python3) (\$(python3 --version))"
              python3 -m pip freeze | { grep -iE '^(jax|jaxlib|libtpu|libtpu-nightly|flax|optax|orbax-checkpoint|chex|numpy|ml-dtypes)==' || true; } > /tmp/constraints.txt
              grep -qi '^jax==' /tmp/constraints.txt || echo "==> warning: no jax in \$(command -v python3); is ${IMAGE} a JAX TPU image?"
              echo "==> frozen from the image:"; cat /tmp/constraints.txt
              # Build on local disk, then copy to Tartan, so a failed build leaves nothing behind.
              python3 -m venv --system-site-packages --copies --prompt "${ENV_NAME}" /tmp/env
              # If the image's python3 is itself a venv, --system-site-packages would expose
              # the interpreter's base install, not the image's packages. Point at them.
              BASE_SITE=\$(python3 -c "import site, sys; print(site.getsitepackages()[0] if sys.prefix != sys.base_prefix else '')")
              if [ -n "\$BASE_SITE" ]; then
                SP=\$(/tmp/env/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
                echo "\$BASE_SITE" > "\$SP/_tpu_base_image.pth"
                echo "==> image python is a venv; linked \$BASE_SITE"
              fi
              /tmp/env/bin/python -m pip install --quiet -c /tmp/constraints.txt \
                --extra-index-url https://download.pytorch.org/whl/cpu \
                -r /etc/requirements/requirements.txt
              /tmp/env/bin/python - <<'PY'
              import importlib, sys
              mods = ["jax", "flax", "optax", "orbax.checkpoint", "torch", "torchaudio", "torchvision", "yaml", "tqdm", "tokenizers", "sacrebleu", "rouge_score"]
              for m in mods:
                  mod = importlib.import_module(m)
                  print(f"   {m:18s} {getattr(mod, '__version__', '')}")
              print("   python", sys.version.split()[0])
              PY
              /tmp/env/bin/python -m pip freeze > /tmp/env/env.lock
              echo "${IMAGE}" > /tmp/env/base-image.txt
              # venv records its own path; rewrite it to the final location before copying.
              grep -rlI --exclude-dir=__pycache__ "/tmp/env" /tmp/env/bin /tmp/env/pyvenv.cfg | xargs -r sed -i "s|/tmp/env|\$ENV|g"
              # Directory renames on gcsfuse are not atomic, so copy in place and mark the
              # env usable last. make deploy refuses an env without .ready.
              mkdir -p "\$(dirname "\$ENV")"
              cp -a /tmp/env "\$ENV"
              date -u +%Y-%m-%dT%H:%M:%SZ > "\$ENV/.ready"
              echo "==> ready: \$ENV"
          volumeMounts:
            - {name: tartan, mountPath: ${TARTAN_MOUNT_PATH}}
            - {name: requirements, mountPath: /etc/requirements}
      volumes:
        - name: tartan
          csi:
            driver: gcsfuse.csi.storage.gke.io
            volumeAttributes:
              bucketName: ${TARTAN_BUCKET}
              mountOptions: "implicit-dirs,uid=1000,gid=1000,dir-mode=0755,file-mode=0755"
        - name: requirements
          configMap:
            name: ${CM_NAME}
EOF

log_info "waiting for the builder pod"
POD=""
for _ in $(seq 1 90); do
  POD=$("${K[@]}" get pods -l job-name="${JOB_NAME}" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
  if [[ -n "${POD}" ]]; then
    PHASE=$("${K[@]}" get pod "${POD}" -o jsonpath='{.status.phase}' 2>/dev/null || true)
    [[ "${PHASE}" == "Running" || "${PHASE}" == "Succeeded" || "${PHASE}" == "Failed" ]] && break
  fi
  sleep 5
done
[[ -n "${POD}" ]] || { log_error "builder pod did not appear"; "${K[@]}" describe job "${JOB_NAME}"; exit 1; }
"${K[@]}" logs -f "${POD}" -c build || true
if ! "${K[@]}" wait --for=condition=complete "job/${JOB_NAME}" --timeout=60s >/dev/null 2>&1; then
  log_error "build failed; nothing was written to envs/${ENV_NAME}. Pod events:"
  "${K[@]}" describe pod "${POD}" | tail -n 20
  exit 1
fi
log_success "TPU env ready: ${ENV_PATH}"
echo "    Set TPU_ENV_NAME=${ENV_NAME} in config.env, then: make deploy"
echo "    Lock file: gs://${TARTAN_BUCKET}/envs/${ENV_NAME}/env.lock"
