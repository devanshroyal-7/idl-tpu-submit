#!/usr/bin/env bash
# ==============================================================================
# Script: 03_deploy_submit.sh
# Description: Deploy the TPU submission service. No images are built.
#
# Ships the service code and the job wrapper as ConfigMaps, then applies
# k8s/tpu-submit.yaml (stock python:3.12-slim + pip at start). Jobs run the stock JAX
# TPU image with the shared env TPU_ENV_NAME on Tartan.
#
# Only adds or updates tpu-submit's own objects. It leaves anything else in the
# namespace alone (for example a JupyterHub still serving students during cutover).
# ==============================================================================
source "$(dirname "$0")/common.sh"
require_project
check_prereqs gcloud kubectl sha256sum
ensure_k8s_context
K=(kubectl --context="${GKE_CTX}" -n "${NAMESPACE}")

log_header "Checking settings"
if [[ -z "${OAUTH_CLIENT_ID}" && "${ALLOW_GCLOUD_TOKENS}" != "true" ]]; then
  log_error "Set OAUTH_CLIENT_ID (course Desktop OAuth client) in config.env, or ALLOW_GCLOUD_TOKENS=true for TA-only testing."
  exit 1
fi
[[ -z "${OAUTH_CLIENT_ID}" ]] && log_warn "No OAUTH_CLIENT_ID: only TAs with gcloud tokens over port-forward can sign in."
[[ "${ALLOW_GCLOUD_TOKENS}" == "true" ]] && log_warn "ALLOW_GCLOUD_TOKENS=true: any allowed account's gcloud token is accepted."
if ! gcloud storage buckets describe "gs://${STUDENT_BUCKET}" --project="${PROJECT}" >/dev/null 2>&1; then
  log_error "gs://${STUDENT_BUCKET} does not exist. Run make storage first."
  exit 1
fi
if [[ -n "${TPU_ENV_NAME}" ]]; then
  if ! gcloud storage ls "gs://${TARTAN_BUCKET}/envs/${TPU_ENV_NAME}/.ready" >/dev/null 2>&1; then
    log_error "TPU env gs://${TARTAN_BUCKET}/envs/${TPU_ENV_NAME} is missing or unfinished. Build it: make tpu-env TPU_ENV_NAME=${TPU_ENV_NAME}"
    exit 1
  fi
else
  log_warn "TPU_ENV_NAME is empty: jobs use the base image's own python3 and packages."
fi
if [[ "${TPU_BASE_IMAGE}" == *":latest" ]]; then
  log_warn "TPU_BASE_IMAGE ends in :latest. Pin a tag so the image and TPU env cannot drift apart."
fi
log_info "namespace:   ${NAMESPACE}"
log_info "base image:  ${TPU_BASE_IMAGE}"
log_info "tpu env:     ${TPU_ENV_NAME:-<image python>}"
log_info "runs bucket: gs://${STUDENT_BUCKET}   tartan: gs://${TARTAN_BUCKET}"

log_header "Priority classes"
kubectl --context="${GKE_CTX}" apply -f "${REPO_ROOT}/k8s/priority-classes.yaml" >/dev/null
log_success "platform-core and student-tpu-job present"

log_header "Service code and job wrapper (ConfigMaps)"
CODE_ARGS=(--from-file="${REPO_ROOT}/service/requirements.txt")
for f in "${REPO_ROOT}"/service/tpu_submit/*.py; do CODE_ARGS+=(--from-file="${f}"); done
"${K[@]}" create configmap tpu-submit-code "${CODE_ARGS[@]}" --dry-run=client -o yaml | "${K[@]}" apply -f - >/dev/null
"${K[@]}" create configmap tpu-entrypoint --from-file="${REPO_ROOT}/job/tpu_entrypoint.py" \
  --dry-run=client -o yaml | "${K[@]}" apply -f - >/dev/null
log_success "tpu-submit-code, tpu-entrypoint"

log_header "Deploying tpu-submit"
render() {
  sed -e "s|__NAMESPACE__|${NAMESPACE}|g" \
      -e "s|__OAUTH_CLIENT_ID__|${OAUTH_CLIENT_ID}|g" \
      -e "s|__ALLOW_GCLOUD_TOKENS__|${ALLOW_GCLOUD_TOKENS}|g" \
      -e "s|__ALLOWED_EMAIL_DOMAINS__|${ALLOWED_EMAIL_DOMAINS}|g" \
      -e "s|__ALLOWED_EMAILS__|${ALLOWED_EMAILS}|g" \
      -e "s|__ADMIN_EMAILS__|${ADMIN_EMAILS}|g" \
      -e "s|__TPU_BASE_IMAGE__|${TPU_BASE_IMAGE}|g" \
      -e "s|__TPU_ENV_NAME__|${TPU_ENV_NAME}|g" \
      -e "s|__STUDENT_BUCKET__|${STUDENT_BUCKET}|g" \
      -e "s|__TARTAN_BUCKET__|${TARTAN_BUCKET}|g" \
      -e "s|__DATASETS__|${DATASETS}|g" \
      -e "s|__DEFAULT_DATASET__|${DEFAULT_DATASET}|g" \
      -e "s|__TPU_ACCELERATOR__|${TPU_ACCELERATOR}|g" \
      -e "s|__TPU_TOPOLOGY__|${TPU_TOPOLOGY}|g" \
      -e "s|__MAX_JOB_HOURS__|${MAX_JOB_HOURS}|g" \
      -e "s|__CHIP_HOUR_BUDGET__|${CHIP_HOUR_BUDGET}|g" \
      -e "s|__MAX_ACTIVE_JOBS__|${MAX_ACTIVE_JOBS}|g" \
      -e "s|__JOB_DISK__|${JOB_DISK}|g" \
      -e "s|__REVISION__|${1}|g" \
      "${REPO_ROOT}/k8s/tpu-submit.yaml"
}
# The revision covers code, wrapper, and settings, so a change to any of them rolls
# the pod and an unchanged redeploy does not.
REVISION=$( { cat "${REPO_ROOT}"/service/requirements.txt "${REPO_ROOT}"/service/tpu_submit/*.py \
                  "${REPO_ROOT}/job/tpu_entrypoint.py"; render x; } | sha256sum | cut -c1-12)
if grep -q "__[A-Z_]*__" <(render "${REVISION}"); then
  log_error "Unfilled placeholders in k8s/tpu-submit.yaml: $(render "${REVISION}" | grep -o "__[A-Z_]*__" | sort -u | tr '\n' ' ')"
  exit 1
fi
render "${REVISION}" | "${K[@]}" apply -f -
"${K[@]}" rollout status deployment/tpu-submit --timeout=10m
log_success "tpu-submit is up (revision ${REVISION})"

cat <<EOF

Next:
  make smoke-submit        one real job end to end through the service
  make expose              public HTTPS URL for students (prints tpu_course.json values)
EOF
