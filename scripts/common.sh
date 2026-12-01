#!/usr/bin/env bash
# ==============================================================================
# idl-tpu-submit: common bash library
# ==============================================================================
# Sourced by infrastructure automation scripts in scripts/ to provide:
#   1. Automatic configuration loading from config.env (if present)
#   2. Standardized variable defaults across all scripts
#   3. GKE cluster context management and credential retrieval
#   4. Reusable colorized status logging
#   5. Prerequisite verification (gcloud, kubectl, helm)
# ==============================================================================
set -euo pipefail

# ------------------------------------------------------------------------------
# 1. Configuration Discovery & Loading
# ------------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Source config.env if present in the repository root, preserving caller env overrides
# (e.g. `ALLOW_GCLOUD_TOKENS=true make deploy` or `make tpu-env TPU_ENV_NAME=...`).
if [[ -f "${REPO_ROOT}/config.env" ]]; then
  _PRESET_VARS=()
  while IFS= read -r _var; do
    [[ -n "${_var}" ]] || continue
    if [[ -n "${!_var+x}" ]]; then
      _PRESET_VARS+=("${_var}")
      eval "_PRESET_VAL_${_var}=\"\${${_var}}\""
    fi
  done < <(sed -nE 's/^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2/p' "${REPO_ROOT}/config.env")
  set -a
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/config.env"
  set +a
  for _var in "${_PRESET_VARS[@]+"${_PRESET_VARS[@]}"}"; do
    eval "${_var}=\"\${_PRESET_VAL_${_var}}\""
    export "${_var}"
    unset "_PRESET_VAL_${_var}"
  done
  unset _PRESET_VARS _var
fi

# ------------------------------------------------------------------------------
# 2. Standard Variables & Defaults (override any of these in config.env)
# ------------------------------------------------------------------------------
PROJECT="${PROJECT:-${GCP_PROJECT:-}}"
REGION="${REGION:-us-west4}"
CLUSTER="${CLUSTER:-tpu-notebooks}"
NAMESPACE="${NAMESPACE:-${NS:-cmu-idl}}"

# Cluster sizing (02_create_cluster.sh, 07_warm_pool.sh)
STUDENTS="${STUDENTS:-40}"
POOL_CHIPS="${POOL_CHIPS:-32}"
WARM="${WARM:-1}"
CHIP_HR="${CHIP_HR:-1.35}"
TPU_ACCELERATOR="${TPU_ACCELERATOR:-tpu-v5-lite-podslice}"
TPU_TOPOLOGY="${TPU_TOPOLOGY:-1x1}"

# Stock image every TPU job runs. Pin a tag: the TPU env below is built against it.
TPU_BASE_IMAGE="${TPU_BASE_IMAGE:-us-docker.pkg.dev/cloud-tpu-images/jax-ai-image/tpu:latest}"
TPU_IMAGE="${TPU_IMAGE:-${TPU_BASE_IMAGE}}"

# Tartan course storage, mounted read-only in jobs at /tartan/11785 (and /ocean)
TARTAN_BUCKET="${TARTAN_BUCKET:-${OCEAN_BUCKET:-cmu-idl-ocean}}"
TARTAN_MOUNT_PATH="${TARTAN_MOUNT_PATH:-/tartan/11785}"
OCEAN_BUCKET="${TARTAN_BUCKET}"   # older name

# Shared Python envs on Tartan (09_setup_shared_env.sh). TPU_ENV_NAME is the one jobs
# run; build a new name for every change so running jobs never see a half-built env.
SHARED_ENV_NAME="${SHARED_ENV_NAME:-idlf26jax}"
TPU_ENV_NAME="${TPU_ENV_NAME:-}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-requirements.txt}"
ENV_BUILDER_CPU="${ENV_BUILDER_CPU:-2}"
ENV_BUILDER_MEMORY="${ENV_BUILDER_MEMORY:-8Gi}"
ENV_BUILDER_STORAGE="${ENV_BUILDER_STORAGE:-5Gi}"
# Image whose Python the env is built from (BASE_IMAGE= on the make line wins).
SINGLEUSER_IMAGE="${SINGLEUSER_IMAGE:-quay.io/jupyter/scipy-notebook}"
SINGLEUSER_IMAGE_TAG="${SINGLEUSER_IMAGE_TAG:-2024-11-11}"

# tpu-submit service (12_setup_storage.sh, 03_deploy_submit.sh)
STUDENT_BUCKET="${STUDENT_BUCKET:-${PROJECT}-tpu-runs}"
DATASET_BUCKET="${DATASET_BUCKET:-${TARTAN_BUCKET}}"
DATASETS="${DATASETS:-}"
DEFAULT_DATASET="${DEFAULT_DATASET:-}"
MAX_JOB_HOURS="${MAX_JOB_HOURS:-8}"
CHIP_HOUR_BUDGET="${CHIP_HOUR_BUDGET:-0}"
MAX_ACTIVE_JOBS="${MAX_ACTIVE_JOBS:-1}"
JOB_DISK="${JOB_DISK:-100Gi}"
RUNS_RETENTION_DAYS="${RUNS_RETENTION_DAYS:-120}"

# Who may sign in (course "Desktop app" OAuth client; see docs/setup.md)
OAUTH_CLIENT_ID="${OAUTH_CLIENT_ID:-}"
OAUTH_CLIENT_SECRET="${OAUTH_CLIENT_SECRET:-}"
ALLOWED_EMAIL_DOMAINS="${ALLOWED_EMAIL_DOMAINS:-andrew.cmu.edu}"
ALLOWED_EMAILS="${ALLOWED_EMAILS:-}"
ADMIN_EMAILS="${ADMIN_EMAILS:-}"
# TA testing over port-forward with a plain gcloud login. Keep false in class.
ALLOW_GCLOUD_TOKENS="${ALLOW_GCLOUD_TOKENS:-false}"

# Public hostname for tpu-submit (14_expose_submit.sh); empty uses submit.<ip>.nip.io
DOMAIN="${DOMAIN:-}"
# What students' tpu_course.json points at (printed by make expose)
SUBMIT_URL="${SUBMIT_URL:-}"

# GKE Cluster Context Identifier
GKE_CTX="gke_${PROJECT}_${REGION}_${CLUSTER}"

# ------------------------------------------------------------------------------
# 3. Formatted Logging Utilities
# ------------------------------------------------------------------------------
# ANSI Color Codes (disabled if not on a terminal)
if [[ -t 1 ]]; then
  C_RESET="\033[0m"
  C_BOLD="\033[1m"
  C_BLUE="\033[1;34m"
  C_GREEN="\033[1;32m"
  C_YELLOW="\033[1;33m"
  C_RED="\033[1;31m"
  C_CYAN="\033[1;36m"
else
  C_RESET=""
  C_BOLD=""
  C_BLUE=""
  C_GREEN=""
  C_YELLOW=""
  C_RED=""
  C_CYAN=""
fi

log_header() {
  echo -e "\n${C_BOLD}${C_BLUE}==>${C_RESET} ${C_BOLD}$1${C_RESET}"
}

log_info() {
  echo -e "    ${C_CYAN}•${C_RESET} $1"
}

log_success() {
  echo -e "    ${C_GREEN}✓${C_RESET} $1"
}

log_warn() {
  echo -e "    ${C_YELLOW}⚠ Warning:${C_RESET} $1" >&2
}

log_error() {
  echo -e "    ${C_RED}✖ Error:${C_RESET} $1" >&2
}

# ------------------------------------------------------------------------------
# 4. Prerequisites & Environment Verification
# ------------------------------------------------------------------------------
require_project() {
  if [[ -z "${PROJECT}" ]]; then
    log_error "PROJECT is not set."
    echo "       Set it via config.env or export PROJECT=my-gcp-project-id" >&2
    echo "       Example: cp config.env.example config.env" >&2
    exit 1
  fi
}

check_prereqs() {
  local missing=()
  for tool in "$@"; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
      missing+=("${tool}")
    fi
  done

  if [[ ${#missing[@]} -gt 0 ]]; then
    log_error "Missing required tool(s): ${missing[*]}"
    echo "       Please install the required tools and ensure they are in your PATH." >&2
    exit 1
  fi
}

# ------------------------------------------------------------------------------
# 5. GKE Context & Kubernetes Client Management
# ------------------------------------------------------------------------------
ensure_k8s_context() {
  require_project
  check_prereqs gcloud kubectl

  # Fetch credentials when the context is missing, and also when it stopped answering:
  # the control-plane IP can change, which leaves a stale kubeconfig that just times out.
  if ! kubectl config get-contexts -o name 2>/dev/null | grep -qx "${GKE_CTX}" \
     || ! kubectl --context="${GKE_CTX}" --request-timeout=10s get --raw=/version >/dev/null 2>&1; then
    log_info "Fetching GKE cluster credentials for '${CLUSTER}' in '${REGION}'..."
    gcloud container clusters get-credentials "${CLUSTER}" \
      --region="${REGION}" --project="${PROJECT}" >/dev/null 2>&1
  fi
}
