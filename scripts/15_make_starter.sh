#!/usr/bin/env bash
# ==============================================================================
# Script: 15_make_starter.sh
# Description: Put the student CLI into a homework repo.
#
#   DEST does not exist  -> copy starter/ there (template homework repo)
#   DEST exists          -> refresh only submit_tpu.py and tpu_course.json, so an
#                           existing homework repo (e.g. HW1P2_JAX_CLI) keeps its code
#
# tpu_course.json is written from config.env (SUBMIT_URL, OAUTH_CLIENT_ID,
# OAUTH_CLIENT_SECRET). The client secret of a "Desktop app" OAuth client is not a
# secret in Google's model; it ships with the CLI. Access is decided by tpu-submit.
#
# Usage: make starter DEST=../hw2p2-starter
# ==============================================================================
source "$(dirname "$0")/common.sh"

DEST="${DEST:-}"
[[ -n "${DEST}" ]] || { log_error "Set DEST=<path to the homework repo>"; exit 1; }
for v in SUBMIT_URL OAUTH_CLIENT_ID OAUTH_CLIENT_SECRET; do
  [[ -n "${!v}" ]] || log_warn "${v} is empty in config.env; tpu_course.json will be incomplete."
done

if [[ ! -e "${DEST}" ]]; then
  log_header "New homework repo at ${DEST}"
  mkdir -p "${DEST}"
  cp -r "${REPO_ROOT}/starter/." "${DEST}/"
  rm -f "${DEST}/TA_TESTING_GUIDE.md"
else
  log_header "Refreshing the TPU client in ${DEST}"
fi

cp "${REPO_ROOT}/client/submit_tpu.py" "${DEST}/submit_tpu.py"
python3 - "${DEST}/tpu_course.json" <<PY
import json, sys
cfg = {"url": "${SUBMIT_URL}".rstrip("/"), "client_id": "${OAUTH_CLIENT_ID}",
       "client_secret": "${OAUTH_CLIENT_SECRET}", "domain": "${ALLOWED_EMAIL_DOMAINS%%,*}"}
with open(sys.argv[1], "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
log_success "submit_tpu.py and tpu_course.json in ${DEST}"
echo "    Students: python submit_tpu.py login, then python submit_tpu.py run --entry train.py"
