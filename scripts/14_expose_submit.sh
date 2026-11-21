#!/usr/bin/env bash
# ==============================================================================
# Script: 14_expose_submit.sh
# Description: Public HTTPS URL for tpu-submit, the address students' CLI uses.
#
# Reserves a global static IP, applies k8s/ingress-tpu-submit.yaml (Ingress, managed
# certificate, HTTPS only), and prints the tpu_course.json values for the starter repo.
# Auth is done by tpu-submit itself (course OAuth client), not by IAP.
#
# TAs can test before this exists with:
#   python submit_tpu.py --port-forward ...   (needs ALLOW_GCLOUD_TOKENS=true or a login)
# ==============================================================================

source "$(dirname "$0")/common.sh"
require_project
check_prereqs gcloud kubectl
ensure_k8s_context

IP_NAME="${SUBMIT_IP_NAME:-tpu-submit-ip}"
K=(kubectl --context="${GKE_CTX}")

echo "==> APIs"
gcloud services enable compute.googleapis.com --project="${PROJECT}" >/dev/null

echo "==> static IP ${IP_NAME}"
if ! gcloud compute addresses describe "${IP_NAME}" --global --project="${PROJECT}" >/dev/null 2>&1; then
  gcloud compute addresses create "${IP_NAME}" --global --project="${PROJECT}" >/dev/null
fi
IP=$(gcloud compute addresses describe "${IP_NAME}" --global --project="${PROJECT}" --format="value(address)")

if [[ -n "${SUBMIT_HOST:-}" ]]; then
  HOST="${SUBMIT_HOST}"
elif [[ -n "${DOMAIN:-}" ]]; then
  HOST="submit.${DOMAIN}"
else
  # submit.<ip>.nip.io resolves to that IP, so the managed certificate can validate
  # without a DNS zone.
  HOST="submit.${IP}.nip.io"
fi

echo "==> BackendConfig, Service tpu-submit-public, certificate, Ingress (${HOST})"
# Earlier versions put IAP in front; remove that BackendConfig if it is still there.
"${K[@]}" -n "${NAMESPACE}" delete backendconfig tpu-submit-iap --ignore-not-found >/dev/null
sed -e "s|__SUBMIT_HOST__|${HOST}|g" -e "s|__NAMESPACE__|${NAMESPACE}|g" \
  "${REPO_ROOT}/k8s/ingress-tpu-submit.yaml" | "${K[@]}" apply -f -

cat <<EOF

==> tpu-submit public host: https://${HOST}
    A record (only if you are not using nip.io): ${HOST} -> ${IP}
    The managed certificate usually takes 15-60 minutes. Check it with:
      kubectl -n ${NAMESPACE} get managedcertificate tpu-submit-cert
      curl -fsS https://${HOST}/healthz

    Put this in starter/tpu_course.json (make starter copies it into each homework):
      {"url": "https://${HOST}",
       "client_id": "${OAUTH_CLIENT_ID:-<course desktop OAuth client id>}",
       "client_secret": "<its client secret>"}
EOF
