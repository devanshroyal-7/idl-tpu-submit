#!/usr/bin/env bash
# ==============================================================================
# Script: 14_expose_submit.sh
# Description: Opt-in public HTTPS path to tpu-submit for the laptop CLI.
#
# Does not modify the JupyterHub Ingress (k8s/ingress-iap.yaml) or the in-cluster
# ClusterIP Service. `make hub` and `make iap` do not apply this file.
#
# Until you run it, test from a laptop with:
#   python submit_tpu.py run --entry train.py --port-forward --follow
# ==============================================================================
source "$(dirname "$0")/common.sh"
require_project
check_prereqs gcloud kubectl
ensure_k8s_context

IP_NAME="${SUBMIT_IP_NAME:-tpu-submit-ip}"
K=(kubectl --context="${GKE_CTX}")

echo "==> APIs"
gcloud services enable iap.googleapis.com compute.googleapis.com --project="${PROJECT}" >/dev/null

echo "==> static IP ${IP_NAME} (separate from the hub IP)"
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
  # without a DNS zone. This is not the hub hostname.
  HOST="submit.${IP}.nip.io"
fi

echo "==> BackendConfig, Service tpu-submit-public, certificate, Ingress (${HOST})"
sed -e "s|__SUBMIT_HOST__|${HOST}|g" -e "s|__NAMESPACE__|${NAMESPACE}|g" \
  "${REPO_ROOT}/k8s/ingress-tpu-submit.yaml" | "${K[@]}" apply -f -

cat <<EOF

==> tpu-submit public host: https://${HOST}
    A record (only if you are not using nip.io): ${HOST} -> ${IP}
    The hub Ingress and its IP are unchanged.

    The managed certificate usually takes 15-60 minutes. Check it with:
      kubectl -n ${NAMESPACE} get managedcertificate tpu-submit-cert

    Project-level roles/iap.httpsResourceAccessor from \`make iap\` covers this
    backend too. If a signed-in user is denied, re-run \`make iap\`.

    After the load balancer exists, read the IAP OAuth client id:
      gcloud compute backend-services list --project=${PROJECT} --format='table(name)'
      gcloud compute backend-services describe BACKEND_NAME --global --project=${PROJECT} \\
        --format='value(iap.oauth2ClientId)'

    Then accept both audiences so port-forward (audience tpu-submit) still works:
      kubectl -n ${NAMESPACE} set env deployment/tpu-submit \\
        OIDC_AUDIENCES=tpu-submit,IAP_OAUTH_CLIENT_ID

    Laptop against the public URL (IAP rejects any other audience):
      export TPU_SUBMIT_URL=https://${HOST}
      python submit_tpu.py run --audience IAP_OAUTH_CLIENT_ID --entry train.py --follow

EOF
