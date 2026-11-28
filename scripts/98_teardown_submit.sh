#!/usr/bin/env bash
# ==============================================================================
# Script: 98_teardown_submit.sh
# Description: Remove tpu-submit, active TPU jobs, warm pool, public ingress,
#              and static IP without deleting the GKE cluster or GCS buckets.
#
# Use this when you want to stop TPU/LoadBalancer billing or reset tpu-submit
# cleanly while leaving the Autopilot cluster and Kueue intact. For full
# cluster deletion and a project-wide billing audit, run `make teardown`.
# ==============================================================================
source "$(dirname "$0")/common.sh"
require_project
check_prereqs gcloud kubectl

ensure_k8s_context
K=(kubectl --context="${GKE_CTX}" -n "${NAMESPACE}")

log_header "Stopping warm pool and active TPU jobs in namespace '${NAMESPACE}'"
if "${K[@]}" get deployment/tpu-warm-pool >/dev/null 2>&1; then
  "${K[@]}" scale deployment/tpu-warm-pool --replicas=0 >/dev/null 2>&1 || true
fi
"${K[@]}" delete deployment/tpu-warm-pool cronjob/tpu-warm-pool-auto-off \
  sa/warm-pool-auto-off role/warm-pool-auto-off rolebinding/warm-pool-auto-off \
  --ignore-not-found >/dev/null 2>&1 || true

"${K[@]}" delete jobs -l app.kubernetes.io/managed-by=tpu-submit --ignore-not-found --wait=false >/dev/null 2>&1 || true
"${K[@]}" delete secrets -l app.kubernetes.io/managed-by=tpu-submit --ignore-not-found >/dev/null 2>&1 || true
log_success "warm pool and TPU jobs cleared"

log_header "Removing public ingress / Load Balancer resources"
"${K[@]}" delete ingress/tpu-submit-ingress managedcertificate/tpu-submit-cert \
  service/tpu-submit-public backendconfig/tpu-submit-backend \
  networkpolicy/tpu-submit-ingress --ignore-not-found >/dev/null 2>&1 || true
log_success "public ingress deleted (GCE Load Balancer releases asynchronously)"

log_header "Removing tpu-submit service, ConfigMaps, and RBAC"
"${K[@]}" delete deployment/tpu-submit service/tpu-submit pdb/tpu-submit \
  networkpolicy/tpu-submit configmap/tpu-submit-code configmap/tpu-entrypoint \
  role/tpu-submit rolebinding/tpu-submit serviceaccount/tpu-submit serviceaccount/tpu-job \
  --ignore-not-found >/dev/null 2>&1 || true
log_success "tpu-submit Kubernetes resources deleted"

IP_NAME="${SUBMIT_IP_NAME:-tpu-submit-ip}"
log_header "Deleting static IP '${IP_NAME}'"
if gcloud compute addresses describe "${IP_NAME}" --global --project="${PROJECT}" >/dev/null 2>&1; then
  gcloud compute addresses delete "${IP_NAME}" --global --project="${PROJECT}" --quiet >/dev/null 2>&1 || true
  log_success "deleted ${IP_NAME}"
else
  log_info "${IP_NAME} already absent"
fi

echo
echo "==> remaining billable check (service teardown only; cluster '${CLUSTER}' kept)"
echo "--- TPU nodes ---"
kubectl --context="${GKE_CTX}" get nodes -l cloud.google.com/gke-tpu-accelerator --no-headers 2>/dev/null || echo "none"
echo "--- forwarding rules (Load Balancers) ---"
gcloud compute forwarding-rules list --project="${PROJECT}" --format="table(name,region,IPAddress,target)" 2>/dev/null || true
echo "--- static IPs ---"
gcloud compute addresses list --project="${PROJECT}" --format="table(name,region,address,status)" 2>/dev/null || true
echo "--- GCS buckets (kept; storage bills until deleted) ---"
for B in "${TARTAN_BUCKET}" "${STUDENT_BUCKET}" "${DATASET_BUCKET}"; do
  if [[ -n "${B}" ]] && gcloud storage buckets describe "gs://${B}" --project="${PROJECT}" >/dev/null 2>&1; then
    echo "gs://${B}"
  fi
done | sort -u
