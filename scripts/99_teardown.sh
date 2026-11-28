#!/usr/bin/env bash
# ==============================================================================
# Script: 99_teardown.sh
# Description: Full idl-tpu-submit teardown and GCP billing audit.
#
# Usage:
#   bash scripts/99_teardown.sh                   # delete cluster/LB/IP, keep GCS buckets
#   bash scripts/99_teardown.sh --delete-buckets  # also delete STUDENT_BUCKET (keeps Tartan unless removed manually)
#
# Deletes tpu-submit, public ingress (Load Balancer), warm TPU nodes, the GKE
# Autopilot cluster, and the static IP, then prints every remaining billable
# resource in PROJECT (clusters, VMs, TPU VMs, queued resources, static IPs,
# forwarding rules, persistent disks, and GCS buckets).
# ==============================================================================
source "$(dirname "$0")/common.sh"
require_project
check_prereqs gcloud

DELETE_BUCKETS=false
for arg in "$@"; do
  case "${arg}" in
    --delete-buckets) DELETE_BUCKETS=true ;;
    *)
      echo "usage: $(basename "$0") [--delete-buckets]" >&2
      exit 1
      ;;
  esac
done

TPU_AUDIT_ZONES="${TPU_AUDIT_ZONES:-us-west4-a us-west4-b us-central1-a us-central1-b us-south1-a us-east5-a europe-west4-a europe-west4-b}"

if gcloud container clusters describe "${CLUSTER}" --region="${REGION}" --project="${PROJECT}" >/dev/null 2>&1; then
  if command -v kubectl >/dev/null 2>&1; then
    log_header "Pre-cleanup: draining tpu-submit, warm pool, jobs, and Ingress before deleting cluster"
    bash "${SCRIPT_DIR}/98_teardown_submit.sh" || true
    # Wait briefly for GKE Ingress controller to release forwarding rules before cluster deletion.
    sleep 10
  fi
  log_header "Deleting GKE Autopilot cluster '${CLUSTER}' in '${REGION}'"
  gcloud container clusters delete "${CLUSTER}" \
    --region="${REGION}" --project="${PROJECT}" --quiet 2>&1 || log_warn "Cluster delete returned non-zero."
else
  log_info "Cluster '${CLUSTER}' in '${REGION}' already deleted."
fi

IP_NAME="${SUBMIT_IP_NAME:-tpu-submit-ip}"
log_header "Ensuring static IP '${IP_NAME}' is deleted"
if gcloud compute addresses describe "${IP_NAME}" --global --project="${PROJECT}" >/dev/null 2>&1; then
  gcloud compute addresses delete "${IP_NAME}" --global --project="${PROJECT}" --quiet >/dev/null 2>&1 || true
  log_success "deleted ${IP_NAME}"
else
  log_info "${IP_NAME} already gone"
fi

echo
log_header "GCP Billing Audit for project '${PROJECT}' (anything listed below can still accrue charges)"

echo "--- GKE clusters ---"
gcloud container clusters list --project="${PROJECT}" --format="table(name,location,status)" 2>&1 || true

echo "--- Compute Engine VM instances ---"
gcloud compute instances list --project="${PROJECT}" --format="table(name,zone,machineType.basename(),status)" 2>&1 || true

echo "--- Cloud TPU VMs ---"
for Z in ${TPU_AUDIT_ZONES}; do
  gcloud compute tpus tpu-vm list --zone="${Z}" --project="${PROJECT}" \
    --format="value(name,acceleratorType,state)" 2>/dev/null | sed "s/^/${Z}  /" || true
done

echo "--- Cloud TPU queued resources ---"
for Z in ${TPU_AUDIT_ZONES}; do
  gcloud compute tpus queued-resources list --zone="${Z}" --project="${PROJECT}" \
    --format="value(name,state.state)" 2>/dev/null | sed "s/^/${Z}  /" || true
done

echo "--- Static IP addresses ---"
gcloud compute addresses list --project="${PROJECT}" --format="table(name,region,address,status)" 2>&1 || true

echo "--- Forwarding rules (Load Balancers) ---"
gcloud compute forwarding-rules list --project="${PROJECT}" --format="table(name,region,IPAddress,target)" 2>&1 || true

echo "--- Persistent disks ---"
gcloud compute disks list --project="${PROJECT}" --format="table(name,zone,sizeGb,type.basename(),status)" 2>&1 || true

echo "--- GCS buckets ---"
SEEN_BUCKETS=""
for B in "${STUDENT_BUCKET}" "${TARTAN_BUCKET}" "${DATASET_BUCKET}"; do
  if [[ -n "${B}" && " ${SEEN_BUCKETS} " != *" ${B} "* ]]; then
    SEEN_BUCKETS="${SEEN_BUCKETS} ${B}"
    if gcloud storage buckets describe "gs://${B}" --project="${PROJECT}" >/dev/null 2>&1; then
      if [[ "${DELETE_BUCKETS}" == "true" && "${B}" == "${STUDENT_BUCKET}" ]]; then
        log_info "deleting gs://${B} (--delete-buckets)"
        gcloud storage rm -r "gs://${B}" --project="${PROJECT}" >/dev/null 2>&1 || true
      else
        echo "kept: gs://${B}  (delete manually if unneeded: gcloud storage rm -r gs://${B})"
        gcloud storage du -s "gs://${B}" 2>/dev/null || true
      fi
    fi
  fi
done

echo
log_success "Teardown and billing audit complete. Empty compute/TPU/IP/forwarding-rule/disk output means zero compute billing."
