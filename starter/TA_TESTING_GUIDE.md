# TA testing guide: local CLI beside JupyterHub

This folder is what a student clones. `submit_tpu.py` here matches `notebooks/submit_tpu.py` in the course repo (the file JupyterHub mounts at `/opt/course/submit_tpu.py`). Notebook submission is unchanged: same hub token, same `submit_tpu.submit()` API.

Nothing in this checklist edits `k8s/ingress-iap.yaml`, `k8s/jupyterhub-values.yaml`, or the hub deploy scripts. The in-cluster Service stays ClusterIP. Laptop access for this test is `kubectl port-forward`.

## 1. Roll out the updated tpu-submit image

From the course repo, with `config.env` loaded:

```bash
make image PROJECT=your-gcp-project
kubectl -n cmu-idl rollout restart deployment/tpu-submit
kubectl -n cmu-idl rollout status deployment/tpu-submit --timeout=10m
```

`make image` builds both images via `scripts/01_build_image.sh`. Only `tpu-submit` needs the restart. The next student job picks up a new `tpu-job` image on its own.

Confirm the pod has the new auth settings (defaults are enough for port-forward):

```bash
kubectl -n cmu-idl set env deployment/tpu-submit --list | grep -E 'OIDC_AUDIENCES|ALLOWED_EMAIL'
```

Expect `OIDC_AUDIENCES=tpu-submit` and `ALLOWED_EMAIL_DOMAINS=andrew.cmu.edu`. Add extra domains or TA emails with `kubectl set env` if someone is not on `@andrew.cmu.edu`. Do not remove the JupyterHub `HUB_API_URL` setting.

## 2. Laptop smoke test (no cluster)

```bash
cd starter_template
python -m pip install -U "jax[cpu]" flax pyyaml
python train.py --config config.yaml --smoke-test
```

This sets `JAX_PLATFORMS=cpu`, runs two synthetic batches, checks shapes, and exits. It does not call `tpu-submit`. It should finish in a few seconds.

## 3. Submit a TPU job from the laptop

`gcloud auth login` once, with the Andrew account. `kubectl` must already point at the course cluster (the same context `make hub` uses).

```bash
python submit_tpu.py run --entry train.py --config config.yaml --port-forward --follow
```

What that does:

1. `kubectl port-forward svc/tpu-submit` in namespace `cmu-idl` (override with `--namespace`).
2. `gcloud auth print-identity-token --audiences=tpu-submit`.
3. Packs this directory, skipping `.git`, caches, `dataset/`, `img_cache/`, `*.npy`, and `*.zip`.
4. Queues one v5e job and streams its log.

`--port-forward` does not change DNS or the hub Ingress. `gcloud compute start-iap-tunnel` targets VMs, not this Service, so do not use it here.

## 4. Detach, re-attach, download

While logs are streaming, press Ctrl+C. The process prints re-attach and cancel commands and exits. The Kubernetes Job keeps running. The port-forward was local to that process, so the next command needs `--port-forward` again:

```bash
python submit_tpu.py logs JOB_ID --port-forward --follow
python submit_tpu.py status JOB_ID --port-forward
python submit_tpu.py download JOB_ID --port-forward --file submission.csv --out ./outputs
python submit_tpu.py cancel JOB_ID --port-forward   # only when you mean to stop it
```

`status` prints state, Kueue position while queued (`#N in line`), and pod phase once a pod exists. `download` reads `expts/submission.csv` from the student bucket through tpu-submit. That file is the durable copy. The notebook home PVC is not mounted into the job.

## 5. Confirm JupyterHub still submits

From the course repo, not from this folder:

```bash
make test
HUB_TOKEN=... make smoke-submit PROJECT=your-gcp-project
```

`make test` is local (no cloud). `make smoke-submit` is `scripts/13_smoke_submit.sh`: a hub API token, a port-forward, and `submit_tpu.submit()` the way a notebook calls it. A notebook on the hub still uses `JUPYTERHUB_API_TOKEN` and does not go through Google OIDC.

## Optional: public URL later

`make submit-ingress` applies `k8s/ingress-tpu-submit.yaml` only. It creates `tpu-submit-public`, a separate Ingress, and a separate static IP. The hub Ingress is not modified. After the IAP client id exists, set:

```bash
kubectl -n cmu-idl set env deployment/tpu-submit \
  OIDC_AUDIENCES=tpu-submit,IAP_OAUTH_CLIENT_ID
```

Keep `tpu-submit` in that list so step 3 keeps working. Against the public host, pass `--audience IAP_OAUTH_CLIENT_ID` and `TPU_SUBMIT_URL=https://...` instead of `--port-forward`. Details are printed by `scripts/14_expose_submit.sh`.
