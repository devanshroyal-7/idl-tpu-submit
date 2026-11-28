# idl-tpu-submit

Laptop-first TPU access for CMU 11-785. Students write and test their homework locally
on a small data subset, then send it to a shared pool of Cloud TPU v5e chips with one
command and watch it from their terminal. A student holds a chip only while their job
runs. No notebooks, no Kubernetes access for students, no Docker images to rebuild.

## Student workflow

```
 ┌───────────────────────── ON THE LAPTOP (CPU, free) ─────────────────────────┐
 │  1. git clone <homework starter>   code + hwN_data_subset/ + tests/ + config │
 │     pip install -r requirements.txt   (jax[cpu], same versions as the TPU)   │
 │                                                                             │
 │  2. edit model / config ──► pytest ──► python train.py --smoke-test         │
 │          ▲                                   │                              │
 │          └────── iterate ◄── python train.py --epochs 2   (subset data)     │
 │                                                                             │
 │  3. python submit_tpu.py login          once per machine, browser sign-in   │
 │     python submit_tpu.py run --entry train.py --config config.yaml          │
 └───────────────────────────────────┬─────────────────────────────────────────┘
                                     │ code only (no data, checkpoints, secrets)
                                     ▼
 ┌──────────────────────────── COURSE TPU SERVICE ─────────────────────────────┐
 │  tpu-submit: checks your @andrew.cmu.edu sign-in, 1 active job, budget      │
 │    ──► Kueue queue ("#3 in line") ──► v5e chip (flex first, else on-demand) │
 │  on the chip: full dataset at DATA_ROOT, course env, your train.py runs;    │
 │    job.log + expts/ uploaded every few minutes and at exit; a job pushed    │
 │    off its chip restarts and resumes from its last checkpoint               │
 └───────────────────────────────────┬─────────────────────────────────────────┘
                                     ▼
 ┌───────────────────────── BACK ON THE LAPTOP (anytime) ──────────────────────┐
 │  log streams live; Ctrl+C detaches, the job keeps running                   │
 │  python submit_tpu.py status               queued/running/done, place in line│
 │  python submit_tpu.py logs <id>            re-attach                        │
 │  python submit_tpu.py cancel <id>          free the chip                    │
 │  python submit_tpu.py download <id> --file submission.csv   ──► Kaggle      │
 └─────────────────────────────────────────────────────────────────────────────┘
```

What a homework repo needs to work with this (see `starter/` and HW1P2_JAX_CLI):

- `train.py --smoke-test` runs a couple of batches on CPU on a laptop, and on the chip
  when it runs inside a job (`TPU_JOB_ID` is set), so one flag checks both.
- Data path from `DATA_ROOT` when set, else the local subset.
- Everything worth keeping (checkpoints, `submission.csv`) written under `expts/`.
- `submit_tpu.py` and `tpu_course.json` from `make starter`.

## Layout

```
client/submit_tpu.py     the student CLI and Python API (requests + stdlib only)
service/tpu_submit/      tpu-submit: auth, limits, Job template, uploads, logs
job/tpu_entrypoint.py    runs on the chip: unpack, run, upload expts/ and job.log
k8s/                     tpu-submit, public ingress, Kueue queues, priority classes
scripts/                 setup steps behind the make targets
starter/                 template homework repo
requirements-tpu.txt     packages for the job env, on top of the JAX TPU image
tests/                   service, client, and wrapper tests (no cloud)
```

## How it fits together

- **Sign-in.** The CLI signs in with the course's Google OAuth client ("Desktop app"
  type): a browser opens once, the refresh token is kept in
  `~/.config/idl-tpu/credentials.json`, and each request carries a Google ID token
  whose audience is that client. tpu-submit verifies it and checks the email
  (verified, `@andrew.cmu.edu` or allowlisted). `gcloud auth print-identity-token
  --audiences=...` does not work for user accounts, which is why there is a course
  client at all.
- **Jobs.** tpu-submit builds every Job from one template: one v5e chip, the stock
  JAX TPU image, the Kueue queue, a deadline, no Kubernetes credentials. The wrapper
  comes from a ConfigMap; Python and packages come from an immutable env on the
  read-only Tartan mount (`/tartan/11785/envs/<TPU_ENV_NAME>`).
- **No images.** Changing packages is `make tpu-env` with a new name plus
  `make deploy`. tpu-submit itself runs on `python:3.12-slim` and pip-installs its
  five dependencies at start.
- **Queueing.** Kueue admits to DWS flex capacity first, then on-demand. A job whose
  node never arrives is released and requeued after 10 minutes (`waitForPodsReady`).

## Admin setup

```bash
cp config.env.example config.env      # PROJECT, buckets, OAUTH_CLIENT_ID/SECRET, ...
make preflight                        # quota and zones, free
make cluster                          # Autopilot + Kueue + queues (~12 min, once)
make storage                          # buckets + Workload Identity grants
make tpu-env TPU_ENV_NAME=idlf26-tpu-1
#   then set TPU_ENV_NAME=idlf26-tpu-1 and pin TPU_BASE_IMAGE in config.env
make deploy                           # tpu-submit
make smoke-submit                     # one real TPU job end to end
make expose                           # public HTTPS URL; set SUBMIT_URL in config.env
make starter DEST=../hw1p2            # put submit_tpu.py + tpu_course.json in a homework repo
make teardown-submit                  # remove tpu-submit, warm pool, ingress, and IP (keep cluster)
make teardown                         # delete the whole cluster + audit all billable GCP resources
```

The course OAuth client: Google Cloud console → APIs & Services → Credentials →
Create credentials → OAuth client ID → Application type **Desktop app**. The OAuth
consent screen must be **Internal** (CMU accounts only). Put the id and secret in
config.env. A desktop client's secret is not confidential by design; it ships in
`tpu_course.json`, and tpu-submit decides who gets in.

## TA testing without the public URL

```bash
# tpu-submit deployed with ALLOW_GCLOUD_TOKENS=true (never in class)
gcloud auth login
python client/submit_tpu.py --help
cd ../HW1P2_JAX_CLI
python submit_tpu.py run --port-forward --entry train.py --config config.yaml --dataset none -- --smoke-test
```

`--port-forward` reaches the in-cluster Service through `kubectl`, so it needs cluster
access; students never use it.

## Tests

```bash
pip install -r requirements-dev.txt
make test
```

## History

Started as [shared-tpu-notebooks](https://github.com/ayushmorbar/shared-tpu-notebooks)
(JupyterHub + TPU jobs). This repo keeps the history of the parts that survived:
Ayush Morbar's Tartan storage and shared-env work, Devansh's tpu-submit service and
CLI, and Willis Zhang's original cluster and Kueue setup.
