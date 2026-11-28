# ==============================================================================
# idl-tpu-submit: course TPU pool for laptop-first homework
#
# Every target is a thin wrapper. Settings live in config.env (copy
# config.env.example); defaults live in scripts/common.sh. Anything can be
# overridden on the command line, e.g. `make tpu-env TPU_ENV_NAME=idlf26-tpu-2`.
# ==============================================================================

.PHONY: help test preflight cluster storage tpu-env deploy expose smoke-submit \
        warm-on warm-off starter starter-sync shared-env teardown-submit teardown

help:
	@echo "One-time setup (in order):"
	@echo "  make preflight            regional TPU quota and zones (free)"
	@echo "  make cluster              GKE Autopilot, Kueue queues, priority classes (~12 min)"
	@echo "  make storage              buckets + Workload Identity grants"
	@echo "  make tpu-env TPU_ENV_NAME=idlf26-tpu-1   build the job env on Tartan (no Docker)"
	@echo "  make deploy               tpu-submit service (code + job wrapper as ConfigMaps)"
	@echo "  make expose               public HTTPS URL for the student CLI"
	@echo "  make smoke-submit         one real TPU job end to end"
	@echo ""
	@echo "Per homework:"
	@echo "  make starter DEST=../hw1p2-starter   new student repo from starter/, or refresh"
	@echo "                            submit_tpu.py + tpu_course.json in an existing one"
	@echo "  make starter-sync         copy client/submit_tpu.py into starter/ after editing it"
	@echo ""
	@echo "Day to day:"
	@echo "  make test                 service, client, and job-wrapper tests (no cloud)"
	@echo "  make warm-on [WARM=n]     keep n TPU nodes warm before a deadline; make warm-off"
	@echo "  make teardown-submit      remove tpu-submit, jobs, warm pool, ingress, and static IP (keep cluster)"
	@echo "  make teardown             delete the cluster and audit all remaining billable resources"
	@echo ""
	@echo "Legacy (JupyterHub cutover only):"
	@echo "  make shared-env           Ayush's notebook env + Jupyter kernel on Tartan"

test:
	python3 -m pytest tests -q

preflight:
	bash scripts/00_preflight.sh

cluster:
	bash scripts/02_create_cluster.sh

storage:
	bash scripts/12_setup_storage.sh

tpu-env:
	bash scripts/10_build_tpu_env.sh

deploy:
	bash scripts/03_deploy_submit.sh

expose:
	bash scripts/14_expose_submit.sh

smoke-submit:
	bash scripts/13_smoke_submit.sh

warm-on:
	bash scripts/07_warm_pool.sh on $(or $(WARM),1)

warm-off:
	bash scripts/07_warm_pool.sh off

starter:
	bash scripts/15_make_starter.sh

starter-sync:
	cp client/submit_tpu.py starter/submit_tpu.py

shared-env:
	ENV="$(ENV)" REQ="$(REQ)" bash scripts/09_setup_shared_env.sh

teardown-submit:
	bash scripts/98_teardown_submit.sh

teardown:
	bash scripts/99_teardown.sh
