"""Small Flax NNX entrypoint for the laptop CLI and a queued TPU job.

    python train.py --config config.yaml --smoke-test   # CPU, two batches, then exit
    python train.py --config config.yaml                # full run (TPU on the cluster)

On a laptop the smoke test forces JAX_PLATFORMS=cpu before JAX is imported; inside a
TPU job (TPU_JOB_ID is set) it runs on the chip, so the same flag checks the TPU path. Full runs log with tqdm
(mininterval 2s, so the streamed log stays readable), optional wandb, and an Orbax V1
checkpoint under checkpoint_dir. submission.csv is written under expts/ so
`submit_tpu.py download JOB --file submission.csv` can fetch it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


if "--smoke-test" in sys.argv and not os.environ.get("TPU_JOB_ID"):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
from flax import nnx


def load_config(path: str) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required to read config.yaml (pip install pyyaml).") from exc
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must be a YAML mapping.")
    return data


def resolve_data(cfg: dict, smoke: bool) -> str:
    """Local subset on a laptop. On a TPU pod, DATA_ROOT or the shared mount."""
    local = cfg["data"]["local"]
    if smoke:
        return local
    from_env = os.environ.get("DATA_ROOT", "").strip()
    if from_env:
        return from_env
    shared = cfg["data"]["shared"]
    if os.path.isdir(shared):
        return shared
    return local


class Tiny(nnx.Module):
    def __init__(self, features: int, n_classes: int, *, rngs: nnx.Rngs):
        self.linear = nnx.Linear(features, n_classes, rngs=rngs)

    def __call__(self, x):
        return self.linear(x)


def batch(step: int, batch_size: int, features: int, n_classes: int):
    key = jax.random.PRNGKey(step)
    x_key, y_key = jax.random.split(key)
    x = jax.random.normal(x_key, (batch_size, features), dtype=jnp.float32)
    y = jax.random.randint(y_key, (batch_size,), 0, n_classes)
    return x, y


def smoke(cfg: dict, data_path: str) -> None:
    devices = jax.devices()
    assert devices, "no JAX devices found"
    if not os.environ.get("TPU_JOB_ID"):
        assert devices[0].platform == "cpu", devices
    features = int(cfg["features"])
    n_classes = int(cfg["classes"])
    model = Tiny(features, n_classes, rngs=nnx.Rngs(0))
    for step in range(2):
        x, y = batch(step, batch_size=2, features=features, n_classes=n_classes)
        logits = model(x)
        assert logits.shape == (2, n_classes), logits.shape
        assert y.shape == (2,), y.shape
    print(f"smoke ok  data={data_path}  logits={tuple(logits.shape)}  device={devices[0]}", flush=True)


def _wandb():
    try:
        import wandb
    except ImportError:
        print("wandb is not installed; continuing without it", flush=True)
        return None
    mode = "online" if os.environ.get("WANDB_API_KEY") else "disabled"
    wandb.init(project=os.environ.get("WANDB_PROJECT", "11785-starter"), mode=mode)
    return wandb


def save_checkpoint(model: Tiny, directory: str, step: int) -> None:
    """Orbax V1: CheckpointManager + args.Composite / args.StandardSave."""
    import orbax.checkpoint as ocp
    from orbax.checkpoint import args as ocp_args

    path = os.path.abspath(directory)
    os.makedirs(path, exist_ok=True)
    # Current Orbax re-exports the V1 manager on the package, and also as ocp.v1
    # when that submodule is present.
    v1 = getattr(ocp, "v1", ocp)
    manager_cls = getattr(v1, "CheckpointManager", ocp.CheckpointManager)
    options_cls = getattr(v1, "CheckpointManagerOptions", None) or ocp.CheckpointManagerOptions
    manager = manager_cls(path, options=options_cls(max_to_keep=2))
    state = nnx.state(model)
    pure = state.to_pure_dict() if hasattr(state, "to_pure_dict") else state
    manager.save(step, args=ocp_args.Composite(params=ocp_args.StandardSave(pure)))
    if hasattr(manager, "wait_until_finished"):
        manager.wait_until_finished()
    if hasattr(manager, "close"):
        manager.close()
    print(f"checkpoint step {step} -> {path}", flush=True)


def write_submission(path: str, n_classes: int) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = ["id,label"]
    rows.extend(f"{i},{i % n_classes}" for i in range(4))
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {dest}", flush=True)


def train(cfg: dict, data_path: str) -> None:
    import optax
    from tqdm import tqdm

    print("devices:", jax.devices(), flush=True)
    print("data:", data_path, flush=True)
    tracker = _wandb()
    features = int(cfg["features"])
    n_classes = int(cfg["classes"])
    batch_size = int(cfg["batch"])
    steps = int(cfg["steps"])
    model = Tiny(features, n_classes, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

    @nnx.jit
    def step_fn(model, optimizer, x, y):
        def loss_fn(model):
            logits = model(x)
            one_hot = jax.nn.one_hot(y, n_classes)
            return jnp.mean(optax.softmax_cross_entropy(logits, one_hot))

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    loss = jnp.array(0.0)
    # mininterval keeps a multi-hour TPU log from printing a line every 0.1s.
    for step in tqdm(range(steps), mininterval=2.0):
        x, y = batch(step, batch_size, features, n_classes)
        loss = step_fn(model, optimizer, x, y)
        if tracker is not None:
            tracker.log({"loss": float(loss), "step": step})
    print(f"final loss {float(loss):.4f}", flush=True)
    save_checkpoint(model, cfg["checkpoint_dir"], steps)
    write_submission(cfg["submission_csv"], n_classes)
    if tracker is not None:
        tracker.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CMU 11-785 starter training entrypoint")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="CPU only, two batches, shape checks, then exit",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    data_path = resolve_data(cfg, args.smoke_test)
    if args.smoke_test:
        smoke(cfg, data_path)
        return
    train(cfg, data_path)


if __name__ == "__main__":
    main()
