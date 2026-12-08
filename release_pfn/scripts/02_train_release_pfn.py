"""Train ReleasePFN on indexed synthetic episodes and save resumable checkpoints."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn import ARM_PRESETS, ReleasePFNModel, ReleasePriorConfig, generate_release_batch
from release_pfn.model import _context_moments

HEAD_VERSION = "full_support_half_normal_v2"
DEVICES = ("auto", "cpu", "cuda")
BATCH_KEYS = ("x_ctx", "y_ctx", "ctx_valid", "x_qry", "y_qry", "qry_valid")


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def resolve_device(choice):
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    elif not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(choice)


def use_bf16(requested, device):
    return requested and device.type == "cuda" and torch.cuda.is_bf16_supported()


def model_from_config(config):
    kwargs = dict(config)
    if kwargs.pop("head_version", HEAD_VERSION) != HEAD_VERSION:
        raise ValueError("Unsupported model head version")
    return ReleasePFNModel(**kwargs)


def training_config(nominal, max_steps=None, batch_size=None, grad_accum=None):
    settings = dict(nominal)
    if max_steps is not None:
        settings["max_steps"] = max_steps
        for name in ("warmup_steps", "eval_every"):
            original = nominal[name]
            minimum = 1 if name == "eval_every" else 0
            settings[name] = max(minimum, (original * max_steps * 2 + nominal["max_steps"]) //
                                 (2 * nominal["max_steps"]))
    if batch_size is not None:
        settings["batch_size"] = batch_size
    if grad_accum is not None:
        settings["grad_accum"] = grad_accum
    for name in ("max_steps", "batch_size", "grad_accum", "eval_every", "save_every"):
        if settings[name] < 1:
            raise ValueError(f"training.{name} must be positive")
    if settings["warmup_steps"] < 0:
        raise ValueError("training.warmup_steps must be nonnegative")
    return settings


def optimizer_and_scheduler(model, settings):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"],
    )

    def warmup(completed_steps):
        return min(1.0, (completed_steps + 1) / max(1, settings["warmup_steps"]))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, warmup)


def _generate_batch_worker(job):
    prior, arm, seed, start_idx, batch_size = job
    return generate_release_batch(prior, arm, seed, start_idx, batch_size)


class BatchPrefetcher:
    """Bounded, strictly ordered episode batch generator preserving indexed determinism."""

    def __init__(self, prior, arm, seed, batch_size, start_episode, num_batches,
                 workers=0, max_in_flight=None):
        self.prior = prior
        self.arm = arm
        self.seed = seed
        self.batch_size = batch_size
        self.start_episode = start_episode
        self.num_batches = num_batches
        self.workers = int(workers)
        if self.workers < 0:
            raise ValueError("prefetch workers must be nonnegative")
        self.max_in_flight = max_in_flight or max(self.workers * 2, 4)
        self._executor = None
        self._queue = deque()
        self._submitted = 0

    def __enter__(self):
        if self.workers > 0 and self.num_batches > 0:
            self._executor = ProcessPoolExecutor(max_workers=self.workers)
            for _ in range(min(self.num_batches, self.max_in_flight)):
                self._submit_next()
        return self

    def _submit_next(self):
        ep_start = self.start_episode + self._submitted * self.batch_size
        future = self._executor.submit(
            _generate_batch_worker,
            (self.prior, self.arm, self.seed, ep_start, self.batch_size),
        )
        self._queue.append((ep_start, future))
        self._submitted += 1

    def next_batch(self):
        if self._executor is None:
            ep_start = self.start_episode + self._submitted * self.batch_size
            self._submitted += 1
            return generate_release_batch(self.prior, self.arm, self.seed, ep_start, self.batch_size)
        _, future = self._queue.popleft()
        if self._submitted < self.num_batches:
            self._submit_next()
        return future.result()

    def __exit__(self, exc_type, exc, tb):
        if self._executor is not None:
            self._queue.clear()
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        return False


def _to_device_tensors(batch, device):
    if device.type == "cuda":
        return tuple(
            torch.from_numpy(np.ascontiguousarray(batch[key])).pin_memory().to(device, non_blocking=True)
            for key in BATCH_KEYS
        )
    return tuple(torch.as_tensor(batch[key], device=device) for key in BATCH_KEYS)


def batch_nll(model, batch, device, bf16, *, reduction="mean"):
    x_ctx, y_ctx, ctx_valid, x_qry, y_qry, qry_valid = _to_device_tensors(batch, device)
    y_ctx = y_ctx.float()
    observed = ctx_valid & torch.isfinite(y_ctx)
    # Reuse TargetEncoder's population moments and its small-variance fallback.
    # The regressor inverts the same normalization in the original units.
    mean, std = _context_moments(torch.where(observed, y_ctx, 0.0), observed)
    y_qry_z = (y_qry.float() - mean) / std
    x = torch.cat((x_ctx, x_qry), dim=1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(x, y_ctx, x_ctx.shape[1], ctx_valid=ctx_valid)
    return model.criterion.nll(logits, y_qry_z, valid_mask=qry_valid, reduction=reduction)


def train_step_from_batches(model, optimizer, batches, device, bf16):
    optimizer.zero_grad(set_to_none=True)
    if len(batches) == 1:
        loss = batch_nll(model, batches[0], device, bf16, reduction="mean")
        loss.backward()
        optimizer.step()
        return loss.detach()
    total_valid = max(1, sum(int(batch["qry_valid"].sum()) for batch in batches))
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    for batch in batches:
        loss_sum = batch_nll(model, batch, device, bf16, reduction="none").sum()
        (loss_sum / total_valid).backward()
        total_loss = total_loss + loss_sum.detach()
    optimizer.step()
    return total_loss / total_valid


def train_step(model, optimizer, prior, arm, seed, start_idx, settings, device, bf16):
    batch_size, accum = settings["batch_size"], settings["grad_accum"]
    batches = [
        generate_release_batch(prior, arm, seed, start_idx + micro_step * batch_size, batch_size)
        for micro_step in range(accum)
    ]
    return train_step_from_batches(model, optimizer, batches, device, bf16)


@torch.inference_mode()
def validate_breakdown(model, shard, batch_size, device, bf16):
    model.eval()
    total_nll = 0.0
    total_valid = 0
    sib_present_nll = 0.0
    sib_present_valid = 0
    sib_absent_nll = 0.0
    sib_absent_valid = 0
    has_sib = ((shard["x_ctx"][:, :, -2] > 0.5) & (shard["x_ctx"][:, :, -3] < 0.5) & shard["ctx_valid"]).any(axis=1)
    for start in range(0, len(shard["y_ctx"]), batch_size):
        stop = min(start + batch_size, len(shard["y_ctx"]))
        batch = {key: array[start:stop] for key, array in shard.items()}
        per_point = batch_nll(model, batch, device, bf16, reduction="none")
        ep_nll = per_point.sum(dim=1).cpu().numpy()
        ep_valid = batch["qry_valid"].sum(axis=1)
        ep_sib = has_sib[start:stop]
        total_nll += float(ep_nll.sum())
        total_valid += int(ep_valid.sum())
        if ep_sib.any():
            sib_present_nll += float(ep_nll[ep_sib].sum())
            sib_present_valid += int(ep_valid[ep_sib].sum())
        if (~ep_sib).any():
            sib_absent_nll += float(ep_nll[~ep_sib].sum())
            sib_absent_valid += int(ep_valid[~ep_sib].sum())
    model.train()
    return {
        "val_nll": total_nll / max(1, total_valid),
        "val_nll_sib_present": (sib_present_nll / sib_present_valid) if sib_present_valid else None,
        "val_nll_sib_absent": (sib_absent_nll / sib_absent_valid) if sib_absent_valid else None,
        "n_ep_sib_present": int(has_sib.sum()),
        "n_ep_sib_absent": int((~has_sib).sum()),
    }


@torch.inference_mode()
def validate(model, shard, batch_size, device, bf16):
    return validate_breakdown(model, shard, batch_size, device, bf16)["val_nll"]


def read_validation(path, prior):
    with np.load(path, allow_pickle=False) as arrays:
        shard = {key: arrays[key] for key in BATCH_KEYS}
    batch_size = len(shard["y_ctx"])
    columns = prior.max_formulation_features + 4
    for portion, width in (("ctx", prior.max_ctx_len), ("qry", prior.pts_target_total_max)):
        valid = shard[f"{portion}_valid"]
        y = shard[f"y_{portion}"]
        if (shard[f"x_{portion}"].shape != (batch_size, width, columns)
                or y.shape != (batch_size, width) or valid.shape != y.shape
                or valid.dtype != np.bool_ or not valid.any(axis=1).all()
                or not np.isfinite(y[valid]).all()):
            raise ValueError(f"Validation shard has incompatible {portion} arrays")
    if not batch_size:
        raise ValueError("Validation shard has no episodes")
    return shard


def runtime_metadata(device, bf16, prefetch_workers=0):
    info = {
        "device_type": str(device.type),
        "device_name": str(torch.cuda.get_device_name(device)) if device.type == "cuda" else "cpu",
        "bf16": bool(bf16),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "cudnn_version": int(torch.backends.cudnn.version()) if (device.type == "cuda" and torch.backends.cudnn.version() is not None) else None,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False,
        "prefetch_workers": int(prefetch_workers),
    }
    return info


def checkpoint_state(config, settings, arm, seed, step, model, optimizer, scheduler, device,
                     *, best_val_nll=None, val_shard_sha256=None, runtime=None):
    return {
        "config": config,
        "training_config": settings,
        "arm": arm,
        "seed": seed,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "best_val_nll": best_val_nll,
        "val_shard_sha256": val_shard_sha256,
        "runtime_metadata": runtime,
    }


def save_checkpoint(path, state):
    temp = path.with_suffix(".pt.tmp")
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def verified_private_repo(repo_id):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=True, exist_ok=True)
    if api.repo_info(repo_id, repo_type="model").private is not True:
        raise ValueError(f"Checkpoint repository must be private: {repo_id}")
    return api


def resume_training(path, config, settings, arm, seed, val_digest, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["config"] != config or checkpoint["arm"] != arm or checkpoint["seed"] != seed
            or checkpoint["val_shard_sha256"] != val_digest
            or checkpoint["training_config"]["batch_size"] != settings["batch_size"]
            or checkpoint["training_config"]["grad_accum"] != settings["grad_accum"]):
        raise ValueError("Resume requires the original config, arm, seed, batch size, grad_accum and validation shard")
    step = checkpoint["step"]
    if step >= settings["max_steps"]:
        raise ValueError(f"Resumed max_steps must exceed completed step {step}")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    # The checkpoint LR was calculated using the previous step budget.
    for group, base_lr, schedule in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
        group["lr"] = base_lr * schedule(scheduler.last_epoch)
    torch.set_rng_state(checkpoint["cpu_rng_state"])
    if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
    return step, checkpoint["best_val_nll"]


def main():
    from hashlib import sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=ARM_PRESETS, required=True)
    parser.add_argument("--max-steps", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--grad-accum", type=positive_int)
    parser.add_argument("--prefetch-workers", type=int, default=0)
    parser.add_argument("--val-shard", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--resume", nargs="?", const=True, type=Path)
    parser.add_argument("--hf-repo")
    args = parser.parse_args()
    if args.prefetch_workers < 0:
        parser.error("--prefetch-workers must be nonnegative")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    settings = training_config(config["training"], args.max_steps, args.batch_size, args.grad_accum)
    prior = ReleasePriorConfig(**config["prior"])
    device = resolve_device(args.device)
    bf16 = use_bf16(args.bf16, device)
    runtime = runtime_metadata(device, bf16, args.prefetch_workers)
    torch.random.default_generator.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
    model = model_from_config(config["model"]).to(device)
    optimizer, scheduler = optimizer_and_scheduler(model, settings)
    val = read_validation(args.val_shard, prior) if args.val_shard else None
    val_digest = sha256(args.val_shard.read_bytes()).hexdigest() if args.val_shard else None

    args.out_dir.mkdir(exist_ok=True, parents=True)
    latest = args.out_dir / "checkpoint_latest.pt"
    best = args.out_dir / "checkpoint_best.pt"
    final = args.out_dir / "checkpoint_final.pt"
    metrics = args.out_dir / "train_metrics.jsonl"
    step, best_val = 0, None
    if args.resume:
        source = latest if args.resume is True else args.resume
        step, best_val = resume_training(
            source, config, settings, args.arm, args.seed, val_digest, model, optimizer, scheduler, device,
        )
        if best_val is not None and not best.exists():
            source_best = source.with_name(best.name)
            if source_best.is_file():
                save_checkpoint(best, torch.load(source_best, map_location="cpu", weights_only=True))
            elif source.name == best.name:
                save_checkpoint(best, torch.load(source, map_location="cpu", weights_only=True))
            else:
                raise ValueError(f"Resume requires the prior best validation checkpoint: {source_best}")

    api = verified_private_repo(args.hf_repo) if args.hf_repo else None
    if args.resume and metrics.exists():
        records = [line for line in metrics.read_text(encoding="utf-8").splitlines()
                   if line and json.loads(line)["step"] <= step]
        metrics.write_text("".join(line + "\n" for line in records), encoding="utf-8")
    elif not args.resume:
        best.unlink(missing_ok=True)
        final.unlink(missing_ok=True)
        latest.unlink(missing_ok=True)
        metrics.unlink(missing_ok=True)

    batch_size, accum = settings["batch_size"], settings["grad_accum"]
    effective_batch = batch_size * accum
    max_steps = settings["max_steps"]
    remaining_batches = (max_steps - step) * accum
    with (
        metrics.open("a", encoding="utf-8") as log,
        BatchPrefetcher(
            prior, args.arm, args.seed, batch_size,
            start_episode=step * effective_batch,
            num_batches=remaining_batches,
            workers=args.prefetch_workers,
        ) as prefetcher,
    ):
        for current in range(step + 1, max_steps + 1):
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            batches = [prefetcher.next_batch() for _ in range(accum)]
            train_nll = train_step_from_batches(model, optimizer, batches, device, bf16).item()
            if not math.isfinite(train_nll):
                raise FloatingPointError(f"Nonfinite training NLL at step {current}")
            scheduler.step()
            record = {"step": current, "train_nll": train_nll, "lr": lr,
                      "train_seconds": perf_counter() - start}
            is_final = current == max_steps
            is_eval = val is not None and (current % settings["eval_every"] == 0 or is_final)
            is_best = False
            if is_eval:
                val_stats = validate_breakdown(model, val, batch_size, device, bf16)
                val_nll = val_stats["val_nll"]
                if not math.isfinite(val_nll):
                    raise FloatingPointError(f"Nonfinite validation NLL at step {current}")
                record.update(val_stats)
                is_best = best_val is None or val_nll < best_val
                if is_best:
                    best_val = val_nll
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if is_eval or is_final or current % settings["save_every"] == 0:
                state = checkpoint_state(
                    config, settings, args.arm, args.seed, current, model, optimizer, scheduler,
                    device, best_val_nll=best_val, val_shard_sha256=val_digest, runtime=runtime,
                )
                if is_best:
                    save_checkpoint(best, state)
                if is_final:
                    save_checkpoint(final, state)
                save_checkpoint(latest, state)
                print(json.dumps(record), flush=True)

    if api is not None:
        for path in (latest, best, final):
            if path.is_file():
                if api.repo_info(args.hf_repo, repo_type="model").private is not True:
                    raise ValueError("Checkpoint repository is no longer private")
                api.upload_file(repo_id=args.hf_repo, path_or_fileobj=path, path_in_repo=path.name)


if __name__ == "__main__":
    main()
