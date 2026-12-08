"""Pretrain FormulationPFN on paired online episodes or prepared shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from formulation_pfn.bar_distribution import FullSupportBarDistribution
from formulation_pfn.model import FormulationPFNModel
from formulation_pfn.priors import (
    ABLATION_MODES, BatchSharedOnlinePriorIterable, FormulationPriorConfig,
    ShardPriorDataset, collate_episodes,
)

HEAD_VERSION = FullSupportBarDistribution.HEAD_VERSION


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, write) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        write(tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if total_steps == 1:
        return max_lr
    decay_intervals = total_steps - warmup_steps - 1
    progress = (step - warmup_steps) / decay_intervals if decay_intervals else 1.0
    return max_lr * (0.05 + 0.95 * (1.0 + math.cos(math.pi * progress)) / 2)


def _open_shards(path: Path, expected_ablation: str | None = None) -> tuple[ShardPriorDataset, str]:
    manifest_path = path / "manifest.json"
    if expected_ablation is not None and not manifest_path.exists():
        # Older training shards have the same array layout but no manifest.
        dataset = ShardPriorDataset(path)
        digest = hashlib.sha256()
        for file in dataset.files:
            digest.update(file.name.encode() + b"\0" + bytes.fromhex(_file_digest(file)))
        return dataset, digest.hexdigest()
    raw_manifest = manifest_path.read_bytes()
    dataset = ShardPriorDataset(path, expected_ablation=expected_ablation)
    manifest = dataset.manifest
    files = [file.name for file in dataset.files]
    if manifest is None or manifest.get("head_version") != HEAD_VERSION:
        raise ValueError(f"{manifest_path} requires head_version={HEAD_VERSION!r}")
    if manifest.get("shard_files") != files:
        raise ValueError(f"{manifest_path} shard_files do not match the shard directory")
    if not len(dataset) or manifest.get("num_episodes") != len(dataset):
        raise ValueError(f"{manifest_path} num_episodes does not match the shards")
    shard_size = manifest.get("shard_size")
    if (type(shard_size) is not int or shard_size < 1
            or (len(dataset) + shard_size - 1) // shard_size != len(files)):
        raise ValueError(f"{manifest_path} has an invalid shard_size")
    config = manifest.get("config")
    if not isinstance(config, dict) or manifest.get("config_hash") != _config_hash(config):
        raise ValueError(f"{manifest_path} has an invalid config or config_hash")
    if expected_ablation is None and "shard_sha256" in manifest:
        if manifest["shard_sha256"] != {file.name: _file_digest(file) for file in dataset.files}:
            raise ValueError(f"{manifest_path} has a validation shard checksum mismatch")
    if manifest_path.read_bytes() != raw_manifest:
        raise ValueError(f"{manifest_path} changed while opening the dataset")
    return dataset, hashlib.sha256(raw_manifest).hexdigest()


def _shard_batches(size: int, batch_size: int, start_batch: int, stop_batch: int):
    # Keep adjacent episodes together so the dataset's one-shard cache is effective.
    for batch_idx in range(start_batch, stop_batch):
        first = batch_idx * batch_size
        yield [(first + i) % size for i in range(batch_size)]


def _clip_grad_norm_safe(parameters, max_norm: float) -> float:
    """GPU-native L2 gradient clipping avoiding PyTorch 2.11+cu128 linalg.vector_norm aborts."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = torch.zeros((), device=grads[0].device, dtype=torch.float32)
    for g in grads:
        total_sq = total_sq + g.detach().float().square().sum()
    total_norm = float(total_sq.sqrt().item())
    if not math.isfinite(total_norm):
        raise FloatingPointError(f"Non-finite gradient norm: {total_norm}")
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.detach().mul_(scale)
    return total_norm


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


class _TimeLimitReached(Exception):
    pass


@torch.no_grad()
def evaluate_validation(
    model: FormulationPFNModel, val_loader: DataLoader, device: torch.device,
    deadline: float = math.inf,
) -> dict[str, float]:
    model.eval()
    criterion: FullSupportBarDistribution = model.criterion
    names = ("val_nll", "val_mae", "val_cov90", "val_winkler90", "val_crps")
    sums = torch.zeros(len(names) + 1, dtype=torch.float64, device=device)
    try:
        for batch in val_loader:
            if time.monotonic() >= deadline:
                raise _TimeLimitReached
            batch = _move_batch(batch, device)
            y, valid = batch["y_qry"].float(), batch["qry_valid"]
            logits = model(batch["X"], batch["y_ctx"], batch["split_idx"], ctx_valid=batch["ctx_valid"]).float()
            nll = criterion(logits, y, valid_mask=valid, reduction="none")
            crps = criterion.crps(logits, y, valid_mask=valid)
            if valid is not None:
                logits, y, nll, crps = logits[valid], y[valid], nll[valid], crps[valid]
            mean = criterion.mean(logits)
            lo, hi = criterion.quantiles(logits, (0.05, 0.95)).unbind(dim=-1)
            coverage = (y >= lo) & (y <= hi)
            winkler = hi - lo + 20 * ((lo - y).clamp_min(0) + (y - hi).clamp_min(0))
            sums[:-1] += torch.stack([x.sum(dtype=torch.float64) for x in (
                nll, (y - mean).abs(), coverage, winkler, crps,
            )])
            sums[-1] += y.numel()
            # Keep device work from queuing past the deadline during a timed run.
            if deadline != math.inf and device.type == "cuda":
                torch.cuda.synchronize(device)
    finally:
        model.train()
    scores = (sums[:-1] / sums[-1]).tolist()
    if not all(map(math.isfinite, scores)):
        raise FloatingPointError("Validation returned non-finite metrics")
    return dict(zip(names, scores))


def _check_checkpoint(state: dict, args: argparse.Namespace, cfg: dict, stream: dict) -> None:
    expected = {
        "ablation": args.ablation, "head_version": HEAD_VERSION, "seed": args.seed,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"Checkpoint {key} does not match this run")
    saved_cfg = state.get("config", {})
    if saved_cfg.get("model") != cfg["model"]:
        raise ValueError("Checkpoint model architecture does not match this run")
    if state.get("config_hash") != _config_hash(saved_cfg):
        raise ValueError("Checkpoint config_hash does not match its config")
    saved_stream = state.get("stream")
    if saved_cfg.get("prior") != cfg["prior"]:
        raise ValueError("Checkpoint prior, data provenance or batch geometry does not match this run")
    if saved_stream != stream:
        if (
            getattr(args, "allow_microbatch_change", False)
            and isinstance(saved_stream, dict)
            and saved_stream.get("online") == stream.get("online")
            and saved_stream.get("shard_dir_digest") == stream.get("shard_dir_digest")
            and saved_stream.get("val_shard_dir_digest") == stream.get("val_shard_dir_digest")
            and saved_stream.get("micro_batch_size", 0) * saved_stream.get("grad_accum", 0)
            == stream.get("micro_batch_size", 0) * stream.get("grad_accum", 0)
        ):
            print(
                f"Allowing micro-batch geometry change on resume: "
                f"{saved_stream['micro_batch_size']}x{saved_stream['grad_accum']} -> "
                f"{stream['micro_batch_size']}x{stream['grad_accum']} "
                f"(same effective batch {stream['micro_batch_size'] * stream['grad_accum']})",
                flush=True,
            )
        else:
            raise ValueError("Checkpoint prior, data provenance or batch geometry does not match this run")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrain FormulationPFN on synthetic formulation priors.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ablation", default="full", choices=ABLATION_MODES)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--online", action="store_true", help="Stream paired episodes on the fly.")
    source.add_argument("--shard-dir", type=Path, help="Pre-generated training shards.")
    ap.add_argument("--val-shard-dir", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--micro-batch-size", type=int)
    ap.add_argument("--wall-clock-limit-minutes", type=float)
    ap.add_argument("--save-steps", default="", help="Comma-separated optimizer steps to checkpoint.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--allow-microbatch-change",
        action="store_true",
        help="Allow resuming with a different (micro_batch_size, grad_accum) if effective batch size and prior/val digests match.",
    )
    args = ap.parse_args()

    started = time.monotonic()
    latest_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"
    if args.resume and not latest_path.is_file():
        raise FileNotFoundError(f"--resume requires {latest_path}")
    if not 0 <= args.seed < 2**64 or args.num_workers < 0:
        ap.error("Seed must be in [0, 2**64) and worker count must be nonnegative")
    limit = args.wall_clock_limit_minutes
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        ap.error("--wall-clock-limit-minutes must be finite and positive")
    deadline = started + 60 * limit if limit is not None else math.inf

    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    arch = dict(cfg["model"])
    if arch.pop("head_version", HEAD_VERSION) != HEAD_VERSION:
        raise ValueError(f"Expected model.head_version={HEAD_VERSION!r}")
    config_hash = _config_hash(cfg)
    training = cfg["training"]
    effective_batch = training["batch_size"] * training.get("grad_accum", 1)
    bs = args.micro_batch_size if args.micro_batch_size is not None else training["batch_size"]
    if bs < 1 or effective_batch < 1 or effective_batch % bs:
        ap.error(f"Microbatch size must be a positive divisor of effective batch size {effective_batch}")
    grad_accum = effective_batch // bs
    total_steps = args.max_steps if args.max_steps is not None else training["num_steps"]
    eval_every, save_every = training["eval_every"], training["save_every"]
    if min(total_steps, eval_every, save_every) < 1:
        ap.error("Step count, evaluation interval and save interval must be positive")
    try:
        save_steps = {int(value) for value in args.save_steps.split(",")} if args.save_steps else set()
    except ValueError:
        ap.error("--save-steps must be a comma-separated list of integers")
    if any(not 1 <= step <= total_steps for step in save_steps):
        ap.error("--save-steps values must be within the run's step count")
    warmup = training["warmup_steps"] if args.max_steps is None else max(1, round(0.05 * total_steps))
    warmup = min(warmup, total_steps - 1)

    train_ds = val_loader = None
    shard_digest = val_shard_digest = None
    if args.val_shard_dir is not None:
        val_ds, val_shard_digest = _open_shards(args.val_shard_dir)
        val_loader = DataLoader(val_ds, batch_size=bs, collate_fn=collate_episodes,
                                generator=torch.Generator().manual_seed(args.seed))
    if args.shard_dir is not None:
        train_ds, shard_digest = _open_shards(args.shard_dir, expected_ablation=args.ablation)
    stream = {
        "online": args.online, "micro_batch_size": bs, "grad_accum": grad_accum,
        "shard_dir_digest": shard_digest, "val_shard_dir_digest": val_shard_digest,
    }

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = args.bf16 and device.type == "cuda"
    model = FormulationPFNModel(**arch).to(device)
    max_lr = training["lr"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=max_lr, weight_decay=training["weight_decay"],
        fused=False, foreach=False,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start_step, episodes_seen = 0, 0
    prior_elapsed, best_val_nll = 0.0, math.inf
    if args.resume:
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        _check_checkpoint(state, args, cfg, stream)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        if not 0 <= start_step <= total_steps:
            raise ValueError(f"Checkpoint step {start_step} is outside this run's step count {total_steps}")
        episodes_seen = state.get("episodes_seen", start_step * effective_batch)
        prior_elapsed = state.get("elapsed_seconds", 0.0)
        best_val_nll = state["best_val_nll"]
        if best_path.exists():
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            _check_checkpoint(best, args, cfg, stream)
            best_val_nll = min(best_val_nll, best["best_val_nll"])
            del best
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device)
        del state
        print(f"Resumed from step {start_step}", flush=True)

    print(f"FormulationPFN ({args.ablation}) params: {model.count_parameters():,} on {device} "
          f"| effective batch {effective_batch} ({bs} x {grad_accum})", flush=True)
    run_model = torch.compile(model, dynamic=False) if args.compile and device.type == "cuda" else model
    loader_options = {
        "num_workers": args.num_workers, "pin_memory": device.type == "cuda",
        "generator": torch.Generator().manual_seed(args.seed),
    }
    if args.num_workers > 0:
        loader_options["multiprocessing_context"] = "spawn"
        loader_options["persistent_workers"] = True
    first_batch, stop_batch = start_step * grad_accum, total_steps * grad_accum
    if args.online:
        prior = FormulationPriorConfig.from_dict(cfg["prior"], ablation=args.ablation)
        # Flatten (optimizer step, microbatch) to a worker-independent batch index.
        online_ds = BatchSharedOnlinePriorIterable(
            prior, bs, base_seed=args.seed, start_batch_idx=first_batch, steps_limit=stop_batch - first_batch,
        )
        loader = DataLoader(online_ds, batch_size=None, **loader_options)
    else:
        loader = DataLoader(train_ds, batch_sampler=_shard_batches(len(train_ds), bs, first_batch, stop_batch),
                            collate_fn=collate_episodes, **loader_options)

    step = start_step
    save_seconds = 0.0

    def save_checkpoint(path: Path) -> None:
        nonlocal save_seconds
        before = time.monotonic()
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "ablation": args.ablation, "config": cfg, "config_hash": config_hash,
            "head_version": HEAD_VERSION, "seed": args.seed, "step": step,
            "best_val_nll": best_val_nll, "stream": stream, "total_steps": total_steps,
            "elapsed_seconds": prior_elapsed + time.monotonic() - started, "episodes_seen": episodes_seen,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        _atomic_write(path, lambda tmp: torch.save(state, tmp))
        save_seconds = max(save_seconds, time.monotonic() - before)

    def work_deadline() -> float:
        return deadline - max(2.0, 3 * save_seconds)

    if limit is not None:
        save_checkpoint(latest_path)
    log_path = args.out_dir / "train_log.jsonl"
    running_nll = deque(maxlen=100)
    last_log, last_episodes = time.monotonic(), episodes_seen
    update_seconds = 0.0
    data_iter = None
    step_rng = None
    try:
        for next_step in range(start_step + 1, total_steps + 1):
            before = time.monotonic()
            if before + 1.25 * update_seconds >= work_deadline():
                raise _TimeLimitReached
            if data_iter is None:
                data_iter = iter(loader)
            lr = _cosine_lr(next_step - 1, total_steps, warmup, max_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            if limit is not None:
                step_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            step_nll = 0.0
            for microbatch in range(grad_accum):
                batch = _move_batch(next(data_iter), device)
                if time.monotonic() >= work_deadline():
                    raise _TimeLimitReached
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = run_model(batch["X"], batch["y_ctx"], batch["split_idx"], ctx_valid=batch["ctx_valid"])
                loss = model.criterion(logits, batch["y_qry"], valid_mask=batch["qry_valid"])
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"Non-finite loss at step {next_step}, microbatch {microbatch + 1}")
                (loss / grad_accum).backward()
                step_nll += loss_value / grad_accum
            _clip_grad_norm_safe(model.parameters(), 1.0)
            optimizer.step()
            step_rng = None
            step = next_step
            episodes_seen += effective_batch
            running_nll.append(step_nll)
            update_seconds = max(update_seconds, time.monotonic() - before)
            if step % 100 == 0 or step == total_steps:
                now = time.monotonic()
                rate = (episodes_seen - last_episodes) / max(now - last_log, 1e-6)
                print(f"[step {step:6d}/{total_steps}] lr={lr:.2e} | "
                      f"nll={sum(running_nll) / len(running_nll):.4f} | {rate:.1f} eps/s", flush=True)
                last_log, last_episodes = now, episodes_seen
            try:
                if step % eval_every == 0 or step == total_steps:
                    record = {
                        "step": step, "train_nll": sum(running_nll) / len(running_nll),
                        "elapsed_sec": prior_elapsed + time.monotonic() - started,
                    }
                    if val_loader is not None:
                        metrics = evaluate_validation(model, val_loader, device, work_deadline())
                        record.update(metrics)
                        print(f"  [VAL step {step}] " + " | ".join(
                            f"{key}={value:.4f}" for key, value in metrics.items()
                        ), flush=True)
                        if metrics["val_nll"] < best_val_nll:
                            best_val_nll = metrics["val_nll"]
                            save_checkpoint(best_path)
                    elif not math.isfinite(best_val_nll):
                        save_checkpoint(best_path)
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(record, allow_nan=False) + "\n")
            finally:
                if step in save_steps:
                    save_checkpoint(args.out_dir / f"step_{step}.pt")
            if step % save_every == 0:
                save_checkpoint(latest_path)
    except _TimeLimitReached:
        if step_rng is not None:
            torch.set_rng_state(step_rng[0])
            if step_rng[1] is not None:
                torch.cuda.set_rng_state(step_rng[1], device)
        print(f"Wall-clock limit approaching at step {step}. Saving and exiting.", flush=True)

    save_checkpoint(latest_path)
    provenance = {
        "seed": args.seed, "ablation": args.ablation, "config_hash": config_hash,
        "head_version": HEAD_VERSION, "synthetic_only": True, "total_steps": step,
        "planned_steps": total_steps, "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None,
        "elapsed_seconds": prior_elapsed + time.monotonic() - started, "episodes_seen": episodes_seen,
        "shard_dir_digest": shard_digest, "val_shard_dir_digest": val_shard_digest,
    }
    _atomic_write(args.out_dir / "train_provenance.json", lambda tmp: tmp.write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    ))


if __name__ == "__main__":
    main()
