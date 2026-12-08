"""Time a local training pilot and estimate a common four-arm step budget."""

import argparse
from importlib import import_module
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

TRAIN = import_module("02_train_release_pfn")

from release_pfn import ARM_PRESETS, ReleasePriorConfig, generate_release_batch

VALIDATION_EPISODES = 128


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_budget(result, out_json):
    payload = json.dumps(result, indent=2, allow_nan=False)
    if out_json:
        out_json.parent.mkdir(exist_ok=True, parents=True)
        out_json.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAIN.ROOT / "configs" / "dev_4m.json")
    parser.add_argument("--arm", choices=ARM_PRESETS, default="full")
    parser.add_argument("--pilot-steps", type=TRAIN.positive_int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=TRAIN.positive_int)
    parser.add_argument("--grad-accum", type=TRAIN.positive_int)
    parser.add_argument("--prefetch-workers", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--device", choices=TRAIN.DEVICES, default="auto")
    parser.add_argument("--hours-total", type=float, default=8.0)
    parser.add_argument("--reserve-eval-hours", type=float, default=1.2)
    parser.add_argument("--safety-factor", type=float, default=1.15)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if args.prefetch_workers < 0:
        parser.error("--prefetch-workers must be nonnegative")
    if not (math.isfinite(args.hours_total) and math.isfinite(args.reserve_eval_hours)
            and 0 <= args.reserve_eval_hours < args.hours_total):
        parser.error("Expected 0 <= reserve-eval-hours < hours-total with finite values")
    if not math.isfinite(args.safety_factor) or args.safety_factor < 1:
        parser.error("--safety-factor must be finite and at least 1")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    nominal = config["training"]
    settings = TRAIN.training_config(nominal, batch_size=args.batch_size, grad_accum=args.grad_accum)
    prior = ReleasePriorConfig(**config["prior"])
    device = TRAIN.resolve_device(args.device)
    bf16 = TRAIN.use_bf16(args.bf16, device)
    runtime = TRAIN.runtime_metadata(device, bf16, args.prefetch_workers)
    seed = 20261202
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    model = TRAIN.model_from_config(config["model"]).to(device)
    optimizer, scheduler = TRAIN.optimizer_and_scheduler(model, settings)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    timings = []
    data_timings = []
    step_compute_timings = []
    total_steps = args.warmup_steps + args.pilot_steps
    batch_size, accum = settings["batch_size"], settings["grad_accum"]
    effective_batch = batch_size * accum
    with TRAIN.BatchPrefetcher(
        prior, args.arm, seed, batch_size,
        start_episode=0, num_batches=total_steps * accum,
        workers=args.prefetch_workers,
    ) as prefetcher:
        for step in range(total_steps):
            synchronize(device)
            start = perf_counter()
            batches = [prefetcher.next_batch() for _ in range(accum)]
            data_done = perf_counter()
            loss = TRAIN.train_step_from_batches(model, optimizer, batches, device, bf16)
            scheduler.step()
            synchronize(device)
            end = perf_counter()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"Nonfinite pilot NLL at step {step + 1}")
            if step >= args.warmup_steps:
                timings.append(end - start)
                data_timings.append(data_done - start)
                step_compute_timings.append(end - data_done)

    val_batch = generate_release_batch(prior, args.arm, 99991, 0, settings["batch_size"])
    synchronize(device)
    start = perf_counter()
    TRAIN.validate(model, val_batch, settings["batch_size"], device, bf16)
    synchronize(device)
    val_seconds = (perf_counter() - start) * math.ceil(VALIDATION_EPISODES / settings["batch_size"])

    checkpoint_dir = args.out_json.parent if args.out_json else TRAIN.ROOT
    checkpoint_dir.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=checkpoint_dir, prefix=".release-pfn-pilot-") as temporary:
        synchronize(device)
        start = perf_counter()
        state = TRAIN.checkpoint_state(
            config, settings, args.arm, seed, total_steps, model, optimizer, scheduler, device,
            runtime=runtime,
        )
        TRAIN.save_checkpoint(Path(temporary) / "checkpoint.pt", state)
        checkpoint_seconds = perf_counter() - start

    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    conservative = max(timings) * args.safety_factor
    available = (args.hours_total - args.reserve_eval_hours) * 3600
    optimistic_steps = math.floor(available / (len(ARM_PRESETS) * conservative))
    optimistic_schedule = TRAIN.training_config(nominal, max(1, optimistic_steps))
    # Allow a final validation and final checkpoint, periodic latest checkpoints,
    # and a best checkpoint at each validation if the NLL keeps improving.
    eval_count = math.ceil(optimistic_steps / optimistic_schedule["eval_every"])
    save_count = optimistic_steps // optimistic_schedule["save_every"]
    overhead = len(ARM_PRESETS) * args.safety_factor * (
        eval_count * (val_seconds + 2 * checkpoint_seconds) + (save_count + 1) * checkpoint_seconds
    )
    recommended = max(0, math.floor((available - overhead) / (len(ARM_PRESETS) * conservative)))
    schedule = TRAIN.training_config(nominal, recommended) if recommended else None
    write_budget({
        "device": str(device), "bf16": bf16, "arm": args.arm, "n_arms": len(ARM_PRESETS),
        "pilot_steps": args.pilot_steps, "pilot_warmup_steps": args.warmup_steps,
        "batch_size": settings["batch_size"], "grad_accum": accum,
        "effective_batch_size": effective_batch, "prefetch_workers": args.prefetch_workers,
        "max_ctx_len": prior.max_ctx_len, "max_qry_len": prior.pts_target_total_max,
        "seconds_per_step": timings, "median_sec_per_step": float(np.median(timings)),
        "median_data_wait_sec": float(np.median(data_timings)),
        "median_compute_sec": float(np.median(step_compute_timings)),
        "conservative_sec_per_step": conservative,
        "validation_episodes": VALIDATION_EPISODES, "estimated_validation_sec": val_seconds,
        "measured_checkpoint_sec": checkpoint_seconds, "estimated_overhead_sec": overhead,
        "peak_memory_bytes": peak_bytes, "peak_reserved_bytes": peak_reserved,
        "runtime_metadata": runtime,
        "hours_total": args.hours_total,
        "reserve_eval_hours": args.reserve_eval_hours, "safety_factor": args.safety_factor,
        "available_seconds": available, "recommended_max_steps": recommended,
        "recommended_warmup_steps": schedule["warmup_steps"] if schedule else 0,
        "recommended_eval_every": schedule["eval_every"] if schedule else None,
    }, args.out_json)


if __name__ == "__main__":
    main()
