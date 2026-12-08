"""Measure FormulationPFN training update costs and allocate a matched four-arm budget."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from formulation_pfn.bar_distribution import FullSupportBarDistribution
from formulation_pfn.model import FormulationPFNModel, FormulationPFNRegressor
from formulation_pfn.priors import ABLATION_MODES, FormulationPriorConfig, collate_episodes, generate_episode

EFFECTIVE_BATCH = 32
MICROBATCHES = (4, 8, 16, 32)
HEAD_VERSION = FullSupportBarDistribution.HEAD_VERSION


def _architecture(config: dict) -> dict:
    arch = dict(config["model"])
    if arch.pop("head_version", HEAD_VERSION) != HEAD_VERSION:
        raise ValueError(f"Expected model.head_version={HEAD_VERSION!r}")
    return arch


@torch.inference_mode()
def _device_smoke(model: FormulationPFNModel, device: torch.device) -> dict:
    prior = FormulationPriorConfig(min_features=6, max_features=6)
    small, large = [
        generate_episode(cfg=prior, base_seed=42, episode_idx=i, ctx_size=ctx, n_test=qry)
        for i, (ctx, qry) in enumerate(((8, 3), (13, 5)))
    ]
    x, yc, yq, ctx, _ = small
    regressor = FormulationPFNRegressor(model, device=device, max_features=6, query_chunk_size=2)
    regressor.fit(x[:ctx, :-2], yc)
    queries = x[ctx:, :-2]
    mean = regressor.predict(queries)
    quantiles = regressor.predict_quantiles(queries)
    uncertainty = regressor.predict_with_uncertainty(queries)
    full = regressor.predict_full(queries, y_test=yq)
    if not all(np.isfinite(arr).all() for arr in (mean, quantiles, *uncertainty, *full.values())):
        raise FloatingPointError("Regressor smoke predictions are non-finite")
    np.testing.assert_allclose(mean, full["mean"])
    np.testing.assert_allclose(quantiles, np.column_stack([full[f"q{q}"] for q in ("05", "50", "95")]))
    if full["crps"].shape != yq.shape or full["nll"].shape != yq.shape:
        raise AssertionError("Expected one CRPS and NLL per query")

    def forward(batch: dict) -> torch.Tensor:
        mask = batch["ctx_valid"]
        return model(batch["X"].to(device), batch["y_ctx"].to(device), batch["split_idx"],
                     ctx_valid=mask.to(device) if mask is not None else None)

    mixed = collate_episodes([small, large])
    if mixed["ctx_valid"] is None or mixed["qry_valid"] is None:
        raise AssertionError("Expected masks for mixed context and query lengths")
    logits = forward(mixed)
    valid = mixed["qry_valid"].to(device)
    y = mixed["y_qry"].to(device).masked_fill(~valid, float("nan"))
    criterion = model.criterion
    mixed_nll = criterion(logits, y, valid_mask=valid, reduction="none")
    mixed_crps = criterion.crps(logits, y, valid_mask=valid)
    max_diff = 0.0
    for i, episode in enumerate((small, large)):
        unpadded = forward(collate_episodes([episode]))[0]
        padded = logits[i, valid[i]]
        target = torch.from_numpy(episode[2]).to(device)
        torch.testing.assert_close(padded, unpadded, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            mixed_nll[i, valid[i]], criterion(unpadded, target, reduction="none"), rtol=1e-4, atol=1e-5,
        )
        torch.testing.assert_close(mixed_crps[i, valid[i]], criterion.crps(unpadded, target), rtol=1e-4, atol=1e-5)
        max_diff = max(max_diff, (padded - unpadded).abs().max().item())
    return {"regressor_predictions_finite": True, "mixed_padding_max_abs_logit_difference": max_diff}


def _clip_grad_norm_safe(parameters, max_norm: float) -> float:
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


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_bucket(
    model: FormulationPFNModel, run_model, optimizer: torch.optim.Optimizer,
    episodes: list, ctx_size: int, microbatch: int, device: torch.device, quick: bool, compile_model: bool,
) -> dict:
    batches = []
    for start in range(0, EFFECTIVE_BATCH, microbatch):
        batch = collate_episodes(episodes[start:start + microbatch])
        batches.append(tuple(batch[key].to(device) for key in ("X", "y_ctx", "y_qry")))

    def update() -> float:
        _synchronize(device)
        before = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for x, yc, yq in batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = run_model(x, yc, ctx_size, ctx_valid=None)
            loss = model.criterion(logits, yq, valid_mask=None)
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"Non-finite pilot loss (S={ctx_size}, microbatch={microbatch})")
            (loss / len(batches)).backward()
        _clip_grad_norm_safe(model.parameters(), 1.0)
        optimizer.step()
        _synchronize(device)
        return time.perf_counter() - before

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    first = update()
    if not quick:
        update()
    samples = [update() for _ in range(2 if quick else 5)]
    conservative = max(samples)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    return {
        "ctx_size": ctx_size, "micro_batch_size": microbatch, "status": "ok",
        "seconds_per_update": conservative, "updates_per_second": 1 / conservative,
        "episodes_per_second": EFFECTIVE_BATCH / conservative, "peak_vram_gib": peak,
        "update_seconds_samples": samples,
        "compile_overhead_seconds": max(0.0, first - np.median(samples).item()) if compile_model else None,
    }


def _benchmark(
    config: dict, device: torch.device, quick: bool, compile_model: bool,
    candidates: tuple[int, ...], stop_after_viable: bool = False,
) -> dict:
    prior_options = dict(config["prior"])
    arch = _architecture(config)
    params = FormulationPFNModel(**arch).count_parameters()
    if quick:
        arch.update(d_model=16, num_layers=1, num_heads=2, d_ff=32)
        prior_options.update(n_test=4, max_features=6, min_features=6)
    prior = FormulationPriorConfig.from_dict(prior_options)
    if prior.ctx_size_buckets is None:
        raise ValueError("The pilot requires explicit context size buckets")
    buckets, probabilities = prior.ctx_size_buckets, prior.ctx_size_probs
    episodes = {
        ctx: [generate_episode(cfg=prior, base_seed=42, episode_idx=i, ctx_size=ctx)
              for i in range(EFFECTIVE_BATCH)]
        for ctx in buckets
    }
    training = config["training"]
    timings = []
    viable = []
    for microbatch in candidates:
        model = optimizer = run_model = None
        candidate = []
        try:
            torch.manual_seed(42)
            model = FormulationPFNModel(**arch).to(device).train()
            if compile_model:
                # Start a fresh graph-specialization cache for each candidate.
                torch._dynamo.reset()
            run_model = torch.compile(model, dynamic=False) if compile_model else model
            for ctx in buckets:
                model.zero_grad(set_to_none=True)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"],
                    fused=False, foreach=False,
                )
                try:
                    row = _time_bucket(model, run_model, optimizer, episodes[ctx], ctx, microbatch, device, quick,
                                       compile_model)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                        raise
                    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
                    row = {"ctx_size": ctx, "micro_batch_size": microbatch, "status": "oom", "peak_vram_gib": peak}
                candidate.append(row)
                if row["status"] == "oom":
                    optimizer = None
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            del optimizer, run_model, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        timings.extend(candidate)
        if all(row["status"] == "ok" for row in candidate):
            weighted = sum(float(p) * row["seconds_per_update"] for p, row in zip(probabilities, candidate))
            viable.append({
                "micro_batch_size": microbatch, "grad_accum": EFFECTIVE_BATCH // microbatch,
                "seconds_per_update": weighted,
                "compile_overhead_seconds": sum(row["compile_overhead_seconds"] or 0.0 for row in candidate),
            })
            if stop_after_viable:
                break
    return {
        "config_name": config["name"], "configured_parameter_count": params, "timed_architecture": arch,
        "ctx_size_buckets": list(buckets), "ctx_size_probs": [float(p) for p in probabilities],
        "n_test": prior.n_test, "max_features": prior.max_features, "timings": timings,
        "recommendation": min(viable, key=lambda row: row["seconds_per_update"]) if viable else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--total-budget-hours", type=float, default=10.0)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "dev_4m.json")
    ap.add_argument("--flagship-config", type=Path, default=ROOT / "configs" / "full_14m_10h.json")
    ap.add_argument("--eval-reserve-minutes", type=float, default=45.0,
                    help="Estimated evaluation time before applying the 1.25 multiplier and 30-minute buffer.")
    ap.add_argument("--out", type=Path, default=Path("pilot_budget_report.json"))
    ap.add_argument("--quick", action="store_true", help="Use a small proxy model for a quick functional check.")
    ap.add_argument("--compile", action="store_true", help="Time torch.compile including first-update overhead.")
    args = ap.parse_args()

    if not math.isfinite(args.total_budget_hours) or args.total_budget_hours <= 0:
        ap.error("--total-budget-hours must be finite and positive")
    if not math.isfinite(args.eval_reserve_minutes) or args.eval_reserve_minutes < 0:
        ap.error("--eval-reserve-minutes must be finite and nonnegative")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable")
    if device.type == "cpu" and args.quick:
        torch.set_num_threads(min(2, torch.get_num_threads()))
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    flagship = json.loads(args.flagship_config.read_text(encoding="utf-8-sig"))
    torch.manual_seed(42)
    smoke = _device_smoke(FormulationPFNModel(**_architecture(config)).to(device), device)
    calibration = _benchmark(config, device, args.quick, args.compile, MICROBATCHES)
    picked = calibration["recommendation"]
    # Start the larger model with the selected dev size, then try smaller sizes on OOM.
    flagship_candidates = tuple(size for size in reversed(MICROBATCHES)
                                if picked is None or size <= picked["micro_batch_size"])
    flagship_calibration = _benchmark(flagship, device, args.quick, args.compile, flagship_candidates,
                                      stop_after_viable=True)
    flagship_pick = flagship_calibration["recommendation"]
    arm_count = len(ABLATION_MODES)
    budget_seconds = args.total_budget_hours * 3600
    eval_reserve = 1.25 * args.eval_reserve_minutes * 60 + 30 * 60
    remaining = max(0.0, budget_seconds - eval_reserve)
    t_a = picked["seconds_per_update"] if picked else None
    matched_steps = 100 * math.floor(0.9 * remaining / (100 * arm_count * t_a)) if t_a else 0
    checkpoints = [matched_steps * percent // 100 for percent in (25, 50, 75, 100)] if matched_steps else []
    matched_time = arm_count * matched_steps * t_a if matched_steps else 0.0
    matched_compile = arm_count * picked["compile_overhead_seconds"] if matched_steps else 0.0
    spare = max(0.0, remaining - matched_time - matched_compile)
    flagship_steps = flagship["training"]["num_steps"]
    flagship_time = (flagship_steps * flagship_pick["seconds_per_update"] + flagship_pick["compile_overhead_seconds"]
                     if flagship_pick else None)
    affordable = (
        max(0, math.floor((spare - flagship_pick["compile_overhead_seconds"]) / flagship_pick["seconds_per_update"]))
        if flagship_pick else 0
    )
    report = {
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "quick": args.quick, "calibration_uses_proxy_architecture": args.quick, "compile": args.compile,
        "dtype": "bf16 autocast" if device.type == "cuda" else "fp32",
        "head_version": HEAD_VERSION, "smoke": smoke, "effective_batch_size": EFFECTIVE_BATCH,
        "matched_training": calibration, "flagship_training": flagship_calibration,
        "budget": {
            "total_budget_seconds": budget_seconds, "eval_time_estimate_seconds": args.eval_reserve_minutes * 60,
            "eval_reserve_seconds": eval_reserve, "remaining_after_reserve_seconds": remaining,
            "arms": list(ABLATION_MODES), "t_a_seconds_per_update": t_a, "matched_steps_per_arm": matched_steps,
            "checkpoint_steps": checkpoints, "matched_train_seconds": matched_time,
            "matched_compile_overhead_seconds": matched_compile, "spare_seconds": spare,
            "flagship_configured_steps": flagship_steps, "flagship_estimated_seconds": flagship_time,
            "flagship_affordable_steps": affordable,
            "flagship_full_run_fits": matched_steps > 0 and flagship_time is not None and flagship_time <= spare,
        },
        "timing_scope": "Synchronized device updates on prepared batches. Episode generation and transfer excluded.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Device smoke passed on {report['device_name']}" + (" (quick proxy timings)" if args.quick else ""))
    print(f"{'Model':<16} {'Ctx':>4} {'Micro':>5} {'VRAM GiB':>9} {'Upd/s':>9} {'Ep/s':>9} {'Compile s':>10}")
    for result in (calibration, flagship_calibration):
        for row in result["timings"]:
            vram = f"{row['peak_vram_gib']:.2f}" if row["peak_vram_gib"] is not None else "-"
            label = f"{result['config_name']:<16} {row['ctx_size']:>4} {row['micro_batch_size']:>5} {vram:>9}"
            if row["status"] == "ok":
                overhead = row["compile_overhead_seconds"]
                compile_time = f"{overhead:.2f}" if overhead is not None else "-"
                print(f"{label} {row['updates_per_second']:>9.2f} {row['episodes_per_second']:>9.1f} {compile_time:>10}")
            else:
                print(f"{label} {'OOM':>9}")
    if picked:
        print(f"Matched arms: {matched_steps:,} steps each at {t_a:.4f} s/update with microbatch "
              f"{picked['micro_batch_size']} and accumulation {picked['grad_accum']}. Checkpoints {checkpoints}.")
    else:
        print("No matched-arm microbatch fit every context bucket.")
    print(f"Spare: {spare / 60:.1f} minutes. Flagship: {affordable:,} affordable steps "
          f"of {flagship_steps:,} configured. Report: {args.out}")


if __name__ == "__main__":
    main()
