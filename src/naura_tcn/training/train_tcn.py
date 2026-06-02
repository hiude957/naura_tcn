from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import optim
from torch.amp import GradScaler, autocast
from tqdm import trange

from naura_tcn.evaluation.rollout import rollout_split
from naura_tcn.models.tcn import GatedTCN, TCNConfig
from naura_tcn.training.logging import dump_jsonl, dump_loss_log, reset_training_logs
from naura_tcn.training.losses import SensorLossConfig, build_channel_weights, sensor_loss
from naura_tcn.training.prediction import build_mfc_action_prior, current_action_state_from_window
from naura_tcn.training.windows import WindowBatchSampler, infer_channel_metadata


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loss_config(config: dict[str, Any], metadata: dict[str, list[int]], device: torch.device) -> SensorLossConfig:
    target_dim = int(config["model"].get("target_dim", 148))
    loss_cfg = config["loss"]
    excluded_ids = set(int(sensor_id) for sensor_id in config.get("exclude_sensor_ids", loss_cfg.get("exclude_sensor_ids", [])))
    excluded_idx = {sensor_id - 1 for sensor_id in excluded_ids if 1 <= sensor_id <= target_dim}
    binary_ids = list(loss_cfg.get("binary_sensor_ids", []))
    if loss_cfg.get("infer_binary_sensors", True):
        binary_ids = sorted(set(binary_ids) | set(metadata["binary_sensor_ids"]))
    binary_idx = tuple(
        sensor_id - 1
        for sensor_id in binary_ids
        if 1 <= sensor_id <= target_dim and sensor_id - 1 not in excluded_idx
    )
    binary_idx_set = set(binary_idx)
    continuous_idx = tuple(idx for idx in range(target_dim) if idx not in binary_idx_set and idx not in excluded_idx)
    sparse_ids = metadata["sparse_sensor_ids"] if loss_cfg.get("use_sparse_channel_weights", True) else []
    channel_weights = build_channel_weights(
        target_dim=target_dim,
        mfc_sensor_ids=list(loss_cfg.get("mfc_sensor_ids", [])),
        sparse_sensor_ids=sparse_ids,
        mfc_weight=float(loss_cfg.get("mfc_weight", 1.0)),
        sparse_weight=float(loss_cfg.get("sparse_weight", 1.0)),
        device=device,
    )
    source_weights = config["data"]["source_weights"]
    mfc_prior = build_mfc_action_prior(config, device, target_dim=target_dim)
    active_cfg = loss_cfg.get("active_balanced_mfc", {})
    return SensorLossConfig(
        binary_indices=binary_idx,
        continuous_indices=continuous_idx,
        channel_weights=channel_weights,
        source_weight_livedata=float(source_weights.get("1", 0.1)),
        source_weight_apc=float(source_weights.get("2", 1.0)),
        pair_consistency_weight=float(loss_cfg.get("pair_consistency_weight", 0.0)),
        mfc_action_prior=mfc_prior,
        active_balanced_mfc=bool(active_cfg.get("enabled", False)),
        active_threshold=float(active_cfg.get("active_threshold", 0.005)),
        active_weight=float(active_cfg.get("active_weight", 0.5)),
        inactive_weight=float(active_cfg.get("inactive_weight", 0.5)),
        underprediction_weight=float(active_cfg.get("underprediction_weight", 0.0)),
    )


@torch.no_grad()
def validate_one_step(model: GatedTCN, sampler: WindowBatchSampler, loss_config: SensorLossConfig, config: dict[str, Any], device: torch.device) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    maes: list[float] = []
    bces: list[float] = []
    pairs: list[float] = []
    mfc_actives: list[float] = []
    mfc_inactives: list[float] = []
    mfc_unders: list[float] = []
    mfc_amp_ratios: list[float] = []
    mfc_rel_oks: list[float] = []
    batch_size = int(config["train"].get("validation_batch_size", config["train"]["batch_size"]))
    for _ in range(int(config["train"]["validation_batches"])):
        batch = sampler.sample_batch(batch_size, device)
        logits = model(batch.x)
        action_state = current_action_state_from_window(batch.x)
        out = sensor_loss(logits, batch.target, batch.source, loss_config, action_state=action_state)
        losses.append(float(out.loss.detach().cpu()))
        maes.append(float(out.mae_loss.cpu()))
        bces.append(float(out.bce_loss.cpu()))
        pairs.append(float(out.pair_loss.cpu()))
        mfc_actives.append(float(out.mfc_active_loss.cpu()))
        mfc_inactives.append(float(out.mfc_inactive_loss.cpu()))
        mfc_unders.append(float(out.mfc_under_loss.cpu()))
        mfc_amp_ratios.append(float(out.mfc_active_amp_ratio.cpu()))
        mfc_rel_oks.append(float(out.mfc_active_rel_ok.cpu()))
    model.train()
    return {
        "val_loss": float(np.mean(losses)),
        "val_mae": float(np.mean(maes)),
        "val_bce": float(np.mean(bces)),
        "val_pair": float(np.mean(pairs)),
        "val_mfc_active": float(np.mean(mfc_actives)),
        "val_mfc_inactive": float(np.mean(mfc_inactives)),
        "val_mfc_under": float(np.mean(mfc_unders)),
        "val_mfc_amp_ratio": float(np.mean(mfc_amp_ratios)),
        "val_mfc_rel_ok": float(np.mean(mfc_rel_oks)),
    }


def save_checkpoint(path: Path, model: GatedTCN, optimizer: optim.Optimizer, scaler: GradScaler, step: int, config: dict[str, Any], metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        path,
    )


def train(config: dict[str, Any]) -> dict[str, Any]:
    set_seed(int(config["seed"]))
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    run_id = config.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_tcn")
    run_dir = Path(config.get("output_root", "runs")) / run_id
    log_dir = Path(config.get("log_root", "logs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    reset_training_logs(log_dir)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    with (run_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(config, fp, ensure_ascii=False, indent=2, sort_keys=True)
    with (log_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(config, fp, ensure_ascii=False, indent=2, sort_keys=True)

    train_sampler = WindowBatchSampler(config, "train")
    val_sampler = WindowBatchSampler(config, "val")
    metadata = infer_channel_metadata(Path(config["cache_root"]), "train", float(config["loss"].get("sparse_nonzero_threshold", 0.05)))
    loss_config = make_loss_config(config, metadata, device)
    model_cfg = config["model"]
    model = GatedTCN(
        TCNConfig(
            input_dim=train_sampler.input_dim,
            target_dim=int(model_cfg.get("target_dim", 148)),
            channels=int(model_cfg["channels"]),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dilations=tuple(int(x) for x in model_cfg["dilations"]),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=float(config["train"]["learning_rate"]), weight_decay=float(config["train"].get("weight_decay", 0.0)))
    amp_enabled = bool(config["train"].get("amp", True)) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)
    init_checkpoint_record: dict[str, Any] | None = None
    init_checkpoint = config["train"].get("init_checkpoint") or config.get("init_checkpoint")
    if init_checkpoint:
        ckpt_path = Path(str(init_checkpoint))
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if bool(config["train"].get("resume_optimizer", False)):
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            for group in optimizer.param_groups:
                group["lr"] = float(config["train"]["learning_rate"])
        init_checkpoint_record = {
            "path": str(ckpt_path),
            "checkpoint_step": int(ckpt.get("step", 0)),
            "resume_optimizer": bool(config["train"].get("resume_optimizer", False)),
        }
    max_steps = int(config["train"]["max_steps"])
    batch_size = int(config["train"]["batch_size"])
    best_val = float("inf")
    best_ckpt_path = run_dir / "checkpoints" / "best.pt"
    last_ckpt_path = run_dir / "checkpoints" / "last.pt"
    early_patience = config["train"].get("early_stopping_patience")
    early_min_delta = float(config["train"].get("early_stopping_min_delta", 0.0))
    no_improve_count = 0
    completed_step = 0
    last_metrics: dict[str, Any] = {}
    last_log_step = 0
    last_log_time = time.perf_counter()

    summary = {
        "event": "start",
        "run_id": run_id,
        "device": str(device),
        "train_summary": train_sampler.summary(),
        "val_summary": val_sampler.summary(),
        "metadata": metadata,
        "binary_indices_0_based": list(loss_config.binary_indices),
        "continuous_count": len(loss_config.continuous_indices),
        "mfc_action_prior_enabled": bool(loss_config.mfc_action_prior and loss_config.mfc_action_prior.has_entries),
        "mfc_action_prior_entries": int(loss_config.mfc_action_prior.sensor_indices.numel() if loss_config.mfc_action_prior else 0),
        "active_balanced_mfc": bool(loss_config.active_balanced_mfc),
        "init_checkpoint": init_checkpoint_record,
    }
    dump_jsonl(metrics_path, summary)
    dump_jsonl(log_dir / "run_summary.jsonl", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))

    model.train()
    pbar = trange(1, max_steps + 1, desc=run_id)
    for step in pbar:
        completed_step = step
        batch = train_sampler.sample_batch(batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(batch.x)
            action_state = current_action_state_from_window(batch.x)
            out = sensor_loss(logits, batch.target, batch.source, loss_config, action_state=action_state)
        scaler.scale(out.loss).backward()
        if float(config["train"].get("grad_clip_norm", 0.0)) > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"]["grad_clip_norm"]))
        scaler.step(optimizer)
        scaler.update()

        if step % int(config["train"].get("log_every", 20)) == 0:
            now = time.perf_counter()
            log_elapsed = max(now - last_log_time, 1e-9)
            log_steps = max(step - last_log_step, 1)
            last_metrics = {
                "event": "train",
                "step": step,
                "train_loss": float(out.loss.detach().cpu()),
                "train_mae": float(out.mae_loss.cpu()),
                "train_bce": float(out.bce_loss.cpu()),
                "train_pair": float(out.pair_loss.cpu()),
                "train_mfc_active": float(out.mfc_active_loss.cpu()),
                "train_mfc_inactive": float(out.mfc_inactive_loss.cpu()),
                "train_mfc_under": float(out.mfc_under_loss.cpu()),
                "train_mfc_amp_ratio": float(out.mfc_active_amp_ratio.cpu()),
                "train_mfc_rel_ok": float(out.mfc_active_rel_ok.cpu()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "step_seconds": float(log_elapsed / log_steps),
                "samples_per_sec": float(log_steps * batch_size / log_elapsed),
            }
            dump_jsonl(metrics_path, last_metrics)
            dump_loss_log(log_dir, last_metrics)
            last_log_step = step
            last_log_time = now
            pbar.set_postfix(loss=f"{last_metrics['train_loss']:.5f}", sps=f"{last_metrics['samples_per_sec']:.0f}")

        if step % int(config["train"].get("validate_every", 250)) == 0 or step == max_steps:
            val_metrics = validate_one_step(model, val_sampler, loss_config, config, device)
            last_metrics = {"event": "val", "step": step, **val_metrics}
            dump_jsonl(metrics_path, last_metrics)
            dump_loss_log(log_dir, {**last_metrics, "best_val_loss": min(best_val, val_metrics["val_loss"])})
            print(json.dumps(last_metrics, ensure_ascii=False, sort_keys=True))
            if val_metrics["val_loss"] < best_val - early_min_delta:
                best_val = val_metrics["val_loss"]
                no_improve_count = 0
                save_checkpoint(best_ckpt_path, model, optimizer, scaler, step, config, last_metrics)
            else:
                no_improve_count += 1
            if early_patience is not None and no_improve_count >= int(early_patience):
                stop_record = {
                    "event": "early_stop",
                    "step": step,
                    "best_val_loss": best_val,
                    "no_improve_count": no_improve_count,
                }
                dump_jsonl(metrics_path, stop_record)
                dump_loss_log(log_dir, stop_record)
                print(json.dumps(stop_record, ensure_ascii=False, sort_keys=True))
                break

        if step % int(config["train"].get("checkpoint_every", 500)) == 0 or step == max_steps:
            save_checkpoint(last_ckpt_path, model, optimizer, scaler, step, config, last_metrics)

    save_checkpoint(last_ckpt_path, model, optimizer, scaler, completed_step, config, last_metrics)

    rollout_result = None
    rollout_cfg = config.get("rollout_eval", {})
    if bool(rollout_cfg.get("enabled", False)):
        if bool(rollout_cfg.get("use_best_checkpoint", True)) and best_ckpt_path.exists():
            ckpt = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
        rollout_result = rollout_split(model, config, device)
        rollout_record = {"event": "rollout", "step": completed_step, **rollout_result}
        dump_jsonl(metrics_path, rollout_record)
        dump_loss_log(log_dir, rollout_record)
        print(json.dumps({"event": "rollout", **rollout_result}, ensure_ascii=False, sort_keys=True))

    final = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "log_dir": str(log_dir),
        "best_val_loss": best_val,
        "completed_step": completed_step,
        "last_metrics": last_metrics,
        "rollout": rollout_result,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(final, fp, ensure_ascii=False, indent=2, sort_keys=True)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline gated TCN for NAURA sensor rollout.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-steps", default=None, type=int)
    parser.add_argument("--rollout-max-steps", default=None, type=int)
    parser.add_argument("--validation-batches", default=None, type=int)
    parser.add_argument("--init-checkpoint", default=None, type=Path)
    parser.add_argument("--resume-optimizer", action="store_true")
    parser.add_argument("--disable-rollout", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.run_id:
        config["run_id"] = args.run_id
    if args.max_steps is not None:
        config["train"]["max_steps"] = int(args.max_steps)
    if args.rollout_max_steps is not None:
        config.setdefault("rollout_eval", {})["max_steps_per_segment"] = int(args.rollout_max_steps)
    if args.validation_batches is not None:
        config["train"]["validation_batches"] = int(args.validation_batches)
    if args.init_checkpoint is not None:
        config["train"]["init_checkpoint"] = str(args.init_checkpoint)
    if args.resume_optimizer:
        config["train"]["resume_optimizer"] = True
    if args.disable_rollout:
        config.setdefault("rollout_eval", {})["enabled"] = False
    result = train(config)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
