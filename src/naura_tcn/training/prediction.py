from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class MFCActionPrior:
    enabled: bool
    sensor_indices: Tensor
    action_indices: Tensor
    residual_scale: float = 0.0
    clamp_min: float | None = 0.0
    clamp_max: float | None = None
    apply_only_when_action_active: bool = False
    action_active_threshold: float = 0.005

    @property
    def has_entries(self) -> bool:
        return bool(self.enabled and self.sensor_indices.numel() and self.action_indices.numel())


def disabled_mfc_action_prior(device: torch.device) -> MFCActionPrior:
    empty = torch.empty(0, dtype=torch.long, device=device)
    return MFCActionPrior(enabled=False, sensor_indices=empty, action_indices=empty)


def build_mfc_action_prior(config: dict[str, Any], device: torch.device, target_dim: int = 148) -> MFCActionPrior:
    cfg = config.get("mfc_action_prior", {})
    if not bool(cfg.get("enabled", False)):
        return disabled_mfc_action_prior(device)
    map_path = cfg.get("map_path")
    if not map_path:
        raise ValueError("mfc_action_prior.enabled=true requires mfc_action_prior.map_path")
    with Path(map_path).open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    sensor_indices: list[int] = []
    action_indices: list[int] = []
    for item in payload.get("mappings", []):
        action_id = int(item["action_id"])
        if not 1 <= action_id <= 122:
            continue
        for sensor_id in item.get("sensor_ids", []):
            sensor_id_int = int(sensor_id)
            if 1 <= sensor_id_int <= target_dim:
                sensor_indices.append(sensor_id_int - 1)
                action_indices.append(action_id - 1)
    if not sensor_indices:
        return disabled_mfc_action_prior(device)
    return MFCActionPrior(
        enabled=True,
        sensor_indices=torch.as_tensor(sensor_indices, dtype=torch.long, device=device),
        action_indices=torch.as_tensor(action_indices, dtype=torch.long, device=device),
        residual_scale=float(cfg.get("residual_scale", 0.0)),
        clamp_min=(None if cfg.get("clamp_min", 0.0) is None else float(cfg.get("clamp_min", 0.0))),
        clamp_max=(None if cfg.get("clamp_max") is None else float(cfg.get("clamp_max"))),
        apply_only_when_action_active=bool(cfg.get("apply_only_when_action_active", False)),
        action_active_threshold=float(cfg.get("action_active_threshold", 0.005)),
    )


def current_action_state_from_window(x: Tensor, sensor_dim: int = 148, action_dim: int = 122) -> Tensor:
    return x[:, -1, sensor_dim:sensor_dim + action_dim]


def current_action_state_from_step_features(x: Tensor, sensor_dim: int = 148, action_dim: int = 122) -> Tensor:
    return x[:, sensor_dim:sensor_dim + action_dim]


def predict_sensors(logits: Tensor, action_state: Tensor | None = None, mfc_prior: MFCActionPrior | None = None) -> Tensor:
    pred = torch.sigmoid(logits)
    if mfc_prior is None or not mfc_prior.has_entries:
        return pred
    if action_state is None:
        raise ValueError("MFC action prior requires current action_state")
    baseline = action_state.index_select(dim=1, index=mfc_prior.action_indices).to(dtype=pred.dtype)
    residual = torch.tanh(logits.index_select(dim=1, index=mfc_prior.sensor_indices)) * float(mfc_prior.residual_scale)
    mfc_pred = baseline + residual
    if mfc_prior.clamp_min is not None or mfc_prior.clamp_max is not None:
        min_value = -torch.inf if mfc_prior.clamp_min is None else float(mfc_prior.clamp_min)
        max_value = torch.inf if mfc_prior.clamp_max is None else float(mfc_prior.clamp_max)
        mfc_pred = torch.clamp(mfc_pred, min=min_value, max=max_value)
    if mfc_prior.apply_only_when_action_active:
        action_active = baseline > float(mfc_prior.action_active_threshold)
        original_mfc_pred = pred.index_select(dim=1, index=mfc_prior.sensor_indices)
        mfc_pred = torch.where(action_active, mfc_pred, original_mfc_pred)
    pred = pred.clone()
    pred[:, mfc_prior.sensor_indices] = mfc_pred
    return pred
