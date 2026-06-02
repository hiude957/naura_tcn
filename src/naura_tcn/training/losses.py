from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from naura_tcn.training.prediction import MFCActionPrior, predict_sensors


@dataclass(frozen=True)
class SensorLossConfig:
    binary_indices: tuple[int, ...]
    continuous_indices: tuple[int, ...]
    channel_weights: Tensor
    source_weight_livedata: float = 0.1
    source_weight_apc: float = 1.0
    pair_consistency_weight: float = 0.0
    mfc_action_prior: MFCActionPrior | None = None
    active_balanced_mfc: bool = False
    active_threshold: float = 0.005
    active_weight: float = 0.5
    inactive_weight: float = 0.5
    underprediction_weight: float = 0.0


@dataclass(frozen=True)
class LossOutput:
    loss: Tensor
    mae_loss: Tensor
    bce_loss: Tensor
    pair_loss: Tensor
    mfc_active_loss: Tensor
    mfc_inactive_loss: Tensor
    mfc_under_loss: Tensor
    mfc_active_amp_ratio: Tensor
    mfc_active_rel_ok: Tensor


def build_channel_weights(
    target_dim: int,
    mfc_sensor_ids: list[int],
    sparse_sensor_ids: list[int],
    mfc_weight: float,
    sparse_weight: float,
    device: torch.device,
) -> Tensor:
    weights = torch.ones(target_dim, dtype=torch.float32, device=device)
    for sensor_id in mfc_sensor_ids:
        if 1 <= sensor_id <= target_dim:
            weights[sensor_id - 1] = max(weights[sensor_id - 1], float(mfc_weight))
    for sensor_id in sparse_sensor_ids:
        if 1 <= sensor_id <= target_dim:
            weights[sensor_id - 1] = max(weights[sensor_id - 1], float(sparse_weight))
    return weights


def source_weights(source: Tensor, livedata_weight: float, apc_weight: float) -> Tensor:
    return torch.where(
        source == 2,
        torch.full_like(source, float(apc_weight), dtype=torch.float32),
        torch.full_like(source, float(livedata_weight), dtype=torch.float32),
    )


def _weighted_per_channel(err: Tensor, sw: Tensor) -> Tensor:
    denom = sw.sum().clamp_min(1e-6)
    return (err * sw[:, None]).sum(dim=0) / denom


def _weighted_channel_average(per_channel: Tensor, weights: Tensor) -> Tensor:
    if per_channel.numel() == 0:
        return weights.new_tensor(0.0)
    return (per_channel * weights).sum() / weights.sum().clamp_min(1e-6)


def _active_balanced_mfc_loss(
    pred: Tensor,
    target: Tensor,
    action_state: Tensor,
    sw: Tensor,
    config: SensorLossConfig,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    prior = config.mfc_action_prior
    if prior is None or not prior.has_entries:
        zero = pred.new_tensor(0.0)
        return zero, zero, zero, zero, zero, zero

    idx = prior.sensor_indices
    action_idx = prior.action_indices
    pred_mfc = pred.index_select(dim=1, index=idx)
    target_mfc = target.index_select(dim=1, index=idx)
    action_mfc = action_state.index_select(dim=1, index=action_idx)
    active = (target_mfc > float(config.active_threshold)) | (action_mfc > float(config.active_threshold))
    inactive = ~active
    err = (pred_mfc - target_mfc).abs()
    sw2 = sw[:, None]

    active_weighted = sw2 * active.to(dtype=pred.dtype)
    inactive_weighted = sw2 * inactive.to(dtype=pred.dtype)
    active_denom = active_weighted.sum(dim=0)
    inactive_denom = inactive_weighted.sum(dim=0)
    has_active = active_denom > 0
    has_inactive = inactive_denom > 0

    active_loss_per = (err * active_weighted).sum(dim=0) / active_denom.clamp_min(1e-6)
    inactive_loss_per = (err * inactive_weighted).sum(dim=0) / inactive_denom.clamp_min(1e-6)
    combined = torch.where(
        has_active & has_inactive,
        float(config.active_weight) * active_loss_per + float(config.inactive_weight) * inactive_loss_per,
        torch.where(has_active, active_loss_per, inactive_loss_per),
    )

    under_per = pred.new_zeros(idx.numel())
    if float(config.underprediction_weight) > 0:
        under_err = F.relu(target_mfc - pred_mfc)
        under_per = (under_err * active_weighted).sum(dim=0) / active_denom.clamp_min(1e-6)
        combined = combined + float(config.underprediction_weight) * torch.where(has_active, under_per, torch.zeros_like(under_per))

    weights = config.channel_weights.index_select(dim=0, index=idx)
    mfc_loss = _weighted_channel_average(combined, weights)
    mfc_active_loss = _weighted_channel_average(torch.where(has_active, active_loss_per, torch.zeros_like(active_loss_per)), weights)
    mfc_inactive_loss = _weighted_channel_average(torch.where(has_inactive, inactive_loss_per, torch.zeros_like(inactive_loss_per)), weights)
    mfc_under_loss = _weighted_channel_average(torch.where(has_active, under_per, torch.zeros_like(under_per)), weights)

    active_points = active_weighted.sum().clamp_min(1e-6)
    pred_active_sum = (pred_mfc * active_weighted).sum()
    target_active_sum = (target_mfc * active_weighted).sum().clamp_min(1e-6)
    amp_ratio = pred_active_sum / target_active_sum
    rel_ok = (((pred_mfc - target_mfc).abs() / target_mfc.abs().clamp_min(1e-9)) < 0.2).to(dtype=pred.dtype)
    active_rel_ok = (rel_ok * active_weighted).sum() / active_points
    return mfc_loss, mfc_active_loss, mfc_inactive_loss, mfc_under_loss, amp_ratio, active_rel_ok


def sensor_loss(
    logits: Tensor,
    target: Tensor,
    source: Tensor,
    config: SensorLossConfig,
    action_state: Tensor | None = None,
) -> LossOutput:
    pred = predict_sensors(logits, action_state=action_state, mfc_prior=config.mfc_action_prior)
    sw = source_weights(source, config.source_weight_livedata, config.source_weight_apc).to(logits.device)
    total = logits.new_tensor(0.0)
    mae_loss = logits.new_tensor(0.0)
    bce_loss = logits.new_tensor(0.0)
    mfc_active_loss = logits.new_tensor(0.0)
    mfc_inactive_loss = logits.new_tensor(0.0)
    mfc_under_loss = logits.new_tensor(0.0)
    mfc_active_amp_ratio = logits.new_tensor(0.0)
    mfc_active_rel_ok = logits.new_tensor(0.0)

    if config.continuous_indices:
        idx = torch.as_tensor(config.continuous_indices, dtype=torch.long, device=logits.device)
        regular_idx = idx
        mfc_weight_sum = logits.new_tensor(0.0)
        mfc_loss = logits.new_tensor(0.0)
        if config.active_balanced_mfc and config.mfc_action_prior is not None and config.mfc_action_prior.has_entries:
            if action_state is None:
                raise ValueError("active-balanced MFC loss requires current action_state")
            mfc_prior_idx = config.mfc_action_prior.sensor_indices
            mfc_mask = torch.isin(idx, mfc_prior_idx)
            regular_idx = idx[~mfc_mask]
            mfc_loss, mfc_active_loss, mfc_inactive_loss, mfc_under_loss, mfc_active_amp_ratio, mfc_active_rel_ok = _active_balanced_mfc_loss(
                pred,
                target,
                action_state,
                sw,
                config,
            )
            mfc_weight_sum = config.channel_weights.index_select(dim=0, index=mfc_prior_idx).sum()

        regular_loss = logits.new_tensor(0.0)
        regular_weight_sum = logits.new_tensor(0.0)
        if regular_idx.numel():
            err = (pred.index_select(dim=1, index=regular_idx) - target.index_select(dim=1, index=regular_idx)).abs()
            per_channel = _weighted_per_channel(err, sw)
            weights = config.channel_weights.index_select(dim=0, index=regular_idx)
            regular_loss = _weighted_channel_average(per_channel, weights)
            regular_weight_sum = weights.sum()

        if mfc_weight_sum > 0 and regular_weight_sum > 0:
            mae_loss = (regular_loss * regular_weight_sum + mfc_loss * mfc_weight_sum) / (regular_weight_sum + mfc_weight_sum)
        elif mfc_weight_sum > 0:
            mae_loss = mfc_loss
        else:
            mae_loss = regular_loss
        total = total + mae_loss

    if config.binary_indices:
        idx = torch.as_tensor(config.binary_indices, dtype=torch.long, device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits[:, idx], target[:, idx], reduction="none") * sw[:, None]
        per_channel = bce.sum(dim=0) / sw.sum().clamp_min(1e-6)
        weights = config.channel_weights[idx]
        bce_loss = _weighted_channel_average(per_channel, weights)
        total = total + bce_loss

    pair_loss = logits.new_tensor(0.0)
    if config.pair_consistency_weight > 0:
        left = pred[:, 0:18]
        right = pred[:, 22:40]
        pair_loss = ((left - right).abs() * sw[:, None]).sum() / (sw.sum().clamp_min(1e-6) * left.shape[1])
        total = total + float(config.pair_consistency_weight) * pair_loss

    return LossOutput(
        loss=total,
        mae_loss=mae_loss.detach(),
        bce_loss=bce_loss.detach(),
        pair_loss=pair_loss.detach(),
        mfc_active_loss=mfc_active_loss.detach(),
        mfc_inactive_loss=mfc_inactive_loss.detach(),
        mfc_under_loss=mfc_under_loss.detach(),
        mfc_active_amp_ratio=mfc_active_amp_ratio.detach(),
        mfc_active_rel_ok=mfc_active_rel_ok.detach(),
    )
