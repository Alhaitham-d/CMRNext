"""RAFT flow supervision and uncertainty losses.
"""

import math
import torch
import torch.nn.functional as F


def valid_flow_mask(flow, mask):
    return (mask[:, 0] >= 0.5) & (flow.square().sum(dim=1).sqrt() < 1000)


def gaussian_coverage_counts(flow, sigma, target, mask, probabilities):
    """Count observations below each predicted Gaussian quantile, by axis."""
    residual = (target - flow).permute(0, 2, 3, 1)[mask].float()
    scales = sigma.permute(0, 2, 3, 1)[mask].float().clamp_min(1e-6)
    cdf = torch.special.ndtr(residual / scales)
    sorted_cdf = cdf.transpose(0, 1).contiguous().sort(dim=1).values
    counts = torch.searchsorted(sorted_cdf, probabilities.expand(2, -1).contiguous())
    counts[:, 0] = 0
    counts[:, -1] = residual.shape[0]
    return counts


def NegativeLogLikelihoodLoss(predicted_flow, predicted_uncertainty, target_flow, mask):
    """Compute the negative log likelihood loss for flow uncertainty.

    Args:
        predicted_flow: Predicted flow.
        predicted_uncertainty: Predicted uncertainty.
        target_flow: Target flow.
        mask: Validity mask; nonzero entries participate in the operation.
    """
    return _masked_gaussian_nll(
        predicted_flow, predicted_uncertainty, target_flow, mask.nonzero(as_tuple=True))


def _masked_gaussian_nll(predicted_flow, predicted_uncertainty, target_flow, indices):
    batch, rows, cols = indices
    means = predicted_flow[batch, :, rows, cols].float()
    scales = predicted_uncertainty[batch, :, rows, cols].float().clamp_min(1e-6)
    targets = target_flow[batch, :, rows, cols].float()
    nll = 0.5 * ((targets - means) / scales).square() + scales.log()
    nll = nll + 0.5 * math.log(2 * math.pi)
    return nll.sum() / max(1, batch.numel())


def RAFT_loss2(flow_preds, uncertainty_preds, flow_gt, valid, upsample=True, gamma=0.8, weight_nll=-1.0,
               unc_type="DER"):
    """Compute weighted multi-iteration RAFT flow supervision over valid correspondences.

    Args:
        flow_preds: Flow preds.
        uncertainty_preds: Uncertainty preds.
        flow_gt: Flow gt.
        valid: Valid.
        upsample: Upsample.
        gamma: Gamma.
        weight_nll: Weight nll.
        unc_type: Unc type.
    """

    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # Exclude invalid pixels and extreme displacements.
    mag = torch.sum(flow_gt ** 2, dim=1).sqrt()
    valid = (valid[:, 0] >= 0.5) & (mag < 1000)
    indices = valid.nonzero(as_tuple=True) if not upsample and any(
        prediction is not None for prediction in uncertainty_preds) else None
    up_preds = []

    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        if upsample:
            new_size = (4 * flow_preds[i].shape[2], 4 * flow_preds[i].shape[3])
            up_preds.append(4 * F.interpolate(flow_preds[i], size=new_size, mode='bilinear', align_corners=True))
            i_loss = (up_preds[i] - flow_gt).abs()
            flow_loss += i_weight * (valid[:, None] * i_loss).mean()
        elif uncertainty_preds[i] is None:
            i_loss = (flow_preds[i] - flow_gt).abs()
            flow_loss += i_weight * (valid[:, None] * i_loss).mean()
        else:
            if unc_type != "NLL":
                raise ValueError(f'Unsupported uncertainty loss: {unc_type}')
            i_loss = _masked_gaussian_nll(flow_preds[i], uncertainty_preds[i], flow_gt, indices)
            if weight_nll != -1.0:
                i_loss = i_loss * weight_nll
                i_loss += (valid[:, None] * (flow_preds[i] - flow_gt).abs()).mean()
            flow_loss += i_weight * i_loss

    if upsample:
        epe = torch.sum((up_preds[-1] - flow_gt) ** 2, dim=1).sqrt()
    else:
        epe = torch.sum((flow_preds[-1] - flow_gt) ** 2, dim=1).sqrt()
    epe = epe[valid]
    num_valid = epe.numel()

    metrics = {
        'num_valid': num_valid,
        'epe': epe.sum() / max(1, num_valid),
        '1px': (epe < 1).sum().item() / max(1, num_valid),
        '3px': (epe < 3).sum().item() / max(1, num_valid),
        '5px': (epe < 5).sum().item() / max(1, num_valid),
        'f1': ((epe > 3.0) & (epe > 0.05 * mag[valid])).sum().float() * (100. / max(1, num_valid)),
    }

    return flow_loss, metrics
