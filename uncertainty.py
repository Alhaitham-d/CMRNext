"""Uncertainty-based correspondence selection for calibration."""

import random

import torch
from torch.nn import functional as F


def validate_quantile(quantile):
    """Require a positive retention fraction at most one."""
    quantile = float(quantile)
    if not 0.0 < quantile <= 1.0:
        raise ValueError('--quantile must be in (0, 1]')
    return quantile


def resize_uncertainty(sigma, size):
    """Resize standard deviations and convert their units to output pixels."""
    height, width = sigma.shape[-2:]
    scale = sigma.new_tensor([size[1] / width, size[0] / height]).view(1, 2, 1, 1)
    return F.interpolate(sigma, size=size, mode='bilinear', align_corners=False) * scale


def select_pnp_correspondences(valid, sigma_at_projection, quantile, *, legacy_random=False, min_points=10):
    """Return aligned point indices and selection diagnostics for both PnP calls."""
    quantile = validate_quantile(quantile)
    indices = valid.nonzero(as_tuple=True)[0]
    before = indices.numel()
    kept = int(before * quantile)
    mode = 'none'
    fallback = False
    if quantile < 1.0 and sigma_at_projection is not None:
        mode = 'uncertainty'
        sigma = sigma_at_projection[indices].float()
        scores = sigma.sum(dim=1)
        finite = (torch.isfinite(scores) & (sigma > 0).all(dim=1)).nonzero(as_tuple=True)[0]
        kept = min(kept, finite.numel())
        fallback = kept < min_points <= before
        if kept >= min_points:
            order = torch.sort(scores[finite], stable=True).indices
            indices = indices[finite[order[:kept]]].sort().values
    elif quantile < 1.0 and legacy_random:
        mode = 'legacy_random'
        order = list(range(before))
        random.shuffle(order)
        fallback = kept <= min_points <= before
        if kept > min_points:
            indices = indices[order[:kept]]
    return indices, {
        'mode': mode,
        'candidates': before,
        'retained': indices.numel(),
        'fallback': fallback,
    }
