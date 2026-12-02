"""Construction of the CMRNext matching network.
"""

from argparse import Namespace

import torch

from models.RAFT.raft import CMRNext


def load_training_weights(model, checkpoint, *, resume=False):
    """Strictly load matching weights or expand a flow-only RAFT output head."""
    config = checkpoint.get('config', {})
    source_uncertainty = bool(config.get('uncertainty', False))
    if source_uncertainty and (config.get('unc_freeze', False)
                               or config.get('der_type', 'NLL') != 'NLL'):
        raise ValueError('Training requires a shared-head NLL checkpoint')
    if model.with_uncertainty != source_uncertainty:
        if resume or source_uncertainty:
            raise ValueError('Checkpoint uncertainty mode does not match training mode')
        state = checkpoint['state_dict'].copy()
        prefix = 'update_block.flow_head.conv2.'
        with torch.no_grad():
            for suffix in ('weight', 'bias'):
                key = prefix + suffix
                expanded = model.state_dict()[key].clone()
                original = state[key]
                if original.shape != expanded[:2].shape:
                    raise ValueError(f'Cannot expand incompatible flow head: {key}')
                expanded[:2].copy_(original)
                state[key] = expanded
        model.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(checkpoint['state_dict'], strict=True)


def calibration_model_config(config, checkpoint_config):
    """Resolve each cascade member's model architecture independently."""
    resolved = dict(config)
    for key, default in (('uncertainty', False), ('unc_freeze', False),
                         ('der_type', 'NLL'), ('context_encoder', 'rgb'),
                         ('fourier_levels', -1), ('use_reflectance', False)):
        resolved[key] = checkpoint_config.get(key, default)
    for key in ('fourier_levels', 'use_reflectance'):
        if resolved[key] != config[key]:
            raise ValueError(f'Cascade checkpoints must share {key} for projection preprocessing')
    if resolved['uncertainty'] and resolved['der_type'] != 'NLL':
        raise ValueError('Calibration uncertainty filtering requires an NLL checkpoint')
    return resolved


def get_model(_config, img_shape):
    """Get model.

    Args:
        _config: Resolved run options and runtime state.
        img_shape: Requested image dimensions in height-width order.
    """
    if 'fourier_levels' not in _config:
        _config['fourier_levels'] = -1
    raft_args = Namespace()
    raft_args.small = False
    raft_args.iters = 12
    model = CMRNext(raft_args, use_reflectance=_config['use_reflectance'],
                            with_uncertainty=_config['uncertainty'],
                            fourier_levels=_config['fourier_levels'], unc_type=_config['der_type'],
                            unc_freeze=_config["unc_freeze"], context_encoder=_config["context_encoder"])
    return model
