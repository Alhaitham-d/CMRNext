"""Regression tests for joint NLL training and PnP correspondence selection."""

import math
import random

import pytest
import torch

import test as test_entrypoint
from flow_losses import RAFT_loss2, gaussian_coverage_counts
from models.get_model import calibration_model_config, get_model, load_training_weights
from uncertainty import resize_uncertainty, select_pnp_correspondences, validate_quantile


@pytest.fixture
def model_config():
    return dict(uncertainty=False, use_reflectance=False, fourier_levels=-1,
                der_type='NLL', unc_freeze=False, context_encoder='lidar')


def test_warm_start_preserves_flow_and_trains_jointly(model_config):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        base = get_model(model_config, (132, 145)).eval()
        checkpoint = {'state_dict': base.state_dict(), 'config': model_config}
        config = dict(model_config, uncertainty=True)
        model = get_model(config, (132, 145)).eval()
        head = model.update_block.flow_head.conv2
        sigma_init = head.weight[2:].detach().clone()
        with pytest.raises(ValueError, match='uncertainty mode'):
            load_training_weights(model, checkpoint, resume=True)
        load_training_weights(model, checkpoint)
        torch.testing.assert_close(head.weight[2:], sigma_init, rtol=0, atol=0)
        rgb = torch.randn(1, 3, 132, 145)
        depth = torch.randn(1, 1, 132, 145)
        with torch.no_grad():
            baseline, _ = base(rgb, depth, iters=2)
        flow, sigma = model(rgb, depth, iters=2)
        for original, prediction, scale in zip(baseline, flow, sigma):
            torch.testing.assert_close(original, prediction)
            assert scale.shape == prediction.shape and (scale > 0).all()
        loss, _ = RAFT_loss2(flow, sigma, torch.zeros_like(flow[-1]),
                             torch.ones_like(flow[-1]), upsample=False, unc_type='NLL')
        loss.backward()
        assert (head.weight.grad[2:] != 0).any()
        assert (head.weight.grad[:2] != 0).any()
        assert torch.isfinite(model.fnet_img.conv1.weight.grad).all()
        restored = get_model(config, (132, 145))
        load_training_weights(restored, dict(config=config, state_dict=model.state_dict()), resume=True)
    finally:
        torch.set_num_threads(threads)


def test_masked_sequence_nll_and_empty_batch():
    target = torch.tensor([[[[2.0, float('nan')]], [[0.0, 123.0]]]])
    mask = torch.ones_like(target)
    flow = torch.zeros_like(target, requires_grad=True)
    sigma = torch.full_like(target, 2.0, requires_grad=True)
    loss, metrics = RAFT_loss2([flow, flow], [sigma, sigma], target, mask,
                              upsample=False, unc_type='NLL')
    assert loss.item() == pytest.approx(1.8 * (0.5 + 2 * math.log(2) + math.log(2 * math.pi)))
    assert metrics['num_valid'] == 1 and metrics['epe'].item() == 2
    loss.backward()
    assert torch.isfinite(flow.grad).all() and torch.isfinite(sigma.grad).all()
    assert (flow.grad[..., 1] == 0).all() and (sigma.grad[..., 1] == 0).all()

    loss, metrics = RAFT_loss2([flow], [sigma], target, torch.zeros_like(mask),
                              upsample=False, unc_type='NLL')
    assert loss.item() == metrics['epe'].item() == metrics['num_valid'] == 0
    loss.backward()
    probs = torch.linspace(0, 1, 41)
    counts = gaussian_coverage_counts(flow, sigma, target, torch.zeros_like(mask[:, 0]).bool(), probs)
    assert counts.shape == (2, 41) and (counts == 0).all()


def test_calibration_cascade_resolves_each_head(model_config):
    uncertainty = dict(model_config, uncertainty=True)
    assert calibration_model_config(uncertainty, model_config)['uncertainty'] is False
    assert calibration_model_config(model_config, uncertainty)['uncertainty'] is True
    with pytest.raises(ValueError, match='fourier_levels'):
        calibration_model_config(model_config, dict(uncertainty, fourier_levels=12))


def test_selection_is_stable_and_ignores_invalid_scores_and_points():
    valid = torch.ones(22, dtype=torch.bool)
    valid[0] = False
    valid[21] = False
    sigma = torch.ones(22, 2)
    sigma[1, 0] = float('nan')
    sigma[2, 1] = float('inf')
    sigma[3] = -1
    sigma[4] = 20
    selected, info = select_pnp_correspondences(valid, sigma, 0.5)
    assert selected.tolist() == list(range(5, 15))
    assert info == dict(mode='uncertainty', candidates=20, retained=10, fallback=False)
    assert select_pnp_correspondences(valid, sigma, 1.0)[0].tolist() == list(range(1, 21))
    assert select_pnp_correspondences(valid, None, 0.5)[0].tolist() == list(range(1, 21))


def test_selection_falls_back_when_too_few_candidates_survive():
    valid = torch.ones(20, dtype=torch.bool)
    sigma = torch.ones(20, 2)
    sigma[:11] = float('nan')
    for scores, fraction in [(sigma, 0.75), (torch.ones_like(sigma), 0.4)]:
        selected, info = select_pnp_correspondences(valid, scores, fraction)
        assert selected.tolist() == list(range(20)) and info['fallback']
    selected, info = select_pnp_correspondences(valid[:9], sigma[:9], 0.75)
    assert selected.numel() == 9 and not info['fallback']


def test_legacy_random_selection_and_sigma_resize():
    seed = 42
    expected = list(range(20))
    random.Random(seed).shuffle(expected)
    random.seed(seed)
    selected, info = select_pnp_correspondences(torch.ones(20, dtype=torch.bool),
                                                None, 0.75, legacy_random=True)
    assert selected.tolist() == expected[:15] and info['mode'] == 'legacy_random'
    sigma = torch.ones(1, 2, 2, 3)
    resized = resize_uncertainty(sigma, (6, 6))
    assert resized.shape == (1, 2, 6, 6)
    assert (resized[:, 0] == 2).all() and (resized[:, 1] == 3).all()


@pytest.mark.parametrize('invalid', [0, -0.1, 1.1, float('nan'), float('inf')])
def test_invalid_quantile(invalid):
    with pytest.raises(ValueError, match='quantile'):
        validate_quantile(invalid)


def test_quantile_reaches_all_calibration_entrypoints(tmp_path):
    checkpoint = tmp_path / 'weights.tar'
    checkpoint.touch()
    common = dict(weights=[str(checkpoint)], errors_json='errors.json', quantile=0.75)
    arguments = [
        test_entrypoint.build_emd_test_args(level='perturbed_t0', scene_paths=['scene'], **common),
        test_entrypoint.build_kitti_fixed_nominal_test_args(
            sequences=['00'], target_cam='2', nominal_cam='3', **common),
        test_entrypoint.build_kitti_sampled_perturbation_test_args(
            sequences=['00'], target_cam='2', **common),
    ]
    for args in arguments:
        assert args[args.index('--quantile') + 1] == '0.75'
