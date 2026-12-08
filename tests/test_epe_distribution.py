import numpy as np
import pytest
import torch

from epe_distribution import _collect_group, _initial_metrics


def test_initial_epe_uses_loss_mask_only_for_training():
    flow = torch.tensor([[[3., 4.], [0., 0.], [1000., 0.], [30., 40.]]])
    mask = torch.tensor([[1, 1, 1, 0]])
    depth = torch.tensor([[2., 4., 6., 8.]])
    intrinsics = torch.tensor([20., 20., 0., 0.])
    residual = torch.eye(4)
    residual[2, 3] = 1.

    train, train_values = _initial_metrics(
        depth, flow, mask, intrinsics, residual, (0, 0), training=True)
    evaluation, evaluation_values = _initial_metrics(
        depth, flow, mask, intrinsics, residual, (0, 0), training=False)
    np.testing.assert_array_equal(train_values, [5., 0.])
    np.testing.assert_array_equal(evaluation_values, [5., 0., 1000.])
    assert train["valid_pixels"] == 2
    assert evaluation["valid_pixels"] == 3
    assert train["label_pixels"] == evaluation["label_pixels"] == 3
    assert train["median_gt_depth_m"] == 4.
    assert evaluation["median_gt_depth_m"] == 5.


def test_empty_geometry_has_no_depth_or_epe():
    stats, values = _initial_metrics(
        torch.zeros((2, 2)), torch.zeros((2, 2, 2)), torch.zeros((2, 2)),
        torch.tensor([1., 1., 0., 0.]), torch.eye(4), (0, 0), training=False)
    assert not len(values)
    assert stats["valid_pixels"] == 0
    assert stats["initial_epe_mean_px"] is None
    assert stats["median_gt_depth_m"] is None


def test_point_and_frame_tails_use_their_own_denominators():
    def frame(magnitudes, *, tested=False, complete=False, success=False):
        values = np.asarray(magnitudes, dtype=np.float32)
        row = {
            "initial_epe_mean_px": float(values.mean()) if len(values) else None,
            "median_gt_depth_m": None,
            "label_pixels": len(values), "valid_pixels": len(values),
        }
        if tested:
            row.update(calibration_complete=complete, success=success,
                       final_translation_cm=2. if complete else None,
                       final_rotation_deg=.5 if complete else None,
                       predicted_epe_stage1_px=None)
        return row, values

    train, _ = _collect_group(
        "train", {}, 2, [frame([20.]), frame([0., 0., 0.])], None)
    test, _ = _collect_group(
        "test", {}, 3,
        [frame([22., 0., 0.], tested=True, complete=True, success=True),
         frame([30.], tested=True), frame([], tested=True)], train)
    assert test["point_tail_fraction"]["above_train_max"] == .5
    assert test["frame_tail_fraction"]["above_train_max"] == .5
    assert test["zero_valid_frames"] == 1
    assert test["calibration"]["incomplete"] == 2
    assert test["calibration"]["success_rate"] == pytest.approx(1 / 3)
    assert test["calibration_by_initial_epe"][-1]["success_rate"] == 0.


def test_evaluation_epe_pairs_only_frames_with_both_measurements():
    frames = []
    for initial, predicted in ((10., 25.), (20., 15.), (30., None), (None, None)):
        values = np.asarray([] if initial is None else [initial], dtype=np.float32)
        frames.append(({
            "initial_epe_mean_px": initial, "predicted_epe_stage1_px": predicted,
            "median_gt_depth_m": None, "label_pixels": len(values), "valid_pixels": len(values),
            "calibration_complete": False, "success": False,
        }, values))

    evaluation, _ = _collect_group("test", {}, len(frames), frames, None)
    paired = evaluation["paired_stage1_epe_px"]
    assert evaluation["frame_mean_epe_px"]["count"] == 3
    assert paired["initial"]["count"] == paired["predicted"]["count"] == 2
    assert paired["initial"]["mean"] == 15.
    assert paired["predicted"]["mean"] == 20.
    assert paired["fraction_improved"] == .5
