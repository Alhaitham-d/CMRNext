"""Compare initial calibration flow labels and recorded prediction errors."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import MISSING, fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from datasets.emd_dynamic_nominal import (
    DatasetEMDDynamicNominalExtrinsicCalib,
    DynamicNominalLevelConfig,
    EMDDynamicNominalConfig,
)
from datasets.emd_extrinsic_calib import DatasetEMDExtrinsicCalib, EMDContract, _load_sequence
from datasets.emd_fixed_t0_online import (
    DatasetEMDFixedT0OnlineExtrinsicCalib,
    DatasetEMDPerTiOnlineExtrinsicCalib,
    FixedT0OnlinePerturbationConfig,
)
from evaluate_flow_calibration import (
    _crop_evaluation_frame,
    downsample_and_pad,
    prepare_evaluation_flow,
)
from flow_losses import valid_flow_mask
from train_calibration import _configure_emd_spatial_geometry, prepare_input
from utils import merge_inputs, quat2mat, quaternion_from_matrix, rotate_forward, tvector2mat


HISTOGRAM_WIDTH_PX = 10
QUANTILES = {"p50": .5, "p90": .9, "p95": .95, "p99": .99}
DEPTH_BINS_M = (0, 5, 10, 20, 40, 80, math.inf)
ROTATION_BINS_DEG = (0, 5, 10, 15, 20, 30, math.inf)


def _saved_contract(record):
    values = {}
    for field in fields(EMDContract):
        if field.name in record:
            value = record[field.name]
            values[field.name] = tuple(value) if isinstance(value, list) else value
        elif field.default is MISSING:
            raise ValueError(f"Missing {field.name} in the archived EMD contract")
    return EMDContract(**values)


def _training_dataset(config, contract, seed):
    paths = config.get("emd_train_scene_paths")
    if not paths:
        raise ValueError("The checkpoint has no archived EMD training scene paths")
    level = config["emd_level"]
    kwargs = {"level": level, "contract": replace(contract, color_jitter=False)}
    for prefix, dataset_type in (
        ("emd_fixed_t0_online", DatasetEMDFixedT0OnlineExtrinsicCalib),
        ("emd_per_ti_online", DatasetEMDPerTiOnlineExtrinsicCalib),
    ):
        if config.get(prefix):
            online = FixedT0OnlinePerturbationConfig(
                enabled=True, train_resample_each_access=True,
                max_translation_component_m=config[f"{prefix}_max_translation_component_m"],
                max_rotation_euler_component_deg=config[f"{prefix}_max_rotation_euler_component_deg"],
            )
            # Evaluation mode provides deterministic seed/index draws from the training sampler.
            return dataset_type(
                paths, train=False, online_config=online, seed=seed, **kwargs), prefix
    if config.get("emd_dynamic_nominal"):
        level_config = DynamicNominalLevelConfig(
            translation_alpha_t=config["emd_dynamic_nominal_translation_alpha_t"],
            translation_min_floor_m=config["emd_dynamic_nominal_translation_min_floor_m"],
            max_rotation_deg=config["emd_dynamic_nominal_max_rotation_deg"],
        )
        return DatasetEMDDynamicNominalExtrinsicCalib(
            paths, train=True, dynamic_config=EMDDynamicNominalConfig(
                enabled=True, levels={level: level_config}), **kwargs), "emd_dynamic_nominal"
    return DatasetEMDExtrinsicCalib(paths, **kwargs), "stored_residuals"


def _rotation_deg(residual):
    cosine = (float(residual[:3, :3].trace()) - 1) / 2
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def _initial_metrics(depth, flow, mask, intrinsics, residual, crop, *, training):
    """Measure label magnitudes and target-camera Z on the same source pixels."""
    if training:
        valid = valid_flow_mask(flow.permute(2, 0, 1)[None], mask[None, None])[0]
    else:
        valid = mask.bool()
    y, x = valid.nonzero(as_tuple=True)
    values = flow[y, x].norm(dim=1).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite flow on a valid pixel")

    top, left = crop
    z = depth[y, x]
    ray_y = (y + top - intrinsics[3]) / intrinsics[1]
    skew = intrinsics[4] if intrinsics.numel() > 4 else 0
    ray_x = (x + left - intrinsics[2] - skew * ray_y) / intrinsics[0]
    rx, ry, rz, tz = residual[2]
    target_z = (rx * ray_x + ry * ray_y + rz) * z + tz
    target_z = target_z[(target_z > 0) & target_z.isfinite()].cpu().numpy()
    return {
        "label_pixels": int(mask.count_nonzero().item()),
        "valid_pixels": len(values),
        "gt_positive_depth_pixels": len(target_z),
        "median_gt_depth_m": float(np.median(target_z)) if len(target_z) else None,
        "initial_epe_mean_px": float(values.mean(dtype=np.float64)) if len(values) else None,
        "initial_epe_p95_px": float(np.quantile(values, .95)) if len(values) else None,
    }, values


def _training_frames(config, contract, seed, draws, limit, device):
    runtime = dict(config)
    _configure_emd_spatial_geometry(runtime, contract)
    runtime.update({key: config[key] for key in runtime.keys() & config.keys()})
    runtime.update(normalize_images=False, fourier_levels=-1)
    canvas = runtime["emd_pad_shape"] or runtime["emd_resize_shape"]
    shape = runtime["img_shape"]
    bounds = tuple(
        runtime[f"emd_crop_{axis}_range"] or (0, full - size)
        for axis, full, size in zip(("top", "left"), canvas, shape)
    )
    random_crop = any(low != high for low, high in bounds)
    dataset, mode = _training_dataset(config, contract, seed)
    count = min(len(dataset), limit or len(dataset))
    sampled = random_crop or mode != "stored_residuals"
    if not sampled and draws != 1:
        raise ValueError("--train-draws applies to random crops or online perturbations")
    source = {
        "mode": mode, "sampling": "seeded_resampling" if sampled else "stored_labels",
        "seed": seed, "draws_per_frame": draws, "available_frames": len(dataset),
        "scenes": list(dataset.scene_paths), "level": dataset.level,
        "resize_hw": runtime["emd_resize_shape"], "pad_hw": runtime["emd_pad_shape"],
        "input_hw": shape, "crop_ranges": bounds,
    }

    def frames():
        for draw in range(draws):
            draw_seed = (seed + draw) % (2 ** 32)
            if mode in ("emd_fixed_t0_online", "emd_per_ti_online"):
                dataset.seed = draw_seed
            np.random.seed(draw_seed)
            crops = random.Random(draw_seed)
            for index in range(count):
                sample = merge_inputs([dataset[index]])
                top, left = (crops.randint(*bound) for bound in bounds)
                runtime["emd_crop_top_range"] = (top, top)
                runtime["emd_crop_left_range"] = (left, left)
                depth, flow, mask, _ = prepare_input(runtime, device, 0, shape, 0., sample, 1.)
                residual = sample["residual"][0]
                image = Path(sample["rgb_name"][0])
                geometry, values = _initial_metrics(
                    depth[0] * runtime["max_depth"], flow, mask,
                    sample["calib"][0].to(device), residual.to(device), (top, left),
                    training=True)
                yield {
                    "scene": sample["sequence"][0], "frame_stem": image.stem,
                    "rgb_path": str(image), "draw": draw, "crop_top": top, "crop_left": left,
                    "initial_translation_cm": float(
                        (sample["cam2vel"][0, :3, 3] - sample["nominal_extrinsic"][0, :3, 3])
                        .norm()) * 100,
                    "initial_rotation_deg": _rotation_deg(residual),
                    **geometry,
                }, values

    return source, count * draws, frames()


@lru_cache(maxsize=16)
def _emd_scene(scene, contract):
    sequence = _load_sequence(str(scene), contract)
    indices = {path: idx for idx, path in enumerate(sequence.image_paths)}
    return sequence, indices


@lru_cache(maxsize=16)
def _kitti_camera(scene, camera):
    import pykitti
    from datasets.DatasetExtrinsicCalib import _get_kitti_camera_calibration

    return _get_kitti_camera_calibration(
        pykitti.odometry(str(scene.parent.parent), scene.name), camera)


def _recorded_geometry(frame, contract, config, default_camera, device):
    image = Path(frame["rgb_path"]).resolve()
    scene = image.parent.parent
    initial = frame["iter0"]
    target = torch.tensor(frame["T_gt_cam2vel"], dtype=torch.float32)
    residual = torch.tensor(initial["T_residual"], dtype=torch.float32)
    estimate = torch.tensor(initial["T_estimated_cam2vel"], dtype=torch.float32)
    if any(t.shape != (4, 4) or not t.isfinite().all() for t in (target, residual, estimate)):
        raise ValueError(f"Invalid recorded transforms for {image}")
    if not torch.allclose(residual @ estimate, target, atol=5e-5, rtol=0):
        raise ValueError(f"Recorded transforms do not satisfy residual @ T0 = Ti for {image}")

    if contract is None:
        recorded_camera = frame.get("target_cam", default_camera)
        calibrated_target, intrinsics = _kitti_camera(scene, str(recorded_camera))
        point_path = scene / "velodyne" / f"{image.stem}.bin"
    else:
        sequence, indices = _emd_scene(scene, contract)
        index = indices[str(image)]
        calibrated_target = sequence.true_extrinsics[index]
        point_path = sequence.point_cloud_paths[index]
        sx = contract.resize_width / contract.camera_width
        sy = contract.resize_height / contract.camera_height
        intrinsics = sequence.intrinsics * torch.tensor([sx, sy, sx, sy, sx])
    if not torch.allclose(target, calibrated_target, atol=5e-5, rtol=0):
        raise ValueError(f"Archived ground truth and dataset calibration differ for {image}")

    with Image.open(image) as source_image:
        raw_width, raw_height = source_image.size
    if contract is not None:
        if (raw_width, raw_height) != (contract.camera_width, contract.camera_height):
            raise ValueError(f"Unexpected source dimensions for {image}")
        raw_height = contract.pad_height or contract.resize_height
        raw_width = contract.pad_width or contract.resize_width
    real_shape = [raw_height, raw_width, 3]
    cloud = np.fromfile(point_path, dtype=np.float32)
    if not cloud.size or cloud.size % 4 or not np.isfinite(cloud).all():
        raise ValueError(f"Invalid point cloud {point_path}")
    cloud = torch.from_numpy(cloud.reshape(-1, 4)).t()
    cloud[3] = 1
    aligned = (target @ cloud).to(device)
    if config["max_depth"] < 100:
        aligned = aligned[:, aligned[0] < config["max_depth"]]
    if "input_from_target" in initial:
        input_from_target = torch.tensor(
            initial["input_from_target"], dtype=aligned.dtype, device=device)
    elif contract is not None or frame.get("dataset_mode") == "kitti_fixed_nominal":
        # Match the legacy loaders' quaternion round-trip before projection.
        original = torch.linalg.inv(residual)
        quaternion = quaternion_from_matrix(original).to(device)
        input_from_target = tvector2mat(original[:3, 3].to(device)) @ quat2mat(quaternion)
    else:
        input_from_target = torch.linalg.inv(residual.to(device))
    target_from_input = input_from_target.inverse()
    rotated = rotate_forward(aligned, target_from_input)
    intrinsics = intrinsics.to(device)
    depth, flow, mask, uv, points = prepare_evaluation_flow(
        intrinsics, rotated, real_shape, None, input_from_target, config)
    crop = (frame.get("crop_top", 0), frame.get("crop_left", 0))
    network_shape = real_shape
    shape = config["evaluation_img_shape"]
    # A broadcast view supplies the image dimensions without loading RGB content.
    rgb = depth.new_zeros((3, 1, 1)).expand(3, raw_height, raw_width)
    if contract is not None:
        rgb, depth, flow, mask, _, _ = _crop_evaluation_frame(
            rgb, depth, flow, mask, uv, points, shape, *crop,
            filter_flow_endpoints=config["emd_evaluation_crop"] is not None)
        network_shape = [*shape, 3]
    if config["downsample"]:
        # Evaluation keeps labels in the source pixel grid when RGB is downsampled.
        # Any out-of-canvas source pixels are lost through the final pad/crop.
        flow = flow[:2 * shape[0], :2 * shape[1]]
        mask = mask[:2 * shape[0], :2 * shape[1]]
        depth = depth[..., :2 * shape[0], :2 * shape[1]]
    elif tuple(mask.shape) != tuple(shape):
        # A padded zero border contributes no valid points to either statistic.
        if min(s - n for s, n in zip(shape, network_shape)) < 0:
            _, depth, flow, mask = downsample_and_pad(
                config, rgb, depth, shape, network_shape, flow, mask)
    geometry, values = _initial_metrics(
        depth[0] * config["max_depth"], flow, mask, intrinsics,
        target_from_input, crop, training=False)
    return geometry, values


def _evaluation_frames(path, checkpoint, epoch, training_config, training_contract, limit, device):
    report = json.loads(path.read_text(encoding="utf-8"))
    dataset = report["dataset"]
    if dataset not in {"emd", "kitti"}:
        raise ValueError(f"{path}: initial flow replay supports scene and KITTI evaluation")
    weights = report["weights"]
    if Path(weights[0]).expanduser().resolve() != checkpoint:
        raise ValueError(f"{path}: the initial evaluation used {weights[0]}, expected {checkpoint}")
    if report.get("initial_checkpoint_epoch", epoch) != epoch:
        raise ValueError(f"{path}: the first-stage checkpoint epoch differs from the supplied file")

    projection = report.get("flow_projection", {})
    contract = None
    if dataset == "emd":
        archive = projection.get("emd_contract")
        contract = _saved_contract(archive) if archive else training_contract
        domain = report["evaluation_data_domain"]
        if domain["source_mode"] != contract.source_mode:
            raise ValueError(f"{path}: missing the original contract for the evaluation dataset")
        resize_h, resize_w = report["emd_resize_shape"]
        contract = replace(contract, resize_height=resize_h, resize_width=resize_w)
    perturbation = report.get("init_perturbation") or {}
    camera = perturbation.get("target_cam", "2")
    config = {
        "dataset": dataset, "use_reflectance": False, "fourier_levels": -1,
        "max_depth": projection.get("max_depth", training_config["max_depth"]),
        "occlusion_kernel": projection.get("occlusion_kernel", 9),
        "occlusion_threshold": projection.get("occlusion_threshold", 3.9999),
        "downsample": projection.get("downsample", False),
        "emd_resize_shape": report.get("emd_resize_shape"),
        "emd_evaluation_crop": report.get("emd_evaluation_crop"),
        "emd_pad_shape": [contract.pad_height, contract.pad_width]
        if contract is not None and contract.pad_height is not None else None,
        "evaluation_img_shape": report["evaluation_img_shape"],
    }
    stages = report["cascade_stages"]
    final_iteration = f"iter{len(stages)}"
    summary = report.get("emd_evaluation") or report.get("kitti_sampled_perturbation_evaluation")
    summary = summary or report.get("kitti_fixed_nominal_evaluation") or {}
    thresholds = summary.get("thresholds") or {}
    success_cm = thresholds.get("translation_m", 0.10) * 100
    success_deg = thresholds.get("rotation_deg", 1.0)
    rows = [(frame, True) for frame in report["frames"]]
    rows.extend((frame, False) for frame in report.get("failed_frames", []))
    rows.sort(key=lambda row: row[0]["batch_idx"])
    if len(rows) != report["n_frames_total"] or len({row[0]["batch_idx"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicated or missing frame records")
    if dataset == "kitti" and any(
            row.get("dataset_mode") not in {"kitti_fixed_nominal", "kitti_sampled_perturbation"}
            for row, _ in rows):
        raise ValueError(f"{path}: missing fixed or sampled KITTI extrinsics")
    rows = rows[:limit]
    source = {
        "errors_json": str(path), "dataset": dataset, "perturbation": perturbation,
        "seed": report.get("seed"), "input_hw": config["evaluation_img_shape"],
        "projection_metadata": "evaluation_archive" if projection else "legacy_reconstruction",
        "recorded_predicted_flow_epe": report.get("flow_epe"),
        "success_thresholds": {"translation_cm": success_cm, "rotation_deg": success_deg},
        "available_frames": report["n_frames_total"],
    }

    def frames():
        for frame, complete in rows:
            geometry, values = _recorded_geometry(frame, contract, config, camera, device)
            recorded_count = frame.get("initial_flow_valid_count")
            expected_count = recorded_count
            if expected_count is None and frame.get("failed_at_iter") == 1:
                expected_count = frame.get("projected_point_count")
            if expected_count is not None:
                # Old reports used rounded transforms. New reports store the input matrix.
                tolerance = 0 if recorded_count is not None else 1
                if abs(geometry["valid_pixels"] - expected_count) > tolerance:
                    raise ValueError(f"{path}: replay mask differs on {frame['rgb_path']}")
            final = frame.get(final_iteration, {})
            success = complete and final["t_cm"] <= success_cm and final["r_deg"] <= success_deg
            yield {
                "scene": frame["sequence"], "frame_stem": frame["frame_stem"],
                "rgb_path": frame["rgb_path"], "draw": 0,
                "crop_top": frame.get("crop_top", 0), "crop_left": frame.get("crop_left", 0),
                "initial_translation_cm": frame["iter0"]["t_cm"],
                "initial_rotation_deg": frame["iter0"]["r_deg"],
                "predicted_epe_stage1_px": frame.get("predicted_flow_epe_px", {}).get("iter1"),
                "final_translation_cm": final.get("t_cm"), "final_rotation_deg": final.get("r_deg"),
                "calibration_complete": complete, "success": success,
                "failure_reason": frame.get("failure_reason"),
                **geometry,
            }, values

    return source, len(rows), frames()


def _numeric_summary(values):
    if not len(values):
        return {"count": 0, **dict.fromkeys(("mean", *QUANTILES, "max"))}
    quantiles = np.quantile(values, list(QUANTILES.values()), overwrite_input=True)
    return {
        "count": len(values), "mean": float(values.mean(dtype=np.float64)),
        **{key: float(value) for key, value in zip(QUANTILES, quantiles)},
        "max": float(values.max()),
    }


def _tail_fractions(values, reference):
    return {
        f"above_train_{stat}": float(np.count_nonzero(values > reference[stat]) / len(values))
        if len(values) and reference[stat] is not None else None
        for stat in ("p95", "p99", "max")
    }


def _calibration_summary(rows):
    complete = [row for row in rows if row["calibration_complete"]]
    translation = np.asarray([row["final_translation_cm"] for row in complete])
    rotation = np.asarray([row["final_rotation_deg"] for row in complete])
    epe = np.asarray([row["predicted_epe_stage1_px"] for row in rows
                      if row["predicted_epe_stage1_px"] is not None])
    return {
        "frames": len(rows), "complete": len(complete), "incomplete": len(rows) - len(complete),
        "success_count": sum(row["success"] for row in rows),
        "success_rate": sum(row["success"] for row in rows) / len(rows) if rows else None,
        "median_final_translation_cm": float(np.median(translation)) if len(complete) else None,
        "median_final_rotation_deg": float(np.median(rotation)) if len(complete) else None,
        "median_predicted_epe_stage1_px": float(np.median(epe)) if len(epe) else None,
    }


def _paired_epe(rows):
    pairs = [
        (row["initial_epe_mean_px"], row["predicted_epe_stage1_px"])
        for row in rows
        if row["initial_epe_mean_px"] is not None
        and row["predicted_epe_stage1_px"] is not None
    ]
    return np.asarray(pairs, dtype=np.float64).reshape(-1, 2).T


def _collect_group(label, source, count, frames, reference):
    rows, points = [], []
    for row, values in tqdm(frames, total=count, desc=label, mininterval=5):
        rows.append({"group": label, **row})
        if len(values):
            points.append(values)
    point_epe = np.concatenate(points) if points else np.empty(0, dtype=np.float32)
    points.clear()
    frame_epe = np.asarray([row["initial_epe_mean_px"] for row in rows if row["valid_pixels"]])
    bins = np.bincount((point_epe / HISTOGRAM_WIDTH_PX).astype(np.int32))
    summary = {
        "source": source, "frames": len(rows), "zero_valid_frames": len(rows) - len(frame_epe),
        "loss_excluded_pixels": sum(row["label_pixels"] - row["valid_pixels"] for row in rows),
        "median_gt_depth_m": _numeric_summary(np.asarray([
            row["median_gt_depth_m"] for row in rows if row["median_gt_depth_m"] is not None
        ]))["p50"],
        "point_epe_px": _numeric_summary(point_epe),
        "frame_mean_epe_px": _numeric_summary(frame_epe),
        "point_histogram_counts": bins.tolist(),
    }
    if label != "train":
        initial, predicted = _paired_epe(rows)
        summary["paired_stage1_epe_px"] = {
            "initial": _numeric_summary(initial.copy()),
            "predicted": _numeric_summary(predicted.copy()),
            "fraction_improved": float(np.mean(predicted < initial)) if len(initial) else None,
        }
        summary["calibration"] = _calibration_summary(rows)
    if reference is not None:
        summary["point_tail_fraction"] = _tail_fractions(point_epe, reference["point_epe_px"])
        summary["frame_tail_fraction"] = _tail_fractions(frame_epe, reference["frame_mean_epe_px"])
        edges = sorted({reference["frame_mean_epe_px"][key] for key in ("p50", "p95", "p99", "max")
                        if reference["frame_mean_epe_px"][key] is not None})
        valid = [row for row in rows if row["valid_pixels"]]
        summary["calibration_by_initial_epe"] = [
            {"lower_exclusive_px": low, "upper_inclusive_px": high, **_calibration_summary([
                row for row in valid if (low is None or row["initial_epe_mean_px"] > low)
                and (high is None or row["initial_epe_mean_px"] <= high)
            ])}
            for low, high in zip([None, *edges], [*edges, None])
        ]
    return summary, rows


def _write_evaluation_epe_plot(directory, groups, rows):
    from matplotlib import pyplot as plt

    paired = {}
    for label, group in groups.items():
        if "paired_stage1_epe_px" in group:
            values = _paired_epe(row for row in rows if row["group"] == label)
            if values.size:
                paired[label] = values
    if not paired:
        return

    bin_width = 5
    upper = max(values.max() for values in paired.values())
    edges = np.arange(0, (math.ceil(upper / bin_width) + 2) * bin_width, bin_width)
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey="row")
    for column, stage in enumerate(("Before inference", "After inference")):
        histogram, ecdf = axes[:, column]
        histogram.set(title=f"{stage} · EPE histogram",
                      xlabel="Mean EPE per frame (px)",
                      ylabel=f"Frames per {bin_width} px bin (%)")
        ecdf.set(title=f"{stage} · Cumulative EPE distribution",
                 xlabel="Mean EPE per frame (px)",
                 ylabel="Cumulative fraction of frames")
        for label, (initial, predicted) in paired.items():
            values = (initial, predicted)[column]
            counts, _ = np.histogram(values, edges)
            legend_label = f"{label} (n={len(values):,})"
            histogram.stairs(100 * counts / len(values), edges, label=legend_label)
            ecdf.step([0, *np.sort(values), edges[-1]],
                      np.r_[np.arange(len(values) + 1) / len(values), 1],
                      where="post", label=legend_label)
        histogram.legend(loc="upper right")
        ecdf.legend(loc="lower right")
    figure.suptitle("Zero-flow baseline and first-stage predicted flow")
    for axis in axes.flat:
        axis.tick_params(labelbottom=True, labelleft=True)
        axis.grid(alpha=.2)
    axes[1, 0].set_xlim(0, edges[-1])
    figure.tight_layout()
    figure.savefig(directory / "evaluation_epe.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_plots(directory, groups, rows):
    from matplotlib import pyplot as plt

    figure, (histogram, ecdf) = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, group in groups.items():
        counts = np.asarray(group["point_histogram_counts"])
        if counts.size:
            edges = np.arange(counts.size + 1) * HISTOGRAM_WIDTH_PX
            histogram.stairs(100 * counts / counts.sum(), edges, label=label)
        values = sorted(row["initial_epe_mean_px"] for row in rows
                        if row["group"] == label and row["valid_pixels"])
        if values:
            ecdf.step([0, *values], np.arange(len(values) + 1) / len(values),
                      where="post", label=label)
    histogram.set(title="Initial EPE histogram",
                  xlabel="Initial EPE per valid pixel (px)",
                  ylabel=f"Valid pixels per {HISTOGRAM_WIDTH_PX} px bin (%)")
    ecdf.set(title="Cumulative initial EPE distribution",
             xlabel="Mean initial EPE per frame (px)",
             ylabel="Cumulative fraction of frames")
    for axis in (histogram, ecdf):
        axis.legend()
        axis.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(directory / "initial_epe.png", dpi=160, bbox_inches="tight", pad_inches=.15)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for axis, (low, high) in zip(axes.flat, zip(ROTATION_BINS_DEG, ROTATION_BINS_DEG[1:])):
        rotation_range = f"{low:g}–{high:g}°" if math.isfinite(high) else f"≥{low:g}°"
        axis.set(title=f"Initial EPE vs. depth · Rotation {rotation_range}",
                 xlabel="Median GT camera depth per frame (m)",
                 ylabel="Median of frame-mean initial EPE (px)")
        for label in groups:
            grouped = [row for row in rows if row["group"] == label
                       and row["median_gt_depth_m"] is not None
                       and low <= row["initial_rotation_deg"] < high]
            points = []
            for index, (near, far) in enumerate(zip(DEPTH_BINS_M, DEPTH_BINS_M[1:])):
                values = [row["initial_epe_mean_px"] for row in grouped
                          if near <= row["median_gt_depth_m"] < far]
                points.append(float(np.median(values)) if values else np.nan)
            axis.plot(range(len(points)), points, marker="o", label=label)
        axis.tick_params(labelbottom=True, labelleft=True)
        axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    labels = [
        f"{low:g}–{high:g}" if math.isfinite(high) else f"≥{low:g}"
        for low, high in zip(DEPTH_BINS_M, DEPTH_BINS_M[1:])
    ]
    axes[-1, 0].set_xticks(range(len(labels)), labels)
    figure.tight_layout()
    figure.savefig(directory / "epe_vs_depth.png", dpi=160, bbox_inches="tight", pad_inches=.15)
    plt.close(figure)


@torch.no_grad()
def run_epe_distribution(checkpoint_path, evaluations, output_dir, train_draws=1,
                         max_frames=None, skip_training=False):
    if train_draws < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("--train-draws and --max-frames must be positive")
    if skip_training and train_draws != 1:
        raise ValueError("--train-draws requires training replay")
    inputs = {}
    for entry in evaluations:
        label, separator, path = entry.partition("=")
        if not separator or not path or not label.strip() or label in ("train", *inputs):
            raise ValueError("--evaluation requires a unique LABEL=ERRORS_JSON (label train is reserved)")
        inputs[label] = Path(path).expanduser().resolve(strict=True)

    checkpoint = Path(checkpoint_path).expanduser()
    if checkpoint.is_dir():
        checkpoint /= "last_iter_checkpoint.tar"
    checkpoint = checkpoint.resolve(strict=True)
    saved = torch.load(checkpoint, map_location="cpu")
    config = saved["config"]
    epoch = saved.get("epoch")
    del saved
    contract = _saved_contract(config.get("emd_config_audit", {}))
    if not torch.cuda.is_available():
        raise RuntimeError("EPE replay requires the CUDA projection and visibility kernels")
    device = torch.device("cuda")
    datasets = {}
    if not skip_training:
        datasets["train"] = _training_frames(
            config, contract, int(config.get("seed", 42)), train_draws, max_frames, device)
    tests = {label: _evaluation_frames(path, checkpoint, epoch, config, contract, max_frames, device)
             for label, path in inputs.items()}
    groups, rows = {}, []
    for label, arguments in {**datasets, **tests}.items():
        group, group_rows = _collect_group(label, *arguments, groups.get("train"))
        groups[label] = group
        rows.extend(group_rows)

    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    _write_plots(directory, groups, rows)
    _write_evaluation_epe_plot(directory, groups, rows)
    (directory / "summary.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "epoch": epoch, "diagnostic_max_frames": max_frames,
        "units": "pixels in each dataset's projection grid",
        "point_histogram_bin_width_px": HISTOGRAM_WIDTH_PX,
        "groups": groups,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"EPE distribution report saved to {directory}")
