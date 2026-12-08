# CMRNext Scene Calibration Extension

This repository is an unofficial extension of [CMRNext](https://github.com/robot-learning-freiburg/CMRNext) for camera-LiDAR extrinsic calibration on explicitly selected scene directories. It adds MID360 and RS32 examples, fixed and per-frame extrinsic training data, online perturbation modes, deterministic evaluation, and auditable outputs.

The original CMRNext paper, models, localization code, and experimental claims belong to the upstream authors. Results produced by this fork should not be attributed to them.

## Changes from upstream CMRNext

| Area | Upstream CMRNext | This repository |
|---|---|---|
| Calibration training data | KITTI, Argoverse 1, and PandaSet loaders | Explicit scene directories with configurable camera and LiDAR geometry |
| Sensor examples | Public automotive datasets | Livox MID360 and RoboSense RS32 |
| Extrinsic targets | Dataset calibration with random perturbations | Stored `T0`/per-frame `Ti`, fixed `T0`, or perturbations sampled around each `Ti` |
| Geometry | Dataset-specific behavior | `delta = Ti @ inverse(T0)`, with `delta @ T0 = Ti` |
| Evaluation | Direct evaluator calls | `python test.py` for scenes, KITTI fixed cameras, and the original KITTI perturbation benchmark |
| Match uncertainty | Two-axis uncertainty trained with masked NLL | Fine-tune from flow-only checkpoints and optionally filter uncertain matches before calibration PnP |
| Reproducibility | Dataset-dependent | Explicit scenes, seed, dry-run, logs, checkpoint-stage mapping, and `errors.json` |

Training now uses `python train_calibration.py` and the scene contract below. KITTI, Argoverse, and PandaSet code remains available for upstream inference and localization use, but the current training entry point does not accept those raw datasets.


## Installation

Docker is recommended because the project builds OpenCV with CUDA and the custom PnP extension.

~~~bash
docker build . -t cmrnext-scene
docker run --gpus=all --shm-size=2g -it \
  -v /path/to/data:/data \
  -v /path/to/checkpoints:/root/CMRNext/checkpoints \
  cmrnext-scene
~~~

The image uses CUDA 11.3, PyTorch 1.11, and OpenCV 4.7. RTX 50 series support is not included in the current Dockerfile. For manual setup, see [requirements.txt](requirements.txt), [Dockerfile](Dockerfile), and [visibility_pkg](visibility_pkg/).

## Scene data contract

Each scene is selected explicitly. Directory names, metadata split fields, manifests, and statistics do not change whether a scene is used for training, validation, or testing.

~~~text
scene_001/
├── image_2/                  # synchronized RGB images, e.g. 000000.png
├── velodyne/                 # matching Nx4 float32 .bin point clouds
├── calib.txt                 # camera projection matrix, P0 or P2
├── nominal_extrinsic.txt     # one 3x4 or 4x4 LiDAR-to-camera T0
├── poses.txt                 # one per-frame LiDAR-to-camera Ti
└── residuals.txt             # one per-frame Ti @ inverse(T0)
~~~

Directory names can be changed with `dataset.layout`, and file names with `dataset.files`. Matching image and point-cloud stems identify a frame. Translations are in meters, transforms use column vectors, and extrinsics map LiDAR points into the camera frame.

~~~text
network input: T0 @ p_lidar
target:        Ti @ p_lidar
supervision:   delta = Ti @ inverse(T0)
identity:      delta @ T0 = Ti
~~~

## Training data and perturbations

The same scene structure supports three modes:

1. **Stored multi-extrinsic with nominal jitter** (`dynamic_nominal_augmentation`): reads stored `T0`, per-frame `Ti`, and residuals. Each training access samples translation uniformly inside a ball and a random-axis rotation, applies `new_T0 = jitter @ stored_T0`, then recomputes `Ti @ inverse(new_T0)`.
2. **Fixed single extrinsic** (`fixed_t0_online_perturbation`): requires `Ti = T0` and identity stored residuals. It samples XYZ translation and XYZ Euler components independently from symmetric uniform ranges and constructs `T_input = inverse(delta) @ Ti`.
3. **Per-frame Ti online perturbation** (`per_ti_online_perturbation`): keeps each stored `Ti` as the target, ignores stored `T0` and residuals when generating the input, samples a new per-axis `delta`, and constructs `T_input = inverse(delta) @ Ti`.

Only one online perturbation section may be enabled. Stored multi-extrinsic evaluation never resamples its residual. Fixed-T0 evaluation derives deterministic perturbations from the seed and sample index.

## Example YAML files

| File | Purpose |
|---|---|
| `config/train_mid360_multi_extrinsic.yaml` | MID360 stored multi-extrinsic data with small online `T0` jitter |
| `config/train_mid360_multi_extrinsic_online.yaml` | MID360 per-frame `Ti` with online per-axis perturbations |
| `config/train_mid360_single_extrinsic.yaml` | MID360 fixed `T0` with online per-axis perturbations |
| `config/train_rs32_multi_extrinsic.yaml` | RS32 stored multi-extrinsic data with small online `T0` jitter |
| `config/train_rs32_single_extrinsic.yaml` | RS32 fixed `T0` with online per-axis perturbations |
| `config/train_hdl64e_multi_extrinsic.yaml` | KITTI 00 intrinsics with stored HDL64E residuals, padded to 380×1280 |
| Training YAML files | Use the matching training YAML for evaluation; override scenes with `--scene-paths` |

Examples use `schema_version: cmrnext_scene_calibration_v1`. The loader also accepts the old `cmrnext_emd_training_v2` schema. Replace `dataset.root`, scene lists, camera intrinsics, and acquisition values before a real run.

## Training examples

Always run `--dry-run` first. It reports resolved scenes, geometry, seed, output directory, image sizes, and perturbation mode without loading samples or starting CUDA.

### MID360 per-frame Ti online perturbation

~~~bash
python train_calibration.py \
  --config config/train_mid360_multi_extrinsic_online.yaml \
  --level perturbed_t0 \
  --img_shape 576 768 \
  --savemodel checkpoints --run_name cmrnext_ti_mid360_stage2 \
  --epochs 300 --batch_size 4 --num_worker 4 \
  --seed 42 --gpu -1 --gpu_count 4 --val_every 0 \
  --dry-run
~~~

### RS32 fixed single extrinsic

~~~bash
python train_calibration.py \
  --config config/train_rs32_single_extrinsic.yaml \
  --level fixed_baseline \
  --img_shape 576 768 \
  --savemodel checkpoints --run_name rs32_fixed_t0 \
  --epochs 300 --batch_size 4 --num_worker 4 \
  --seed 42 --gpu 0 --gpu_count 1 \
  --dry-run
~~~

Remove `--dry-run` after reviewing the report. `--train-scene-paths`, `--val-scene-paths`, and `--test-scene-paths` replace the corresponding YAML lists. If validation is empty, set `--val_every 0`.

For the generated HDL64E data, run:

~~~bash
python train_calibration.py \
  --config config/train_hdl64e_multi_extrinsic_online.yaml --level perturbed_t0 \
  --img_shape 380 1280 --max_depth 150 --val_every 0 \
  --gpu -1 --gpu_count 2 --batch_size 4 --num_worker 8 \
  --epochs 300  --seed 42  \
  --run_name hdl64e_stage2_10cm_2d --dry-run
~~~

`preprocessing.pad_hw: [380, 1280]` pads the resized image on the bottom and right with black pixels. It preserves intrinsics and pixel coordinates; depth and flow supervision exclude the padded border. Padding cannot shrink an image. Without `--img_shape`, training uses `pad_hw` when configured, otherwise the existing 320×960 default. Cropping follows padding. The network temporarily pads to a multiple of eight internally and crops predictions back to the requested dimensions, allowing 380×1280 training and evaluation.

This HDL64E YAML uses the stored `Ti @ inverse(T0)` residuals without additional online perturbations. Its explicit scene lists include `zhixin_1f` in training and `carpark` in testing. Validation is empty, so `--val_every 0` is required.

Outputs are written to `<savemodel>/<run_name>/` and include the training log, TensorBoard events, rolling checkpoints, and the last checkpoint. TensorBoard is enabled by default for every training run and exposes each run through `/root/tf-logs/<run_name>` linking to its event directory; override the service root with `--tb_mount_root` when needed. Use `--weights ... --resume` to restore optimizer and epoch state; add `--rebuild_scheduler true` when changing the total epoch budget.

### Correspondence uncertainty

The CMRNext paper (Sections III-C, III-D, and IV-B) trains each flow model in two steps: 150 epochs with MAE, then 50 epochs of joint fine-tuning with masked negative log-likelihood (NLL). This repository follows the upstream implementation: it sums the Gaussian NLL for each axis, equivalent to a 2D Gaussian with diagonal covariance. If you already have a flow-only checkpoint, skip the first step and use that checkpoint for fine-tuning.

Each RAFT iteration predicts a displacement `(du, dv)` and two matching-error standard deviations `(sigma_u, sigma_v)`, measured in pixels at the prediction resolution. These are **not** 0–1 confidence scores or uncertainty estimates for the final extrinsic matrix. The output maps are dense, but training supervises only valid LiDAR correspondences, and calibration reads the uncertainty at the source projection of each candidate 3D point.

#### 1. Train a flow-only checkpoint with MAE

From the repository root, set `dataset.root` and the training scenes in the MID360 YAML, or override the scenes with `--train-scene-paths`. The example YAML has no validation scenes, so all commands below use `--val_every 0`. To enable validation, configure a validation split or pass `--val-scene-paths /path/to/validation_scene` and change `--val_every 0` to `--val_every 1`. Add `--dry-run` to check each command before launching CUDA.

~~~bash
python train_calibration.py \
  --config config/train_mid360_multi_extrinsic.yaml --level perturbed_t0 \
  --img_shape 576 768 --gpu 0 --gpu_count 1 --batch_size 4 --seed 42 \
  --epochs 150 --val_every 0 \
  --savemodel checkpoints --run_name flow
~~~

Without `--uncertainty`, this run uses MAE and writes `checkpoints/flow/last_iter_checkpoint.tar` for the next step.

#### 2. Fine-tune jointly with NLL

Use the same model settings, training level, and preprocessing as the flow checkpoint. If you skipped step 1, replace the `--weights` path with your existing flow-only checkpoint.

~~~bash
python train_calibration.py \
  --config config/train_hdl64e_multi_extrinsic.yaml --level perturbed_t0 \
  --img_shape 380 1280 --gpu -1 --gpu_count 2 --batch_size 4 --seed 42 \
  --weights /root/autodl-tmp/checkpoints/hdl64e_multi_380x1280_2gpu_450ep_v2/last_iter_checkpoint.tar \
  --uncertainty --epochs 50 --val_every 0 \
  --savemodel /root/autodl-tmp/checkpoints/uct  --run_name hdl64e_multi_380x1280_2gpu_450ep_v2_uct
~~~

**Do not pass `--resume` for the MAE-to-NLL transition.** The new run preserves the flow weights, initializes only the two added output channels, and starts at epoch 0 with a new optimizer and scheduler. The entire network is trainable: leave `--unc_freeze` off and keep the default `--weight_nll -1` for pure NLL. Without `--uncertainty`, training still uses the existing MAE loss.

Validation reports `val/NLL`, `val/EPE` (flow endpoint error in pixels), and `val/ECE_u` / `val/ECE_v` (how closely predicted Gaussian quantiles match observed coverage on each axis). TensorBoard also shows the uncertainty map and its valid-point-masked version. The best validation NLL checkpoint is named `checkpoint_*_nll_*.tar`; `last_iter_checkpoint.tar` always contains the most recent training state. With no validation scenes, pass `--val_every 0` and use a rolling or last checkpoint instead.

#### Resume an existing NLL run

Use the same settings and run name, but point `--weights` to that run's NLL checkpoint and add `--resume`. For example, to continue the 50-epoch run above:

~~~bash
python train_calibration.py \
  --config config/train_mid360_multi_extrinsic.yaml --level perturbed_t0 \
  --img_shape 576 768 --gpu 0 --gpu_count 1 --batch_size 4 --seed 42 \
  --weights checkpoints/flow_nll/last_iter_checkpoint.tar \
  --uncertainty --resume --epochs 50 --val_every 0 \
  --savemodel checkpoints --run_name flow_nll
~~~

`--epochs` is the **total** epoch budget, not the number of additional epochs. Keep it unchanged to restore the original OneCycleLR schedule; when extending it, pass `--rebuild_scheduler true` to start a new schedule. Continue to pass `--uncertainty` when resuming this mode.

## Evaluation examples

List checkpoints in cascade order. `--start-stage` is the stage number of the first checkpoint.

`scene` is the required subcommand for explicit scene evaluation; it selects the evaluator mode after `test.py`. Other modes use their own subcommand, such as `kitti` or `kitti-perturbed`.

### Filter matches before PnP

Use `--quantile` with `test.py scene`, `test.py kitti`, or `test.py kitti-perturbed`. The evaluator reads the model type from each checkpoint; do not pass `--uncertainty` to `test.py`. This option does not change the map-localization pipeline.

| Setting | Calibration behavior |
|---|---|
| `--quantile 1.0` (default) | Use all geometrically valid matches, even when the model predicts uncertainty. |
| `--quantile 0.75` with an NLL checkpoint | After projection and image-boundary checks, rank matches by `sigma_u + sigma_v` and retain up to the lowest-scoring 75%. |
| `--quantile < 1` with mixed checkpoints | Filter NLL stages only. Flow-only stages in the same cascade still use all valid matches. |
| `--quantile < 1` with only flow checkpoints | Use legacy random subsampling instead of uncertainty ranking. |

The retention fraction must be in `(0, 1]`. Non-finite or non-positive standard deviations are excluded during ranking. If filtering would leave fewer than 10 matches, the evaluator falls back to the unfiltered set; if that set also has fewer than 10 matches, PnP cannot run for that stage. Both the stage PnP and the final absolute-pose PnP use the same selected correspondences. This is point selection, not uncertainty weighting of the PnP+RANSAC objective. Mixed cascades must share the LiDAR feature settings (Fourier levels and use of reflectance).

To measure what filtering adds, compare the **same NLL checkpoint** with filtering off and on. A third run with the original MAE checkpoint isolates the effect of fine-tuning. Hold scenes, seed, starting stage, and preprocessing fixed, and use separate reports:

~~~bash
flow_weights=checkpoints/flow/last_iter_checkpoint.tar
nll_weights=checkpoints/flow_nll/last_iter_checkpoint.tar

for mode in flow_baseline nll_all nll_top75; do
  case "$mode" in
    flow_baseline) weights="$flow_weights"; quantile=1.0 ;;
    nll_all)       weights="$nll_weights"; quantile=1.0 ;;
    nll_top75)     weights="$nll_weights"; quantile=0.75 ;;
  esac
  python test.py scene \
    --config config/train_mid360_multi_extrinsic.yaml --level perturbed_t0 \
    --scene-paths /path/to/held_out_scene \
    --weights "$weights" --quantile "$quantile" --start-stage 1 --seed 42 --gpu 0 \
    --errors-json "evaluation_reports/uncertainty/$mode/errors.json" \
    --log-file "evaluation_reports/uncertainty/$mode/evaluation.log"
done
~~~

In `errors.json`, compare `aggregate` for translation and rotation errors, `n_frames_failed` and `failed_frames` for incomplete estimates, and `pnp_selection.stages` for candidate, retained, and fallback counts. `flow_epe` measures matching error **before** PnP filtering: for the same checkpoint at a single stage it should not depend on `--quantile`; later stages in a cascade can differ because filtering changes their input pose. Evaluate on held-out data before choosing a retention fraction: fewer matches can reduce outliers, but can also remove useful geometric coverage.

### Explicit scene evaluation

~~~bash
python test.py scene \
  --config config/train_hdl64e_multi_extrinsic.yaml \
  --level perturbed_t0 \
  --weights /root/autodl-tmp/checkpoints/hdl64e_20cm_10d/last_iter_checkpoint.tar \
  --start-stage 1 --num-workers 4 --seed 42 --gpu 1 \
  --errors-json /root/autodl-tmp/checkpoints/hdl64e_20cm_10d/errors.json \
  --log-file /root/autodl-tmp/checkpoints/hdl64e_20cm_10d/evaluation.log \
  --dry-run
~~~

Omit `--scene-paths` only when the YAML provides a non-empty `dataset.scenes.test` list.

### KITTI fixed left/right camera extrinsics

Camera `2` is the rectified left camera and camera `3` is the rectified right camera. The target camera supplies the image, intrinsics, and `Ti`; the other camera supplies the fixed physical `T0`. They must differ.

~~~bash
python test.py kitti \
  --config config/train_mid360_multi_extrinsic.yaml \
  --data-root /data/KITTI/sequences --sequences 00 \
  --target-cam 2 --nominal-cam 3 \
  --weights checkpoints/model/last_iter_checkpoint.tar \
  --start-stage 1 --num-workers 4 --seed 42 --gpu 0 \
  --errors-json evaluation_reports/kitti_fixed/errors.json \
  --log-file evaluation_reports/kitti_fixed/evaluation.log \
  --dry-run
~~~

### KITTI LiDAR-only perturbation

Run `test.py kitti-perturbed` with the KITTI test YAML to use its sequence, camera, padding, and per-axis perturbation limits. The `--level` flag belongs to scene evaluation.

~~~bash
run_dir=/root/autodl-tmp/checkpoints/hdl64e_20cm_10d
python test.py kitti-perturbed \
  --config config/test_kitti_00_lidar_perturbation.yaml \
  --weights "$run_dir/last_iter_checkpoint.tar" \
  --start-stage 1 --num-workers 4 --seed 42 --gpu 1 \
  --errors-json "$run_dir/kitti_errors.json" \
  --log-file "$run_dir/kitti_evaluation.log"
~~~

### Compare initial and predicted flow EPE across datasets

Run this after training and evaluating the checkpoint on one or more datasets. Each evaluation JSON should use the checkpoint as its first stage.

~~~bash
CUDA_VISIBLE_DEVICES=0 python test.py epe-distribution \
  --checkpoint checkpoints/model \
  --evaluation carpark=evaluation_reports/carpark/errors.json \
  --evaluation kitti=evaluation_reports/kitti/errors.json \
  --output-dir checkpoints/model/epe_distribution
~~~

To reproduce the EPE plots for the EMD carpark and KITTI 00 evaluations of `hdl64e_20cm_10d`, run this from the project root. The command reads the two saved evaluation JSON files and uses `--skip-training` to replay only the evaluation geometry.

~~~bash
run_dir=/root/autodl-tmp/checkpoints/hdl64e_20cm_10d
CUDA_VISIBLE_DEVICES=0 python test.py epe-distribution \
  --checkpoint "$run_dir" \
  --evaluation "EMD carpark=$run_dir/errors.json" \
  --evaluation "KITTI 00=$run_dir/kitti_errors.json" \
  --skip-training \
  --output-dir "$run_dir/evaluation_epe"
~~~

Initial EPE is the magnitude of the ground-truth flow on each valid source pixel, equivalent to the EPE of a zero-flow prediction. The existing test EPE measures the residual after the model predicts flow. The comparison replays the geometry with the CUDA projection kernels and reads the final pose errors from the original evaluation. The training distribution uses the checkpoint's archived scenes and preprocessing, including the loss mask. For online perturbations or random cropping, the default is one seeded draw per frame. Increase `--train-draws` to estimate that distribution with more draws.

- `initial_epe.png` shows a valid-pixel histogram and a frame-weighted ECDF. The histogram gives more weight to frames with more valid pixels.
- `evaluation_epe.png` compares the zero-flow baseline and first-stage prediction using histograms and ECDFs of per-frame mean EPE. Each evaluation contributes the same paired frames to both plots.
- `epe_vs_depth.png` plots per-frame mean initial EPE against median target-camera depth in bins of initial rotation.
- `frames.csv` records initial geometry, valid pixel counts, and available calibration and predicted EPE results per frame.
- `summary.json` includes distribution percentiles and the fraction of paired frames with lower EPE after prediction. When training replay is enabled, it also shows the test fractions above the training tail and groups pose errors and success rates by initial EPE. A frame with zero valid pixels has no EPE value. It still counts toward the evaluation completion and success rates.

Existing evaluation files with only aggregate predicted EPE contribute initial EPE and retain the archived aggregate. Training and evaluation use their respective visibility and loss masks. When interpreting depth trends, also consider the initial translation, image coverage, and the number of valid correspondences.

## Adapting to another LiDAR

Change these YAML fields to describe the point clouds that were actually generated:

| Field | Meaning |
|---|---|
| `rings` | Physical channels or virtual groups used during generation |
| `points_per_ring` | Points or emitted beams represented per ring/group |
| `vertical_fov_deg` | Minimum and maximum vertical beam angles |
| `repeated_pattern` | `true` for repeating rotary scans; `false` for non-repeating patterns such as MID360 |
| `scan_frequency_hz` | Physical scan frequency |
| `beams_per_scan` | Emitted beams in one scan period |
| `beam_rate_hz` | Must equal `beams_per_scan * scan_frequency_hz` |
| `accumulation_duration_s` | Time window already accumulated into each offline point cloud |

Also replace camera `width`, `height`, `fx`, `fy`, `cx`, `cy`, and `skew`. `preprocessing.resize_hw` controls online resize and intrinsics are scaled with the image. The loader audits acquisition values but does not accumulate point clouds online. Changing `accumulation_duration_s` therefore requires matching offline point clouds.

A rotary multi-line LiDAR normally uses `repeated_pattern: true` and one complete scan period. A non-repeating LiDAR uses `false`, its actual beam rate, and the offline accumulation window.

## Upstream, citation, and license

- Original CMRNext paper code: https://github.com/robot-learning-freiburg/CMRNext
- Project page: https://cmrnext.cs.uni-freiburg.de/
- Paper: *CMRNext: Camera to LiDAR Matching in the Wild for Localization and Extrinsic Calibration*
- arXiv: https://arxiv.org/abs/2402.00129
- IEEE T-RO: https://ieeexplore.ieee.org/document/10908048

This repository keeps the upstream [GNU GPLv3 license](LICENSE). Preserve upstream copyright and license notices when redistributing this fork. Replace `/path/to/dataset_root` and the example scenes in the YAML files with paths to your own data.
