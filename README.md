# RGDepth

**Learning Reliable Geometry for Self-Supervised Monocular Depth Estimation in Adverse Conditions**

This repository contains the PyTorch code for training and evaluating RGDepth on the front camera of nuScenes. The same checkpoint supports single-frame and two-frame prediction.

- [Setup](#setup)
- [Prepare nuScenes](#prepare-nuscenes)
- [Training](#training)
- [Evaluation](#evaluation)
- [Prediction on your own images](#prediction-on-your-own-images)

## Setup

Run the commands below in Bash on Linux. Training uses one NVIDIA GPU. You can run prediction and evaluation on CPU with `--device cpu`.

```bash
git clone https://github.com/hiliujian/RGDepth.git
cd RGDepth

conda create -n rgdepth python=3.8 pip=24.3.1 -y
conda activate rgdepth
python -m rgdepth.setup

python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Run all remaining commands from the repository root. The setup script fetches and verifies the pinned [Syn2RealDepth](https://github.com/DavidYan2001/Synthetic2Real-Depth/tree/b2a776be6cca4be64c69300451d6f22081f2c403) source. If you downloaded the GitHub ZIP, extract it and start with `conda create` inside the extracted directory.

## Prepare nuScenes

### 1. Download the data

Download the [nuScenes trainval split](https://www.nuscenes.org/nuscenes), including the metadata, maps, front-camera images, camera sweeps and top LiDAR scans. Place them under `trainval/`. The dataset root is the directory **containing** `trainval/`.

For training, also download the [md4all translated images](https://github.com/md4all/md4all#nuscenes) and extract the night and rain folders as shown below. If `train_samples_dynamic.json` is absent, the loader reconstructs the filtered split in memory.

```text
nuscenes/
└── trainval/
    ├── v1.0-trainval/
    ├── maps/
    ├── samples/
    │   ├── CAM_FRONT/
    │   └── LIDAR_TOP/
    ├── sweeps/CAM_FRONT/
    └── translated/
        ├── night/
        │   ├── samples/CAM_FRONT/
        │   └── sweeps/CAM_FRONT/
        └── rain/
            ├── samples/CAM_FRONT/
            └── sweeps/CAM_FRONT/
```

### 2. Set the paths

Replace the example paths with absolute paths on your machine. Choose a new output directory outside the dataset. The scripts create their own output folders and refuse to overwrite an existing stage.

```bash
export CUDA_VISIBLE_DEVICES=0
export NUS=/path/to/nuscenes
export RUN="$PWD/../rgdepth-run"
```

If you already have a trained student, skip to [Evaluation](#evaluation). Evaluation only needs the original nuScenes files and your student checkpoint.

### 3. Download the training checkpoints

Training starts from the [Syn2RealDepth nuScenes checkpoints](https://drive.google.com/drive/folders/1Z95Q8m5z4g_9JdYxrOw-VPg2umGWgv1J). Set `RELEASE` to the folder containing the following eight files. Model weights are distributed separately from the code.

```text
daytime_encoder.pth       teacher_encoder.pth
daytime_depth.pth         teacher_depth.pth
daytime_pose_encoder.pth  teacher_pose_encoder.pth
daytime_pose.pth          teacher_pose.pth
```

```bash
export RELEASE=/path/to/checkpoints/nuScenes
```

The complete list of required files and directories is in [configs/assets.json](configs/assets.json).

## Training

Run the following stages in order. To run the entire sequence with one command, use `python -m rgdepth.train all` in a fresh run directory.

### 1. Prepare the training and validation splits

```bash
python -m rgdepth.train prepare
```

This checks the inputs, writes the split manifests to `$RUN/manifests`, prepares the initialization weights in `$RUN/init` and builds the validation cache in `$RUN/cache`. Keep this cache for subsequent evaluations.

### 2. Train the local reference

```bash
python -m rgdepth.train local
```

This runs the Syn2RealDepth real-adaptation stage and saves each checkpoint in `$RUN/local/models/weights_<epoch>`. The script evaluates epochs 0 through 9 with standard flip post-processing. The scoring command uses `$RUN/eval/local_E4/accuracy.csv` as its fixed reference.

### 3. Train with Geometry-Aware Representation Learning (GARL)

```bash
python -m rgdepth.train garl
```

This starts from the same initialization as the local reference. Checkpoints are saved in `$RUN/garl/models/`. Each epoch produces a separate evaluation in `$RUN/eval/garl_E<epoch>/`.

### 4. Run Consistency-Guided Depth Refinement (CGDR)

```bash
python -m rgdepth.train cgdr
```

The script ranks all GARL checkpoints, selects the highest joint score and refines the shared decoder. It saves the final checkpoint in `$RUN/student/`, evaluates both inference modes and writes the ranking to `$RUN/scores.json`.

## Evaluation

### 1. Select a checkpoint

Set `WEIGHTS` to a directory containing `encoder.pth`, `depth.pth`, `pose_encoder.pth` and `pose.pth`. After training, use the following path. For a downloaded checkpoint, replace it with the folder containing those files.

```bash
export WEIGHTS="$RUN/student"
```

### 2. Build the validation cache if needed

Skip this step if you already ran `python -m rgdepth.train prepare`. For evaluation alone, run the following commands in a fresh run directory.

```bash
python -m rgdepth.prepare --data "$NUS" --output "$RUN/manifests"
python -m rgdepth.cache --data "$NUS" \
    --manifest "$RUN/manifests/validation.json" --output "$RUN/cache"
```

### 3. Evaluate single-frame and two-frame depth

Each command evaluates both input settings at the original depth scale with flip post-processing. Use `proper` for the full RGDepth setting with four sampling origins or `ordinary` for standard flip post-processing. Choose a new output directory for each evaluation.

```bash
python -m rgdepth.evaluate --weights "$WEIGHTS" --cache "$RUN/cache" \
    --tag RGDepth --mode proper --output "$RUN/check/full"

python -m rgdepth.evaluate --weights "$WEIGHTS" --cache "$RUN/cache" \
    --tag RGDepth --mode ordinary --output "$RUN/check/standard"
```

### 4. Read the results

Open `accuracy.csv` in each output directory. The `single` rows use only the current image. The `multi` rows also use the preceding image. Results are grouped by clear daytime, night and rainy daytime. Rainy nights belong to the night group.

The columns `abs_rel`, `sq_rel`, `rmse` and `a1` report AbsRel, SqRel, RMSE and δ₁. Lower is better for the three errors. Higher is better for δ₁, which is stored as a fraction. See `weather_detail.csv` for finer weather groups and `single.npy` and `multi.npy` for per-image metrics.

If you trained the local reference, compare both evaluations with the same reference checkpoint.

```bash
python -m rgdepth.score --reference "$RUN/eval/local_E4/accuracy.csv" \
    --tag local_E4 --mode ordinary \
    "$RUN/check/full/accuracy.csv" "$RUN/check/standard/accuracy.csv"
```

The joint score averages the relative improvements of the four metrics within each weather group, then weights weather groups and input settings equally. Higher scores are better.

## Prediction on your own images

Use the same `WEIGHTS` directory as for evaluation. The example below uses an original 1600 × 900 nuScenes front-camera image.

```bash
python -m rgdepth.predict --weights "$WEIGHTS" --image current.jpg \
    --light day --mode proper --output "$RUN/predictions/single.npy"
```

For two-frame prediction, provide the preceding frame from the same camera.

```bash
python -m rgdepth.predict --weights "$WEIGHTS" --image current.jpg \
    --previous previous.jpg --light day --mode proper \
    --output "$RUN/predictions/paired.npy"
```

Use `--light night` for nighttime images. For a different camera or resolution, pass `--camera /path/to/intrinsics.json` with a 3 × 3 matrix at the original image resolution, following [configs/front.json](configs/front.json). Each prediction is a 320 × 576 NumPy depth map in meters.
