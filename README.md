# DFMGNet: RGB-D Camouflaged Object Detection With Mamba Fusion and Dynamic Frequency-aware Refinement

Official PyTorch implementation of **DFMGNet** for RGB-D camouflaged object detection.

[Downloads](#downloads) · [Inference](#inference) · [Evaluation](#evaluation)

## Downloads

| Resource | Link | Extraction code |
| --- | --- | --- |
| DFMGNet model checkpoints (`checkpoints/`) | [Baidu Netdisk](https://pan.baidu.com/s/1ds41nrxrOxRTu8ZK2Cii1w?pwd=dyks) | `dyks` |
| Prediction maps (`COD_result/`) | [Baidu Netdisk](https://pan.baidu.com/s/1-gvenOjBPWlmTWG_SqoAmA?pwd=8wuy) | `8wuy` |

- **Inference.** Place the downloaded `checkpoints/` directory in the repository root. `test.py` loads `./checkpoints/ckpt/DFMG_epoch_best.pth`.
- **Evaluation.** Place the downloaded `COD_result/` directory under `./final/` so the dataset directories are directly under `./final/COD_result/`. You can also pass a different location with `eval.py --pred_root`.

## Framework Overview

Two PVT-v2-b5 backbones encode the RGB image and depth map. Mamba-Guided Attention Fusion (MGAF) combines the two streams, Frequency-Aware Multi-scale Enhancement (FAME) refines high-frequency features, and the iterative decoder produces object predictions and auxiliary edge maps.

<p align="center">
  <img src="figs/overview.jpg" alt="DFMGNet Architecture" width="90%">
</p>

## Qualitative Results

<p align="center">
  <img src="figs/result.jpg" alt="Qualitative comparison of camouflaged object predictions" width="90%">
</p>

## Setup

Run the commands below from the repository root. For training and inference, use a CUDA-enabled GPU and install matching CUDA builds of PyTorch and torchvision. The Mamba modules also require `selective_scan_cuda_core` and a `selective_scan` package that exports `selective_scan_fn`.

```bash
python -m pip install numpy opencv-python pillow tqdm tensorboardX einops timm matplotlib onnx fvcore
```

## Dataset Preparation

Place `Data/` alongside `DFMGNet/` to use the paths in the examples below. Use grayscale depth maps.

```text
├── DFMGNet/
└── Data/
    └── COD/
        ├── train/          # RGB/, depth/, GT/, Edge/
        └── test/
            ├── CAMO/       # RGB/, depth/, GT/
            ├── CHAMELEON/  # RGB/, depth/, GT/
            ├── COD10K/     # RGB/, depth/, GT/
            └── NC4K/       # RGB/, depth/, GT/
```

## Training

To initialize both backbone branches, place `pvt_v2_b5.pth` in `./pretrain/` and pass it with `--load`. [PVT project and pretrained weights](https://github.com/whai362/PVT)

```bash
python train.py \
  --epoch 80 \
  --lr 1e-4 \
  --batchsize 7 \
  --trainsize 384 \
  --load ./pretrain/pvt_v2_b5.pth \
  --rgb_root ../Data/COD/train/RGB/ \
  --depth_root ../Data/COD/train/depth/ \
  --gt_root ../Data/COD/train/GT/ \
  --edge_root ../Data/COD/train/Edge/ \
  --save_path ./checkpoints/ckpt/
```

## Inference

With the DFMGNet checkpoint in place, run inference on CAMO, CHAMELEON, COD10K, and NC4K.

```bash
python test.py --gpu_id 0 --test_path ../Data/COD/test/
```

`test.py` saves predictions to `./final/COD_result/<dataset>/` and edge maps to `./final/COD_result/<dataset>/edge/`.

## Evaluation

Evaluate the downloaded prediction maps or your own predictions against the ground-truth masks in `../Data/COD/test/<dataset>/GT/`.

```bash
python -m pip install numpy opencv-python tqdm scipy pandas openpyxl
python eval.py --gt_root ../Data/COD/test/ --pred_root ./final/COD_result/
```

The script prints the metrics and writes `COD_Evaluation_Results.xlsx` to the repository root.
