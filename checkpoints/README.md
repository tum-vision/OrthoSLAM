# Checkpoints

OrthoSLAM uses published weights. The
[manifest](manifest.json) records the SHA-256 digest of each benchmark weight file.
The download script stores weights in the PyTorch cache by default and checks
their digests.

| Weights | Used by | Download |
| --- | --- | --- |
| FlexGlue | OrthoSLAM, Kume (FlexGlue), and ORB-SLAM3 map alignment | [flexglue.pth](https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue.pth) |
| DINOv2 ViT-L/14 | OrthoSLAM map retrieval | [dinov2_vitl14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) |
| RoMa v2 | OrthoSLAM retrieval verification (Turbo), first-pose fitting (Fast), and baseline map matching (Turbo) | [romav2.pt](https://github.com/Parskatt/RoMaV2/releases/download/weights/romav2.pt) |
| RoMa v2.0.1 | OrthoTrack global search (Base), Precise matching, and Turbo anchors for DROID-SLAM and DPVO | [romav2.0.1.pt](https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt) |
| DROID-SLAM | DROID-SLAM visual odometry | [droid.pth](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view) |
| DPVO | DPVO visual odometry | [models.zip](https://drive.google.com/file/d/1dRqftpImtHbbIPNBIseCv9EvrlHEnjhX/view), containing dpvo.pth |
| VGGT-1B | VGGT-SLAM 2.0 | [model.pt](https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt) |

RoMa v2 uses one checkpoint per version. Turbo, Fast, Base, and Precise
are inference presets. Use the
[pinned RoMa v2 source](https://github.com/Parskatt/RoMaV2/tree/7151f3846ad0c89c213afb6803966484a6dd76e0)
for OrthoSLAM and the [pinned OrthoTrack checkout](../baselines/README.md)
for OrthoTrack.

After installing PyTorch and torchvision from the main README, use
`scripts/install_roma.py` to install RoMa v2 for OrthoSLAM retrieval and
the reconstruction baselines. It adjusts the dependency declarations for
Python 3.10 and torchvision 0.21 while keeping the pinned model code.

```sh
python scripts/install_roma.py
python checkpoints/fetch.py flexglue dinov2 roma
python checkpoints/fetch.py roma_orthotrack
python checkpoints/fetch.py --directory checkpoints vggt
python checkpoints/fetch.py --verify --directory /path/to/weights droid dpvo
```

Pass the DROID-SLAM, DPVO, or VGGT weights to the corresponding baseline
runner with `--checkpoint`. Follow the [baseline setup](../baselines/README.md)
for the remaining upstream assets and environments.

The retrieval index fits a VLAD vocabulary from pretrained features of
the target DOP. Build it with `scripts/experiments/startup.py --index-only`.
The index is specific to the orthophoto and camera geometry.

The checkpoint licenses remain those of the original releases.
