# VLA Inference Guide

Practical inference guides for nine state-of-the-art vision-language-action models for
autonomous driving. Each guide covers how to build the environment, which script to run,
what input the model expects, and how to construct the inference payload — written against
the actual upstream source, not the papers.

**Inference only.** Training and fine-tuning are out of scope.

## Layout

Every model gets a directory containing its guide and the upstream inference code:

```
<Model>/
├── guide.md        # how to run it
└── <code>/         # upstream inference repository
```

## The models

| Model | Venue | Input | Code |
| --- | --- | --- | --- |
| [Alpamayo-1.5-10B](Alpamayo-1.5-10B/guide.md) | NVIDIA | real images (PhysicalAI-AV, 4-cam) | vendored |
| [AutoVLA](AutoVLA/guide.md) | NeurIPS 2025 | real images (nuPlan/NAVSIM, nuScenes) | submodule |
| [CoWorld-VLA](CoWorld-VLA/guide.md) | arXiv 2026 | real images (NAVSIM, 1 cam) | vendored |
| [MindDrive](MindDrive/guide.md) | ECCV 2026 | CARLA (Bench2Drive, 6-cam) | vendored |
| [OpenDriveVLA-0.5B](OpenDriveVLA-0.5B/guide.md) | AAAI 2026 | real images (nuScenes, via UniAD) | vendored |
| [ORION](Orion/guide.md) | ICCV 2025 | CARLA (Bench2Drive, 6-cam) | vendored |
| [Orion-Lite](Orion-Lite/guide.md) | CVPRW 2026 | CARLA (Bench2Drive, 6-cam) | submodule |
| [ReCogDrive](RecogDrive/guide.md) | ICLR 2026 | real images (NAVSIM, 1 cam) | vendored |
| [SimLingo](simlingo/guide.md) | CVPR 2025 | CARLA (Bench2Drive, vision-only) | vendored |

## Getting the code

Two directories are pinned submodules rather than copies, because their licenses do not
grant redistribution rights (AutoVLA is academic-use, non-transferable; Orion-Lite ships
no license). Clone recursively:

```bash
git clone --recursive https://github.com/Yuan-paper-project/vlainferenceguide.git
```

Already cloned? `git submodule update --init --recursive`

## Weights

**No model weights are in this repo.** Every guide lists where to download its checkpoints.
Keep them on separate storage and point the guides at it:

```bash
export MODELS=/path/to/your/models   # the directory holding the downloaded weights
```

Each guide writes absolute paths as `$MODELS/...`.

## Licensing

The vendored directories keep their upstream `LICENSE` files and remain under those terms
(Apache 2.0 in each case). The guides themselves are original work.
