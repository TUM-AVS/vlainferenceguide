# MindDrive — Inference Guide

[ECCV 2026] ORION's successor. One LLM carries **two LoRA adapter sets**: a *Decision
Expert* that reasons about the scene and picks a discrete linguistic driving decision, and
an *Action Expert* that maps that decision to a trajectory. Because exploration happens
over a finite set of language decisions rather than a continuous action space, online RL
(PPO) becomes tractable. 80.59 DS / 58.26% SR on Bench2Drive with the 3B model — better
than the 7B ORION teacher at a fraction of the size.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
MindDrive/
├── MindDrive/                              # upstream code (xiaomi-mlab/MindDrive)
├── minddrive_rltrain.pth                   # 6.2 GB  — 0.5B model, RL-trained
├── minddrive_3b_rltrain.pth                # 28 GB   — 3B model, RL-trained
├── llava-qwen2-0.5b/                       # 2D LLM weights for the 0.5B variant
├── llava-qwen2.5-3b/                       # 2D LLM weights for the 3B variant
├── llava-qwen2-0.5b-eva02_petr_proj.pth    # 1.3 GB vision encoder + projector (0.5B)
└── llava-qwen2.5-3b-eva02_petr_proj.pth    # 1.3 GB vision encoder + projector (3B)
```

Everything needed is present — unlike ORION, you do not have to fetch the vision
encoder separately.

| Variant | Weights | LLM dir | L2 2s | DS | SR |
| --- | --- | --- | --- | --- | --- |
| MindDrive-0.5B | `minddrive_rltrain.pth` | `llava-qwen2-0.5b` | 0.69 | 78.04 | 55.09 |
| MindDrive-3B | `minddrive_3b_rltrain.pth` | `llava-qwen2.5-3b` | **0.66** | **80.59** | **58.26** |

The configs expect these under a `ckpts/` directory relative to the repo, named
`./Bench2DriveZoo/ckpts/llava-qwen2-0.5b` (0.5B) and
`./Bench2DriveZoo/ckpts/llava-qwen2.5-3b` (3B). Link them:

```bash
cd $MODELS/MindDrive/MindDrive
mkdir -p ckpts
ln -s $MODELS/MindDrive/llava-qwen2-0.5b   ckpts/
ln -s $MODELS/MindDrive/llava-qwen2.5-3b   ckpts/
ln -s $MODELS/MindDrive/*eva02_petr_proj.pth ckpts/
```

Then fix `llm_path` at the top of whichever infer config you use — it is hard-coded to
`./Bench2DriveZoo/ckpts/...` (line ~164–168).

---

## 2. Building the environment

Python 3.8 is a hard requirement ("should be strictly followed" per `docs/INSTALL.md`).

```bash
conda create -n MindDrive python=3.8 -y
conda activate MindDrive
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit

pip install torch==2.4.1+cu118 torchvision==0.19.1+cu118 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118

export PATH=YOUR_GCC_PATH/bin:$PATH
export CUDA_HOME=YOUR_CUDA_PATH/
pip install ninja packaging

cd $MODELS/MindDrive/MindDrive
pip install -v -e .
pip install -r requirements.txt
```

Also grab the Bench2DriveZoo backbone weights into `ckpts/`:
`resnet50-19c8e357.pth` and `r101_dcn_fcos3d_pretrain.pth` (links in `docs/INSTALL.md`).

### CARLA 0.9.15

```bash
mkdir -p /home/carla && cd /home/carla
wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz
tar -xvf CARLA_0.9.15.tar.gz
cd Import && wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/AdditionalMaps_0.9.15.tar.gz
cd .. && bash ImportAssets.sh
export CARLA_ROOT=/home/carla
echo "$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg" \
  >> YOUR_CONDA_PATH/envs/MindDrive/lib/python3.8/site-packages/carla.pth
```

### Hardware requirements

CARLA 0.9.15 ships **x86_64 Linux binaries only**, so closed-loop evaluation needs an
x86_64 host with a GPU that can drive both the simulator and the model. Size the GPU for
the variant you pick — 6.2 GB of weights for the 0.5B, 28 GB for the 3B — plus headroom
for CARLA's own rendering. Open-loop inference has no simulator requirement.

---

## 3. Which script to run

### Closed-loop (CARLA / Bench2Drive) — the primary path

Link this repo into Bench2Drive, per `docs/EVAL_IN_CARLA.md`:

```bash
cd Bench2Drive/leaderboard
mkdir team_code
ln -s $MODELS/MindDrive/MindDrive/team_code/* ./team_code
cd ..
ln -s $MODELS/MindDrive/MindDrive ./
```

Then in Bench2Drive's eval scripts:

```bash
GPU_RANK=0
TEAM_AGENT=team_code/minddrive_b2d_agent.py
TEAM_CONFIG=adzoo/minddrive/configs/minddrive_qwen25_3B_infer.py+$MODELS/MindDrive/minddrive_3b_rltrain.pth
```

As in ORION, `setup()` splits `path_to_conf_file` on `+` into config path and checkpoint
path (an optional third `+` field is a save name).

### Open-loop

```bash
cd $MODELS/MindDrive/MindDrive
python adzoo/minddrive/test.py \
    adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py \
    $MODELS/MindDrive/minddrive_rltrain.pth \
    --eval bbox
```

`test.py` takes positional `config checkpoint`, plus `--json_dir`, `--out`, `--eval`,
`--show`, `--seed`, `--local-rank`.

### Configs

| Config | Use |
| --- | --- |
| `minddrive_qwen2_05B_infer.py` | 0.5B inference |
| `minddrive_qwen25_3B_infer.py` | 3B inference |
| `minddrive_qwen2_05B_lora_rollout.py` | 0.5B RL rollout collection |
| `minddrive_qwen25_3B_lora_rollout.py` | 3B RL rollout collection |

(`*_train_stage{1,2,3}.py` and `minddrive_rl_ppo_train*.py` are training-only.)

---

## 4. Preferred input type

**CARLA.** Bench2Drive end to end, same as ORION.

- Trained on **Chat-B2D-plus** — the ORION Chat-B2D dataset extended with per-frame
  meta-action VQA
- Headline metrics are CARLA closed-loop
- The RL stage literally requires a live CARLA simulator to collect rollouts

`rl_projects/` contains its own vendored `leaderboard/` and `scenario_runner/`, and
`team_code/carla_env/` wraps the simulator. This model is built around CARLA.

Camera rig: the same **6 cameras** as ORION — `CAM_FRONT`, `CAM_FRONT_LEFT`,
`CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`.

---

## 5. Building the inference payload

`team_code/minddrive_b2d_agent.py::run_step()` is a direct descendant of ORION's agent, so
the per-tick `results` dict is the **same contract documented in [`Orion/README.md`](../Orion/) §5**:

```python
results = {
  "img":           [6 images in CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT order],
  "lidar2img":     np.stack(6 x 4x4),
  "lidar2cam":     np.stack(6 x 4x4),
  "cam_intrinsic": [lidar2img @ inv(lidar2cam) per cam],
  "can_bus":       np.zeros(18),        # same layout and sign flips as ORION
  "command":       ..., "ego_fut_cmd": ...,
  "ego_pose": ..., "ego_pose_inv": ..., "lidar2ego": ...,
  "l2g_r_mat": ..., "l2g_t": ...,
  "timestamp": step / 20, "frame_idx": step,
  "box_type_3d": get_box_type('LiDAR')[0],
  "img_shape" / "ori_shape" / "pad_shape": ...,
}
```

The `lidar2img` and `lidar2cam` matrices for the Bench2Drive rig are **hard-coded** in the
agent (lines ~114–168) — handy if you need the exact numbers, and a thing to replace if
you change the rig.

The `can_bus` sign conventions (negated y, negated angular velocity, `ego_theta =
-compass + π/2`) carry over unchanged from ORION. See that document for the full index
table.

What is different from ORION: the LLM runs with two LoRA adapter sets. The Decision Expert
emits a discrete linguistic meta-action; the Action Expert conditions on it to produce
`ego_fut_preds`. The payload you assemble is the same — the branching is internal.

A separate `pid_controller_de.py` sits alongside `pid_controller.py` for the
decision-expert control path.

---

## 6. Outline for a custom script

Open-loop, using the mmdet3d machinery:

```python
import os
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset, build_dataloader

cfg = Config.fromfile('adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py')
cfg.model.pretrained = None
# point llm_path at your local copy before building
cfg.model.tokenizer = f"{os.environ['MODELS']}/MindDrive/llava-qwen2-0.5b"
cfg.model.lm_head   = cfg.model.tokenizer

model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
load_checkpoint(model, f"{os.environ['MODELS']}/MindDrive/minddrive_rltrain.pth",
                map_location='cpu')
model = MMDataParallel(model.cuda().eval(), device_ids=[0])

loader = build_dataloader(build_dataset(cfg.data.test), samples_per_gpu=1,
                          workers_per_gpu=1, dist=False, shuffle=False)
for data in loader:
    with torch.no_grad():
        out = model(return_loss=False, rescale=True, **data)
    traj = out[0]['pts_bbox']['ego_fut_preds']
```

For a custom **closed-loop** agent, subclass `MinddriveAgent` from
`team_code/minddrive_b2d_agent.py`, override `sensors()` and `tick()`, and leave
`run_step()`'s `results` construction intact. Supply correct `lidar2img`/`lidar2cam` and
`can_bus` and everything else follows.

---

## 7. Gotchas

- `llm_path` is hard-coded to `./Bench2DriveZoo/ckpts/...` in every config. Fix it or
  create that exact directory structure; a wrong path fails late, during model build.
- Pair the right checkpoint with the right LLM dir. `minddrive_3b_rltrain.pth` with
  `llava-qwen2-0.5b` will load partially and then misbehave.
- `docs/TRAIN_EVAL.md` documents BEVFormer/UniAD/VAD baselines inherited from
  Bench2DriveZoo, **not** MindDrive itself. Use the configs in `adzoo/minddrive/` for this
  model.
- CARLA 0.9.15 is x86_64-only — no closed-loop on aarch64.
- `python3.8` strictly; the vendored `mmcv` will not build on newer Python.
- `clear.py` and `team_code/clean_carla.sh` exist to clean up orphaned CARLA processes
  between runs. You will want them.
