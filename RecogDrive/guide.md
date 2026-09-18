# ReCogDrive — Inference Guide

[ICLR 2026] An InternVL3 VLM paired with a **diffusion planner** (DiT). The VLM is not
asked to emit numbers — its last hidden state is injected into a diffusion head that
generates continuous trajectories, which sidesteps format-violating and infeasible
language-space outputs. Stage 3 adds DiffGRPO reinforcement learning. 90.4 PDMS on
NAVSIM navtest for the 8B-RL model.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
RecogDrive/
├── recogdrive/                              # upstream code (xiaomi-research/recogdrive)
└── ReCogDrive_Diffusion_Planner_8B_RL.ckpt  # 537 MB — the planner ONLY
```

**Important:** that checkpoint is just the ~35M-parameter diffusion planner. The 8B VLM
backbone is a separate download and is *not* in this folder:

```bash
huggingface-cli download owl10/ReCogDrive-VLM-8B --local-dir /path/to/ReCogDrive-VLM-8B
```

The pairing is `agent.checkpoint_path` = the planner `.ckpt`, `agent.vlm_path` = the VLM
directory. Both are required.

Model zoo (PDMS on navtest): 2B-RL 90.8 · 8B-RL 90.4 · 8B-IL 86.5 · 8B-VLM-only 86.4.
The 2B-RL variant scores highest and is far lighter — worth preferring unless you
specifically need the 8B backbone.

---

## 2. Building the environment

NAVSIM is vendored in this repo, so installing the package is enough for inference:

```bash
cd $MODELS/RecogDrive/recogdrive
pip install -e .
```

Only if you also want to do VLM SFT (not needed for inference):

```bash
pip install -r internvl_chat/internvl_chat.txt
```

NAVSIM env vars, set in the eval scripts themselves but easy to export:

```bash
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/path/to/NAVSIM/dataset/maps"
export NAVSIM_EXP_ROOT="/path/to/NAVSIM/exp"
export NAVSIM_DEVKIT_ROOT="/path/to/NAVSIM/navsim-main"
export OPENSCENE_DATA_ROOT="/path/to/NAVSIM/dataset"
```

Use **numpy >= 1.26.4**. Older numpy silently corrupts the metric cache (upstream issue #10).

### Hardware requirements

The diffusion planner is only ~35M parameters (537 MB on disk) — the InternVL3 backbone
dominates. Size the GPU for the variant you pick: **2B** for `ReCogDrive-VLM-2B`, **8B**
for the 8B. Since the 2B-RL model scores highest (90.8 PDMS vs 90.4), the smaller backbone
is both cheaper and better here.

Inference reads one front-camera image through InternVL dynamic tiling at `max_num=12`, so
up to 13 448×448 tiles per frame reach the vision tower; lowering `max_num` is the first
knob if memory is tight. The eval scripts default to `--nproc_per_node=8` and set
`CUDA_LAUNCH_BLOCKING=1` — drop both for a single-GPU run.

---

## 3. Which script to run

```bash
cd $MODELS/RecogDrive/recogdrive/scripts
sh evaluation/run_recogdrive_agent_pdm_score_evaluation_8b.sh
# or the 2B variant:
sh evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh
```

Edit these before running:

```bash
CHECKPOINT="$MODELS/RecogDrive/ReCogDrive_Diffusion_Planner_8B_RL.ckpt"
agent.vlm_path='/path/to/ReCogDrive-VLM-8B'
```

The script wraps `torchrun --nproc_per_node=8` over
`$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_recogdrive.py`. Drop it to
`--nproc_per_node=1` for a single-GPU run.

Agent flags worth knowing:

| Flag | Meaning |
| --- | --- |
| `agent.cam_type='single'` | front camera only (what the released ckpts use) |
| `agent.grpo=False` | inference mode, no RL rollout |
| `agent.cache_hidden_state=False` | run the VLM online; `True` reads cached hidden states |
| `agent.vlm_type="internvl"` | backbone family |
| `agent.dit_type="small"` | diffusion planner size |
| `agent.sampling_method="ddim"` | DDIM sampler |

Key source files:

| File | Role |
| --- | --- |
| `navsim/agents/recogdrive/recogdrive_agent.py` | `ReCogDriveAgent`: `forward()`, `compute_trajectory()` |
| `navsim/agents/recogdrive/recogdrive_features.py` | feature builder + the prompt |
| `navsim/agents/recogdrive/recogdrive_diffusion_planner.py` | action head |
| `navsim/agents/recogdrive/recogdrive_backbone.py` | InternVL wrapper |

---

## 4. Preferred input type

**Real images — NAVSIM / nuPlan.** That is the only harness wired up in this release.

The paper reports Bench2Drive (CARLA) closed-loop numbers and there is a Bench2Drive-Traj /
Bench2Drive-QA training dataset, but the repo's TODO list explicitly still has
"Release Bench2Drive, DriveLM, NAVSIM2.0, Drivebench evaluation frameworks" **unchecked**.
No CARLA agent ships here.

At inference the model reads exactly **one image: the current front camera (`cam_f0`)**,
loaded through InternVL's dynamic tiling (`load_image(..., max_num=12)`), i.e. up to 12
448×448 tiles plus a thumbnail. `get_sensor_config()` requests frames 0–3 of all sensors,
but only `cameras[-1].cam_f0` is used.

---

## 5. Building the inference payload

Two-stage: a text prompt + one image goes to the VLM, then the VLM's **last hidden state**
plus a numeric state vector goes to the diffusion planner.

### Stage A — feature builder

```python
{
  "history_trajectory":   Tensor [4, 3],   # first 4 ego poses (x, y, heading)
  "high_command_one_hot": Tensor [3],      # turn left / go straight / turn right
  "status_feature":       Tensor [7],      # [command_onehot(3), ego_velocity(2), ego_acceleration(2)]
  "image_path_tensor":    Tensor [L],      # the cam_f0 path encoded as ord() codepoints
}
```

That last one is a quirk worth flagging: the image path is passed through the batch as a
tensor of character ordinals and decoded later by `_decode_paths_from_tensor()`. It is a
workaround for NAVSIM's tensor-only feature dict — not something you need to imitate in a
custom script.

With `cache_hidden_state=True` the builder runs the VLM itself and returns
`last_hidden_state` instead of `image_path_tensor`.

### Stage B — the prompt

Built verbatim in both `recogdrive_features.py` and `recogdrive_agent.py`:

```
<image>
As an autonomous driving system, predict the vehicle's trajectory based on:
1. Visual perception from front camera view
2. Historical motion context (last 4 timesteps):   - t-3: (x, y, h)   - t-2: (...)   - t-1: (...)   - t-0: (...)
3. Active navigation command: [GO STRAIGHT]
Output requirements:
- Predict 8 future trajectory points
- Each point format: (x:float, y:float, heading:float)
- Use [PT, ...] to encapsulate the trajectory
- Maintain numerical precision to 2 decimal places
```

Numbers are formatted to 2 decimals (`format_number`). Commands map as
`['turn left', 'go straight', 'turn right']` by one-hot index, upper-cased in the prompt.

The "output requirements" block is somewhat vestigial — the generated *text* is discarded.
What matters is `outputs.hidden_states[-1]`. Keep the prompt identical anyway, since the
planner was trained against the hidden states this exact prompt produces.

### Stage C — the planner

```python
input_state = cat([status_feature(7), history_trajectory.flatten(12)], dim=1)   # -> [B, 19]

action_inputs = BatchFeature({
    "state":          input_state,
    "his_traj":       history_trajectory.flatten(),
    "status_feature": status_feature,
})
pred = self.action_head.get_action(last_hidden_state, action_inputs)
# pred["pred_traj"] -> [B, 8, 3]
```

---

## 6. Outline for a custom script

```python
import os, torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.agents.recogdrive.recogdrive_agent import ReCogDriveAgent
from navsim.agents.recogdrive.recogdrive_features import format_number
from internvl_chat.internvl.train.dataset import load_image     # InternVL tiling helper

MODELS = os.environ["MODELS"]

agent = ReCogDriveAgent(
    trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
    checkpoint_path=f"{MODELS}/RecogDrive/ReCogDrive_Diffusion_Planner_8B_RL.ckpt",
    vlm_path="/path/to/ReCogDrive-VLM-8B",
    cam_type="single", grpo=False, cache_hidden_state=False,
    vlm_type="internvl", dit_type="small", sampling_method="ddim",
)
agent.initialize()
agent.eval().cuda()

# --- your data ---
front_image = "/abs/path/front.jpg"
history = torch.tensor([[x0,y0,h0],[x1,y1,h1],[x2,y2,h2],[x3,y3,h3]])   # oldest -> newest
cmd = torch.tensor([0., 1., 0.])            # go straight
vel = torch.tensor([7.4, 0.0])
acc = torch.tensor([0.2, 0.0])
status = torch.cat([cmd, vel, acc])         # [7]

# --- VLM forward ---
pixel_values = load_image(front_image, max_num=12).cuda()
num_patches_list = [pixel_values.shape[0]]

hist_str = ' '.join(
    f'   - t-{3-j}: ({format_number(history[j,0].item())}, '
    f'{format_number(history[j,1].item())}, {format_number(history[j,2].item())})'
    for j in range(4)
)
prompt = ("<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
          "1. Visual perception from front camera view\n"
          f"2. Historical motion context (last 4 timesteps):{hist_str}\n"
          "3. Active navigation command: [GO STRAIGHT]"
          "\nOutput requirements:\n- Predict 8 future trajectory points\n"
          "- Each point format: (x:float, y:float, heading:float)\n"
          "- Use [PT, ...] to encapsulate the trajectory\n"
          "- Maintain numerical precision to 2 decimal places")

with torch.no_grad():
    out = agent.backbone(pixel_values, [prompt], num_patches_list=num_patches_list)
    h = out.hidden_states[-1]                        # [1, L, D]

# --- diffusion planner ---
from transformers.feature_extraction_utils import BatchFeature
state = torch.cat([status.cuda().unsqueeze(0), history.reshape(1, -1).cuda()], dim=1)
ai = BatchFeature({"state": state, "his_traj": history.reshape(1,-1).cuda(),
                   "status_feature": status.cuda().unsqueeze(0)})
with torch.no_grad():
    traj = agent.action_head.get_action(h, ai)["pred_traj"]   # [1, 8, 3]
```

Match dtypes to `model_dtype` (bf16 for the released checkpoints) before calling the
action head — it does not cast for you.

---

## 7. Gotchas

- The `.ckpt` here is the planner alone. Downloading only this file and expecting a working
  model is the most common mistake with this repo.
- numpy < 1.26.4 corrupts the metric cache. Check this first if PDMS looks wrong.
- The eval script sets `CUDA_LAUNCH_BLOCKING=1`, which is slow. Remove it once things run.
- Output is 8 waypoints; `TrajectorySampling` in NAVSIM expects 4 s at 2 Hz.
- Prefer the **2B-RL** variant unless you need the 8B backbone — same-or-better PDMS
  (90.8) at a quarter the size.
