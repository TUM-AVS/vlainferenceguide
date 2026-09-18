# AutoVLA — Inference Guide

[NeurIPS 2025] A Qwen2.5-VL-3B based VLA with adaptive chain-of-thought and *physical
action tokenization*: trajectories are discretized into a learned codebook and emitted
autoregressively as tokens, so one generate() call produces both the reasoning text and
the trajectory.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
AutoVLA/
├── AutoVLA/                  # upstream code (ucla-mobility/AutoVLA)
├── AutoVLA_PDMS_89.ckpt      # 16 GB — LoRA already merged, PDMS 89 on navtest
└── README.md
```

The checkpoint is **pre-merged**, so evaluate with `LORA=false`. You do not need to apply
a PEFT adapter.

---

## 2. Building the environment

```bash
cd $MODELS/AutoVLA/AutoVLA
conda env create -f environment.yml
conda activate autovla
pip install -e . --no-warn-conflicts
bash install.sh

# NAVSIM devkit is vendored in-repo
cd navsim
pip install -e . --no-warn-conflicts
```

Required environment variables (NAVSIM will not start without them):

```bash
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/path/to/nuplan/maps"
export NAVSIM_EXP_ROOT="/path/to/AutoVLA/navsim/exp"
export NAVSIM_DEVKIT_ROOT="/path/to/AutoVLA/navsim"
export OPENSCENE_DATA_ROOT="/path/to/AutoVLA/dataset/nuplan"
```

Base VLM weights (Qwen2.5-VL-3B-Instruct) are fetched separately:

```bash
bash scripts/download_qwen.sh
```

Only the 3B model matters for inference — the 72B is the offline CoT *annotation* model
used to build training data, skip it.

nuScenes preprocessing needs `nuscenes-devkit`, which conflicts with the main env. Use the
separate `environment_nusc_preprocess.yml` env for that step only.

### Hardware requirements

`AutoVLA_PDMS_89.ckpt` is **16 GB** and sits on top of the Qwen2.5-VL-3B backbone, so fp32
loading needs a large card. Load in **bf16/fp16** and a 24 GB GPU is comfortable. Each
camera is fed as a 4-frame video, so vision token count — and therefore peak memory —
scales with `min_pixels`/`max_pixels` in the config; lower them if you are tight.

Skip the 72B annotation model entirely for inference; it is training-data machinery and
would dominate the hardware budget for no benefit.

---

## 3. Which script to run

Two inference paths, depending on the benchmark.

### nuPlan / NAVSIM (closed-loop PDM score) — the primary one

```bash
bash navsim/scripts/evaluation/run_autovla_agent_pdm_score_evaluation.sh
```

Edit the variables at the top first:

```bash
CHECKPOINT="$MODELS/AutoVLA/AutoVLA_PDMS_89.ckpt"
CONFIG_PATH="./config/training/qwen2.5-vl-3B-nuplan-grpo-cot.yaml"
SENSOR_DATA_PATH="./dataset/nuplan/sensor_blobs/test"
JSON_DATA_PATH="./dataset/nuplan/navtest_nocot"
CACHE_PATH="./dataset/nuplan/navtest_metric_cache"
LORA=false
```

It dispatches to `navsim/planning/script/run_pdm_score_cot.py` with `agent=autovla_agent`.

### nuScenes (open-loop L2 / collision)

```bash
python tools/eval/nusc_eval.py \
    --config config/training/qwen2.5-vl-3B-nusc-sft.yaml \
    --checkpoint $MODELS/AutoVLA/AutoVLA_PDMS_89.ckpt \
    --seg_data_path /path/to/nusc_eval_seg
```

Collision evaluation needs the preprocessed UniAD segmentation cache (Google Drive link in
the repo README).

Key source files:

| File | Role |
| --- | --- |
| `navsim/navsim/agents/autovla_agent.py` | NAVSIM agent wrapper + feature builder |
| `models/autovla.py` | the model; `predict()` and `get_prompt()` live here |
| `models/action_tokenizer.py` | trajectory ⇄ token codebook |

---

## 4. Preferred input type

**Real images.** The released checkpoint is `AutoVLA_PDMS_89` — tuned and scored on
nuPlan/NAVSIM navtest. Use nuPlan (via NAVSIM) or nuScenes.

The paper also reports CARLA results, but no CARLA agent or CARLA checkpoint ships with
this repo — the only evaluation harnesses present are NAVSIM and the nuScenes open-loop
script. Waymo E2E is supported for preprocessing/training but has no eval entry point here
either.

Cameras actually consumed at inference: **front, front-left, front-right**, 4 frames each
at 2 Hz. `get_sensor_config()` requests eight cameras, but `get_prompt()` reads only those
three — the rest are loaded and discarded.

---

## 5. Building the inference payload

`AutoVLAAgentFeatureBuilder.compute_features()` produces a plain dict:

```python
features = {
    "vehicle_velocity":     float,          # m/s
    "vehicle_acceleration": float,          # m/s^2
    "driving_command":      str,            # natural-language instruction
    "images": {                             # each a list of 4 image paths, 2 Hz
        "front_camera":        [p0, p1, p2, p3],
        "front_left_camera":   [...],
        "front_right_camera":  [...],
        "back_camera":         [...],       # loaded, not used
        "back_left_camera":    [...],       #   "
        "back_right_camera":   [...],       #   "
    },
    "dataset_name":      "nuplan" | "nuscenes" | "waymo",
    "gt_trajectory":     Tensor,            # eval only
    "history_trajectory": Tensor,
    "sensor_data_path":  str | None,        # prefix for relative paths; None = absolute
}
```

`dataset_name` matters: nuPlan names its side cameras `left_camera`/`right_camera`,
everything else uses `front_left_camera`/`front_right_camera`. The builder normalizes this.

`get_prompt()` then turns it into a Qwen2.5-VL chat message where **each camera becomes a
4-frame "video"**, not three separate images:

```python
{"type": "video", "min_pixels": ..., "max_pixels": ...,
 "video": [f"file://{frame}" for frame in four_frames]}
```

in the order front → front-left → front-right, each preceded by a text caption ("The
second video presents the front-left view of the vehicle, comprising four sequential frames
sampled at 2 Hz."), and closed with:

```
The current velocity of the vehicle is {v:.3f} m/s, and the current acceleration is
{a:.3f} m/s². The driving instruction is: {instruction}. Based on this information,
plan the action trajectory for the autonomous vehicle over the next five seconds.
```

The system prompt switches on `model.use_cot`. The CoT variant asks for a 5-step analysis
and a final action pair:

- lateral ∈ {move forward, turn left, change lane to left, turn right, change lane to right}
- longitudinal ∈ {stop, deceleration to zero, maintain constant speed, quick deceleration, deceleration, quick acceleration, acceleration}

Vision is resolved by `process_vision_info(messages)`, then
`processor.apply_chat_template(..., add_generation_prompt=True, add_vision_id=True)`.

**Decoding the output.** `predict()` splits the generated ids at `action_start_id`:
everything below it is the CoT text, everything at or above it is action tokens fed to
`action_tokenizer.decode_token_ids_to_trajectory()`. The returned trajectory is 5 s of
poses; the agent slices `[:num_poses]` for NAVSIM (4 s at 2 Hz by default).

---

## 6. Outline for a custom script

The cleanest entry point is `AutoVLA` directly — bypass NAVSIM entirely.

```python
import os, yaml, torch
from models.autovla import AutoVLA

MODELS = os.environ["MODELS"]

cfg = yaml.safe_load(open("config/training/qwen2.5-vl-3B-nuplan-grpo-cot.yaml"))

model = AutoVLA(cfg, device="cuda")
model.eval()

sd = torch.load(f"{MODELS}/AutoVLA/AutoVLA_PDMS_89.ckpt",
                map_location="cuda")["state_dict"]
model.load_state_dict({k.replace("autovla.", ""): v for k, v in sd.items()}, strict=False)

features = {
    "vehicle_velocity": 8.4,
    "vehicle_acceleration": 0.3,
    "driving_command": "go straight through the intersection",
    "images": {
        "front_camera":       ["/abs/f_t0.jpg", "/abs/f_t1.jpg", "/abs/f_t2.jpg", "/abs/f_t3.jpg"],
        "front_left_camera":  [...4 paths...],
        "front_right_camera": [...4 paths...],
        "back_camera": None, "back_left_camera": None, "back_right_camera": None,
    },
    "dataset_name": "nuscenes",       # anything but "nuplan" keeps front_left/right naming
    "sensor_data_path": None,         # None => treat the paths above as absolute
}

with torch.no_grad():
    trajectory, cot_text = model.predict(features)

print(cot_text)
print(trajectory.shape)   # 5 s of (x, y, heading)
```

Frames must be ordered oldest → newest and spaced ~0.5 s (2 Hz). Four per camera; the
code unpacks exactly four and will raise otherwise.

To wrap it as a NAVSIM agent instead, subclass `AutoVLAAgent` and override
`get_feature_builders()` with your own builder returning the dict in §5.

---

## 7. Gotchas

- `config['model']['codebook_cache_path']` must point at the action codebook pickle
  (`codebook_cache/` in the repo). Without it the token→trajectory decode fails.
- The checkpoint's `state_dict` keys are prefixed `autovla.` — strip it, and load with
  `strict=False`.
- Sampling is on by default (`do_sample=True` with the config's temperature/top_k/top_p),
  so output varies run to run.
- `AutoVLA_PDMS_89.ckpt` is 16 GB; loading it plus the 3B VLM in fp32 needs a lot of
  VRAM. Load in bf16/fp16 unless you have headroom to spare.
- CoT is adaptive — the model may emit "Chain-of-Thought is not needed" and jump straight
  to action tokens. That is expected behavior, not a failure.
