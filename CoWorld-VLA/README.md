# CoWorld-VLA — Inference Guide

A multi-expert world-model VLA. A frozen Qwen3-VL-2B backbone is conditioned with four
kinds of "expert tokens" — semantic interaction, geometric structure (VGGT), dynamic
evolution (V-JEPA 2), and ego-trajectory — and a diffusion/flow-matching hierarchical
fusion planner (HMEF) decodes the trajectory. 90.0 PDMS on NAVSIM v1, single frame,
camera-only.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
CoWorld-VLA/
├── CoWorld-VLA/                     # upstream code (AFARI-Research/CoWorld-VLA)
├── checkpoints/
│   ├── model_state_dict.pt          # 11.4 GB
│   └── state.pt                     # 6.5 KB training state
└── README.md
```

`COWORLD_CHECKPOINT` may point either at the `checkpoints/` directory (it will find
`model_state_dict.pt`) or at the `.pt` file directly.

---

## 2. Building the environment

```bash
conda create -n coworld python=3.10 -y
conda activate coworld

cd $MODELS/CoWorld-VLA/CoWorld-VLA
pip install -e .
pip install -r requirements.txt
```

NAVSIM v1.1 and the nuPlan devkit must be installed into the *same* env — they are not
vendored here (unlike AutoVLA/RecogDrive). Then build the metric cache:

```bash
python navsim/planning/script/run_metric_caching.py \
  train_test_split=navtest \
  cache.cache_path="$NAVSIM_EXP_ROOT/metric_cache"
```

### Three extra model dependencies

This model will not load without all three. VGGT source is vendored under `models/vggt/`,
but the weights are not.

```bash
export NAVSIM_DEVKIT_ROOT=/path/to/navsim
export OPENSCENE_DATA_ROOT=/path/to/openscene-v1.1
export NAVSIM_EXP_ROOT=/path/to/navsim/exp

export COWORLD_VLM_MODEL_PATH=/path/to/Qwen3-VL-2B-Instruct
export COWORLD_VGGT_MODEL_PATH=/path/to/vggt
export COWORLD_VJEPA_CKPT=/path/to/vjepa2_1_vitG_384.pt
export COWORLD_CHECKPOINT=$MODELS/CoWorld-VLA/checkpoints
```

V-JEPA 2 ViT-G at 384² plus VGGT plus Qwen3-VL-2B plus the 11 GB planner is a lot of
resident model to hold at once.

### Hardware requirements

Four model families load at once in the uncached path: the 11.4 GB CoWorld planner,
Qwen3-VL-2B, VGGT, and V-JEPA 2 ViT-G at 384². Plan for a large single GPU, or use the
**cached-feature path** (§3), which keeps the VLM out of the eval loop and cuts peak memory
substantially — that is the recommended mode for repeated NAVSIM runs anyway.

Upstream's scripts default to `NPROC_PER_NODE=8`; set it to match your actual GPU count.
Input is a single 512×1024 front-camera frame, so image resolution is not the driver here —
the stacked encoders are.

---

## 3. Which script to run

The default config for everything below is `configs/coworld_inference.yaml`.

### Recommended: build the VLM feature cache, then evaluate

```bash
cd $MODELS/CoWorld-VLA/CoWorld-VLA
export COWORLD_VLM_FEATURE_CACHE_DIR=/path/to/coworld_vlm_feature_cache

NPROC_PER_NODE=8 ./scripts/evaluation/build_coworld_vlm_cache.sh \
  --config configs/coworld_inference.yaml \
  --checkpoint "$COWORLD_CHECKPOINT" \
  --output-dir "$COWORLD_VLM_FEATURE_CACHE_DIR"

NPROC_PER_NODE=8 ./scripts/evaluation/run_coworld_navsim_pdm.sh
```

The cache writes `hidden_*.bin`, `tensors_*.safetensors`, `info_*.json` under `val/`.
It is **checkpoint-specific** — rebuild it after changing the Qwen model, tokenizer,
action-token layout, or the CoWorld checkpoint.

### Quick sanity check without a cache

```bash
NPROC_PER_NODE=1 ./scripts/evaluation/run_coworld_navsim_pdm.sh --no-vlm-cache --max-scenes 32
```

Simpler, slower, more GPU memory. Start here to confirm the install works.

Force cached mode with `export COWORLD_USE_VLM_CACHE=1`; otherwise a missing cache
silently falls back to online VLM inference.

### Outputs

```
<output_root>/<timestamp>/pdm_results_chunk*.json
<output_root>/<timestamp>/pdm_merged_aggregate.json
```

Re-merge with `python scripts/evaluation/merge_pdm_eval_chunks.py /path/to/output/<timestamp>`.

Key source files: `eval/navsim_agent.py` (agent + feature builder),
`eval/eval_navsim_pdm.py`, `configs/coworld_inference.yaml`.

---

## 4. Preferred input type

**Real images — NAVSIM / OpenScene (nuPlan) only.**

There is no CARLA agent, no Bench2Drive harness, and no CARLA checkpoint. The entire
release is scoped to NAVSIM PDM evaluation.

Input geometry is deliberately minimal:

- **one camera**: `cam_f0` (front)
- **one frame** (`num_history_image_frames: 1`) — single-frame, camera-only is the headline setting
- resized to **512 × 1024**
- 4 steps of ego history at 2 Hz
- 8 future waypoints predicted at 2 Hz (0.5 s interval)

That single-camera, single-frame input is unusually easy to adapt to another source
compared to the 6-camera models in this collection.

---

## 5. Building the inference payload

`WorldModelFeatureBuilder.compute_features()` returns:

```python
{
  "history_images":       Tensor [T=1, 3, 512, 1024],   # cam_f0, most recent frame(s)
  "history_trajectory":   Tensor [4, 3],                # last 4 ego poses (x, y, heading)
  "navigation_command":   Tensor scalar int,            # argmax of the 4-way command
  "ego_speed":            Tensor scalar float,          # ||ego_velocity||
  "ego_status":           Tensor [8],                   # see below
  "trajectory_interval_s": Tensor scalar = 0.5,
}
```

`ego_status` is a fixed 8-vector, concatenated in this order:

```
[ driving_command_onehot(4) , ego_velocity(2) , ego_acceleration(2) ]
```

`driving_command` arrives as 4 values and is reduced to an index with `argmax`; if absent
it defaults to `1`. `ego_velocity` and `ego_acceleration` must each be length 2 — the
builder raises otherwise.

`compute_trajectory()` then adds a batch dim to everything and, in cached mode, splices in
every key from the cache sample that starts with `vlm_`:

```python
features["vlm_*"] = cached_tensor.to(device).unsqueeze(0)
```

Index tensors in the cache stay int64 — do **not** blanket-cast the cache to bfloat16.
A cache miss on a scene token raises `FileNotFoundError`; either regenerate the val cache
or set `model.use_cached_features=false`.

The forward is then just:

```python
pred = model.predict_trajectory(inputs)     # -> [B, 8, 3]
```

run under `autocast(device_type, dtype=torch.bfloat16)`.

---

## 6. Outline for a custom script

```python
import os, numpy as np, torch
from omegaconf import OmegaConf
from eval.navsim_agent import WorldModelNavsimAgent   # or build the model directly

MODELS = os.environ["MODELS"]

cfg = OmegaConf.load("configs/coworld_inference.yaml")

agent = WorldModelNavsimAgent(
    config_path="configs/coworld_inference.yaml",
    checkpoint_path=f"{MODELS}/CoWorld-VLA/checkpoints",
)
agent.initialize()
agent.eval()

# Feed it features directly, skipping NAVSIM's AgentInput:
features = {
    "history_images":       img,        # (1, 1, 3, 512, 1024) float, batch dim included
    "history_trajectory":   hist,       # (1, 4, 3)
    "navigation_command":   torch.tensor([[1]]),
    "ego_speed":            torch.tensor([[7.2]]),
    "ego_status":           torch.from_numpy(
        np.concatenate([cmd_onehot4, ego_vel2, ego_acc2]).astype(np.float32)
    ).unsqueeze(0),
    "trajectory_interval_s": torch.tensor([[0.5]]),
}

with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    out = agent.forward(features)

traj = out["trajectory"].cpu().numpy()   # (8, 3) -> x, y, heading at 2 Hz
```

To drive it from your own camera instead, mirror
`WorldModelFeatureBuilder._image_tensor_from_camera()` exactly — it must match
`NavsimOfficialDataset._load_image_tensor()`'s decode + resize, or the cached VGGT/JEPA
projections will be misaligned with what the planner expects.

Set `skip_images=True` on the feature builder when you are supplying `vlm_*` features from
a cache; decoding images in that path is wasted work.

---

## 7. Gotchas

- Three separate external weight sets (Qwen3-VL-2B, VGGT, V-JEPA 2 ViT-G) must all be
  present and pointed at by env vars. Missing any one is a hard failure at model build.
- The VLM feature cache is tied to the checkpoint. Stale caches produce quietly wrong
  numbers rather than an error.
- Planner outputs exactly **8 waypoints at 2 Hz** (4 s). Config `action_horizon: 8`.
- `num_inference_steps: 10` with `sampling_method: flow`, `flow_shift: 2.0` — lowering the
  step count trades accuracy for latency if you need to go faster.
- Some inline comments in `eval/navsim_agent.py` are in Chinese; they explain the
  cache/skip-images shortcuts and are not load-bearing.
