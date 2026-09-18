# Alpamayo 1.5 (10B) — Inference Guide

NVIDIA's chain-of-causation reasoning VLA. A Cosmos-Reason2 (Qwen3-VL style) 8.2B VLM
backbone plus a 2.3B diffusion "action expert" that decodes a 6.4 s trajectory from the
VLM's hidden states.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
Alpamayo-1.5-10B/
├── alpamayo1.5/                     # upstream inference code (NVlabs/alpamayo1.5)
├── model-0000{1..5}-of-00005.safetensors   # full bf16 weights (~22 GB)
├── model.safetensors.index.json
├── config.json
├── Quantized/cosmos_engines_orin/   # TensorRT INT4-AWQ engines, Jetson Orin only
│   └── cosmos_reason_int4_awq/{llm,visual}/*.engine
└── README.md                        # HF model card
```

`Quantized/` holds only the **VLM backbone** (llm + visual towers) as TensorRT engines.
The diffusion action expert is *not* in there, so those engines alone give you reasoning
text, not trajectories. They are also built for **Jetson Orin (aarch64)** and will not
load on an x86_64 machine — ignore that folder unless you are targeting a Jetson. The full
PyTorch path below is the reference implementation.

---

## 2. Building the environment

Upstream pins Python 3.12 / torch 2.8 / transformers 4.57.1 and uses `uv`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

cd $MODELS/Alpamayo-1.5-10B/alpamayo1.5
uv venv a1_5_venv
source a1_5_venv/bin/activate
uv sync --active
```

If `flash-attn` fails to build (usually a missing `nvcc` / CUDA Toolkit):

```bash
uv sync --active --no-install-package flash-attn
```

…then always load the model with `attn_implementation="sdpa"` (see §5).

HuggingFace auth is needed **only** if you let the code re-download weights or stream the
demo dataset. You already have the weights locally, so point `from_pretrained` at this
folder instead and skip `hf auth login`. The demo dataset loader
(`physical_ai_av`) does require accepting the gated
`nvidia/PhysicalAI-Autonomous-Vehicles` dataset.

### Hardware requirements

| Configuration | VRAM |
| --- | --- |
| Single-sample inference (`num_traj_samples=1`) | ~24 GB |
| Multi-sample inference (`num_traj_samples=16`) | ~40 GB |
| Multi-sample inference with CFG (`num_traj_samples=16`) | ~60 GB |

Measured by upstream on an H100 80GB. Tested configurations include RTX 3090, A100, H100
and B200. **24 GB VRAM is the floor** — 16 GB cards will OOM. The pinned stack
(Python 3.12 / torch 2.8 / transformers 4.57.1) installs cleanly from the lockfile on
x86_64 Linux with CUDA 12.x.

---

## 3. Which script to run

```bash
python src/alpamayo1_5/test_inference.py
```

That is the end-to-end smoke test: loads one clip, runs the VLM rollout + diffusion
decode, prints the chain-of-causation text and a minADE against ground truth.

Also provided, under `notebooks/`:

| Notebook | Purpose |
| --- | --- |
| `inference.ipynb` | standard trajectory inference |
| `inference_nav.ipynb` | conditioning on a navigation instruction |
| `inference_cam_num.ipynb` | varying the number of cameras |
| `inference_vqa.ipynb` | visual question answering (text only) |

Two model-level entry points:

- `sample_trajectories_from_data_with_vlm_rollout(...)` → reasoning text **and** trajectory
- `generate_text(...)` → VQA / text only

---

## 4. Preferred input type

**Real images.** This model has no CARLA path at all.

It is trained and tested on real multi-camera driving data at a very specific geometry:

- 4 cameras — front-wide-120, front-tele-30, cross-left-120, cross-right-120
- 4 frames per camera, a 0.4 s history window at 10 Hz
- native 1080×1920, downsampled by the processor to 320×576
- 16 ego-history waypoints at 10 Hz

The stock loader pulls from NVIDIA's PhysicalAI-AV dataset. Feeding it CARLA renders would
be out of distribution on both the image statistics and the camera rig. If you must, you
would have to replicate that 4-camera rig and resolution exactly.

---

## 5. Building the inference payload

The payload is a dict with three keys. This is the whole contract:

```python
model_inputs = {
    "tokenized_data":   <processor output>,   # input_ids, pixel_values, grid_thw, ...
    "ego_history_xyz":  <Tensor [1, 1, 16, 3]>,
    "ego_history_rot":  <Tensor [1, 1, 16, 3, 3]>,
}
```

**Images** go in through the chat template, not as a separate tensor.
`helper.create_message()` interleaves per-camera text labels with the frames so the layout
matches training:

```
"Front left camera: " "frame 0 " <img> "frame 1 " <img> ... "Front camera: " "frame 0 " <img> ...
```

then appends a user text block:

```
<|traj_history_start|>{'<|traj_history|>' * 48}<|traj_history_end|>
[<|route_start|>{nav_text}<|route_end|>]          # only if nav_text given
"output the chain-of-thought reasoning of the driving process, then output the future trajectory."
```

and primes the assistant turn with `<|cot_start|>`. The 48 `<|traj_history|>` placeholders
are later replaced in-place by the projected ego-history tokens
(`model.fuse_traj_tokens`) — that is how the numeric history actually reaches the LLM.

Camera index → display name mapping (`helper.CAMERA_DISPLAY_NAMES`):

| idx | name |
| --- | --- |
| 0 | Front left camera |
| 1 | Front camera |
| 2 | Front right camera |
| 3 | Rear left camera |
| 4 | Rear camera |
| 5 | Rear right camera |
| 6 | Front telephoto camera |

The processor is Qwen3-VL-2B-Instruct's, with the model's own tokenizer swapped in and
`min_pixels=163840`, `max_pixels=196608`.

**Outputs:** `pred_xyz` `[B, n_group, n_samples, 64, 3]`, `pred_rot` `[..., 64, 3, 3]` —
64 waypoints at 10 Hz (6.4 s) in the ego frame. `extra["cot"]` holds the reasoning text.

---

## 6. Outline for a custom script

```python
import os, torch
from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

LOCAL = f"{os.environ['MODELS']}/Alpamayo-1.5-10B"

# 1. Load the model from the local weights (avoids re-downloading 22 GB).
model = Alpamayo1_5.from_pretrained(
    LOCAL,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",    # or "flash_attention_2" if flash-attn built
).to("cuda").eval()
processor = helper.get_processor(model.tokenizer)

# 2. Assemble your own frames.
#    frames:  (N_cameras * 4, 3, H, W) uint8/float RGB, camera-major then time-ordered
#    cam_idx: (N_cameras,) long, values from the table in §5
frames, cam_idx = my_loader()

# 3. Ego history: 16 poses at 10 Hz ending at t0, in the ego frame at t0.
ego_xyz = my_history_xyz()              # (1, 1, 16, 3)   float
ego_rot = my_history_rot()              # (1, 1, 16, 3, 3) rotation matrices

# 4. Message -> tokens.
messages = helper.create_message(
    frames=frames,
    camera_indices=cam_idx,
    num_frames_per_camera=4,
    nav_text=None,                      # e.g. "Turn left onto Main Street in 40m"
)
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=False,
    continue_final_message=True, return_dict=True, return_tensors="pt",
)

data = helper.to_device({
    "tokenized_data": inputs,
    "ego_history_xyz": ego_xyz,
    "ego_history_rot": ego_rot,
}, "cuda")

# 5. Run.
with torch.autocast("cuda", dtype=torch.bfloat16):
    pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
        data=data, top_p=0.98, temperature=0.6,
        num_traj_samples=1, max_generation_length=256, return_extra=True,
    )

print(extra["cot"][0])          # reasoning trace
traj = pred_xyz[0, 0, 0]        # (64, 3) waypoints, ego frame, 10 Hz
```

For VQA, swap step 4 for `helper.create_vqa_message(frames, question, cam_idx)` and call
`model.generate_text(...)`.

### Replacing the data source
The one thing to reimplement is `load_physical_aiavdataset()`. Its contract is documented
in its docstring — return `image_frames (N_cam, 4, 3, H, W)`, `camera_indices (N_cam,)`,
`ego_history_xyz (1,1,16,3)`, `ego_history_rot (1,1,16,3,3)`. Rotations are built from
`scipy.spatial.transform`; history is sampled at exactly `t0 - 1.5s … t0` in 0.1 s steps.

### Speeding up repeated calls
```python
model.enable_diffusion_expert_cuda_graph(max_batch_size=16, max_graphs=4)
```
Set `max_batch_size >= batch_size * num_traj_samples * num_traj_sets`. Costs GPU memory,
saves launch overhead. Check `model.diffusion_expert_cuda_graph_stats`.

---

## 7. Gotchas

- `num_traj_samples` drives VRAM hard: 1 → ~24 GB, 16 → ~40 GB, 16+CFG → ~60 GB.
- Sampling is stochastic; the test script warns if minADE > 1.0 m. Re-run before assuming
  something is broken.
- Only `n_traj_group == 1` is supported at inference — the code asserts on it.
- Accuracy degrades with fewer cameras; a front-only rig will miss cross traffic.
