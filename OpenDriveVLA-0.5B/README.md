# OpenDriveVLA-0.5B — Inference Guide

[AAAI 2026] A LLaVA-style VLA on a Qwen2.5-0.5B-Instruct LLM. Unlike the other models
here, it does **not** consume raw pixels directly in the LLM: a UniAD stage-1 perception
model turns the 6 nuScenes cameras into *scene*, *agent-track*, and *map* query tokens,
which are projected into the language space alongside ego state and history. Planning is
emitted as text between trajectory tokens.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
OpenDriveVLA-0.5B/
├── OpenDriveVLA/            # upstream code (DriveVLA/OpenDriveVLA)
├── model.safetensors        # the 0.5B VLA
├── config.json, generation_config.json
├── tokenizer.json, tokenizer_config.json, vocab.json, merges.txt
├── added_tokens.json, special_tokens_map.json
└── trainer_state.json, training_args.bin
```

This folder *is* the checkpoint directory that `--model-path` expects — the layout matches
what `load_pretrained_model()` wants. Pass this path directly rather than copying into
`OpenDriveVLA/checkpoints/`.

`added_tokens.json` is where the special scene/track/map/trajectory tokens live — do not
replace the tokenizer with a stock Qwen2.5 one.

---

## 2. Building the environment

This is the heaviest install of the collection: mmcv 1.7.2 and mmdet3d 1.0.0rc6 must be
compiled from the patched sources vendored in `third_party/`. Upstream patched them for
torch 2.1.2 + transformers + DeepSpeed compatibility.

```bash
conda create -n drivevla python=3.10 -y
conda activate drivevla
pip install --upgrade pip
pip install torch==2.1.2
```

Set a gcc >= 5 and CUDA_HOME before compiling:

```bash
export PATH=/your/gcc/bin:$PATH
export CUDA_HOME=/usr/local/cuda
```

Then, in order:

```bash
cd $MODELS/OpenDriveVLA-0.5B/OpenDriveVLA

cd third_party/mmcv_1_7_2
pip install -r requirements/optional.txt
MMCV_WITH_OPS=1 pip install .
cd ../..

pip install mmdet==2.26.0 mmsegmentation==0.29.1 mmengine==0.9.0 motmetrics==1.4.0 casadi==3.6.0

cd third_party/mmdetection3d_1_0_0rc6
pip install scipy==1.10.1 scikit-image==0.19.3 fsspec
pip install .
```

Common fixes:

```bash
apt-get update && apt-get install libgl1     # ImportError: libGL.so.1
conda install libgfortran                    # libgfortran.so.5 not found
```

### Hardware requirements

The 0.5B model is tiny — GPU memory is not the constraint here, build time is. Compiling
the mmcv 1.7.2 and mmdet3d 1.0.0rc6 CUDA ops from source is the slow part; budget an hour
or more and make sure `nvcc` and gcc >= 5 are on PATH before starting. torch 2.1.2 needs a
CUDA 11.8 or 12.1 x86_64 wheel. Expect this to be the most time-consuming env in the set.

---

## 3. Which script to run

```bash
cd $MODELS/OpenDriveVLA-0.5B/OpenDriveVLA
conda activate drivevla
bash scripts/eval_drivevla.sh $MODELS/OpenDriveVLA-0.5B 1
```

Arguments are `<CKPT_PATH> <NUM_GPU>`. The script does two things:

1. **Inference** — `torchrun --nproc_per_node=N drivevla/inference_drivevla.py --bf16 --model-path ... --output .../plan_conv.json`
2. **Evaluation** — `python drivevla/eval_drivevla.py --output .../plan_conv.json`

Results land in `output/<ckpt_name>/<timestamp>/{log,results}/`.

Useful `inference_drivevla.py` flags:

| Flag | Meaning |
| --- | --- |
| `--bf16` / `--fp16` | precision |
| `--use-uniad-pth` | load *precomputed* UniAD features instead of running UniAD live |
| `--attn-implementation` | `sdpa` (default), `flash_attention_2`, `eager` |
| `--zero-stage` | DeepSpeed ZeRO stage, default 2 |
| `--resume-from-output` | continue a partially finished run |
| `--batch-size`, `--num-workers` | loader settings |

`--use-uniad-pth` is worth using if you are iterating — it skips the expensive perception
forward. It also changes the sampler (`DistributedSampler` vs the scene-continuous one),
because live UniAD tracking needs frames in nuScenes temporal order.

---

## 4. Preferred input type

**Real images — nuScenes, exclusively.**

No CARLA support of any kind. The pipeline is bound to nuScenes at several levels:

- UniAD config `projects/configs/stage1_track_map/base_track_map.py` and its 6-camera rig
- `nuscenes_infos_temporal_{train,val}.pkl` from UniAD
- `cached_nuscenes_info.pkl` from GPT-Driver
- GPT-Driver's GT cache for evaluation (`gt_traj.pkl`, `gt_traj_mask.pkl`,
  `planing_gt_segmentation_val`, `vad_gt_seg.pkl`)

Required data layout:

```
OpenDriveVLA/data/
├── infos/
│   ├── nuscenes_infos_temporal_train.pkl
│   └── nuscenes_infos_temporal_val.pkl
└── nuscenes/
    ├── can_bus/  maps/  samples/  sweeps/
    ├── v1.0-trainval/  v1.0-test/
    └── cached_nuscenes_info.pkl
```

---

## 5. Building the inference payload

The conversation is assembled by `drivevla/data_utils/build_llava_conversation.py`. The
human turn is a fixed template with four special-token slots:

```
Scene information: <scene_start><scene><scene_end>
Object-wise tracking information: <track_start><track><track_end>
Map information: <map_start><map><map_end>
Ego states: - Velocity (vx,vy): (…) - Heading Angular Velocity (v_yaw): (…) - Acceleration (ax,ay): (…) - Can Bus: (…) - Heading Speed: (…) - Steering: (…)
Historical trajectory (last 2 seconds): [(x1,y1),(x2,y2),(x3,y3),(x4,y4)]
Mission goal: {mission_goal}
Planning trajectory: <traj>
```

and the target is `<traj_start>[(x1,y1),…,(x6,y6)]<traj_end>` — **6 future waypoints**,
2 decimal places, from a 4-point (2 s) history.

The scene/track/map placeholder tokens are replaced at runtime by UniAD query embeddings;
they are not text. That is why you cannot drive this model from a bare image.

The dict handed to `model_engine.generate()`:

```python
{
  "input_ids":       Tensor,     # tokenized conversation above
  "uniad_data":      dict,       # img, img_metas, lidar2img, can_bus, … (live UniAD path)
  "uniad_pth":       dict|None,  # precomputed UniAD features (--use-uniad-pth path)
  "qa_instance_ind": Tensor,     # which tracked instances the QA refers to
}
```

Generation is greedy by default:

```python
cont = model_engine.generate(
    input_ids, uniad_data=..., uniad_pth=..., qa_instance_ind=...,
    do_sample=False, temperature=0, max_new_tokens=512, num_beams=1,
)
```

A commented-out block in `inference_data()` shows the multi-modal variant:
`do_sample=True, temperature=0.1, num_return_sequences=4` — uncomment it if you want
several trajectory hypotheses per frame.

Output is decoded text; `eval_drivevla.py` parses the `[(x,y), …]` list back into a
trajectory and scores L2 / collision against the GPT-Driver GT cache.

---

## 6. Outline for a custom script

Because the LLM input depends on UniAD query tokens, a "custom script" here means
reusing the dataset class rather than hand-building a payload.

```python
# run with PYTHONPATH="<repo root>:<repo root>/drivevla"
import os, torch
from mmengine import Config
from llava.model.builder import load_pretrained_model
from llava.train.train import DataArguments
from data_utils.nuscenes_llava_dataset import LLaVANuScenesDataset

MODEL = f"{os.environ['MODELS']}/OpenDriveVLA-0.5B"

tokenizer, model, image_processor, ctx_len = load_pretrained_model(
    MODEL, None, "drivevla",
    overwrite_config={"image_aspect_ratio": "pad", "vision_tower_test_mode": True},
)
model = model.cuda().eval()

uniad_cfg = Config.fromfile("projects/configs/stage1_track_map/base_track_map.py")
data_args = DataArguments(data_path=None, lazy_preprocess=True, frames_upbound=32)
ds = LLaVANuScenesDataset(
    tokenizer, data_args, uniad_cfg.data.test,
    llava_test_mode=True, use_uniad_pth=False,
)

sample = ds[0]
with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out = model.generate(
        sample["input_ids"].cuda(),
        uniad_data=sample.get("uniad_data"),
        uniad_pth=sample.get("uniad_pth"),
        qa_instance_ind=sample.get("qa_instance_ind"),
        do_sample=False, temperature=0, max_new_tokens=512, num_beams=1,
    )
print(tokenizer.batch_decode(out, skip_special_tokens=True))
```

To run on **your own** camera rig you would need to:

1. Retrain or re-fit UniAD stage-1 to that rig (intrinsics/extrinsics differ from nuScenes), and
2. Emit `uniad_data` in the mmdet3d format the dataset produces — `img`, `img_metas`
   (with `lidar2img`, `can_bus`, `scene_token`, `prev_bev` handling), stacked over the
   temporal queue.

That is a substantial port. If your goal is "VLA on my own images", one of the
NAVSIM-based models (CoWorld-VLA, ReCogDrive) or Alpamayo is a much shorter path.

---

## 7. Gotchas

- `box_type_3d` is popped from `img_metas` before batching (it is not serializable) — see
  `_get_uniad_test_data()`. Preserve that if you write your own collator.
- Live UniAD tracking is stateful across frames in a scene. With `--use-uniad-pth` off, you
  must keep nuScenes scene order — the code swaps in `ContinuousSceneDistributedSampler`
  for exactly this reason.
- The model emits **6** waypoints; many other models here emit 8. Do not mix up the
  horizons when comparing.
- Training scripts are not released (the repo's TODO still lists them as pending); only
  inference and evaluation.
