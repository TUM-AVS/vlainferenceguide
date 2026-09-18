# ORION — Inference Guide

[ICCV 2025] A holistic E2E driving framework: a **QT-Former** aggregates long-term history
context, a Vicuna/LLaVA-style LLM does scenario reasoning and VQA, and a **generative
(VAE-based) planner** produces the trajectory. The reasoning space and the action space are
aligned so VQA and planning are optimized jointly. 77.74 Driving Score / 54.62% Success
Rate on Bench2Drive.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
Orion/
├── Orion/                             # upstream code (xiaomi-mlab/Orion)
├── Orion.pth                          # 36 GB — the full ORION checkpoint
├── pretrain_qformer/                  # 2D LLM weights (OmniDrive's pretrain_qformer)
│   ├── pytorch_model-0000{1,2}-of-00002.bin
│   ├── config.json, generation_config.json
│   └── tokenizer.model, tokenizer_config.json, special_tokens_map.json
├── pytorch_model-0000{1,2}-of-00002.bin   # same 2D LLM at the top level
├── config.json, generation_config.json
└── tokenizer.model, tokenizer_config.json, special_tokens_map.json
```

The configs expect `llm_path = 'ckpts/pretrain_qformer/'`, so link it into place:

```bash
cd $MODELS/Orion/Orion
mkdir -p ckpts
ln -s $MODELS/Orion/pretrain_qformer ckpts/pretrain_qformer
ln -s $MODELS/Orion/Orion.pth        ckpts/Orion.pth
```

Still needed separately: the **vision encoder + projector** weights,
`eva02_petr_proj.pth` from OmniDrive:

```bash
wget -P ckpts https://github.com/NVlabs/OmniDrive/releases/download/v1.0/eva02_petr_proj.pth
```

---

## 2. Building the environment

```bash
cd $MODELS/Orion/Orion
conda create -n orion python=3.8 -y
conda activate orion
pip install torch==2.4.1+cu118 torchvision==0.19.1+cu118 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118
pip install -v -e .
pip install -r requirements.txt
```

`mmcv` is vendored in-repo (`mmcv/`) and built by `pip install -e .`.

Dataset: Bench2Drive, prepared per
[Bench2DriveZoo DATA_PREP](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/uniad/vad/docs/DATA_PREP.md).
Config expects `data_root = "data/bench2drive"` with `b2d_infos_val.pkl` in the info root.

### Hardware requirements

`Orion.pth` is **36 GB**. Upstream recommends an A100 or another **>32 GB** GPU for the
default FP32 inference. FP16 drops the requirement to **>17 GB** at near-identical
accuracy — use `orion_stage3_fp16.py` unless you specifically need FP32.

If the target GPU is smaller than that, **Orion-Lite** (3.3 GB, higher Driving Score) and
**MindDrive** (6.2 GB for the 0.5B variant) are both in this collection and both descend
from this codebase.

---

## 3. Which script to run

### Open-loop evaluation (no simulator)

```bash
./adzoo/orion/orion_dist_eval.sh adzoo/orion/configs/orion_stage3_infer.py ckpts/Orion.pth 1
```

Arguments are `<CONFIG> <CHECKPOINT> <NUM_GPUS>`. The script wraps
`torch.distributed.launch` around `adzoo/orion/test.py ... --eval bbox`.

Config variants:

| Config | Use |
| --- | --- |
| `orion_stage3_infer.py` | standard open-loop inference (FP32, >32 GB) |
| `orion_stage3_fp16.py` | FP16 inference, >17 GB, near-identical results — **prefer this** |
| `orion_stage3_cot.py` | chain-of-thought inference; notably slow |
| `orion_stage3_agent.py` | closed-loop CARLA agent config |

### Closed-loop evaluation (CARLA / Bench2Drive)

Clone [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) and prepare CARLA, then
in its eval scripts set:

```bash
TEAM_AGENT=team_code/orion_b2d_agent.py
TEAM_CONFIG=adzoo/orion/configs/orion_stage3_agent.py+/path/to/Orion.pth
GPU_RANK=0
```

The `+` separator is load-bearing — `setup()` splits `path_to_conf_file` on it into
`config_path` and `ckpt_path` (an optional third field is a save name).

---

## 4. Preferred input type

**CARLA.** ORION is a Bench2Drive model end to end.

- Trained on **Chat-B2D**, a CARLA/Bench2Drive dataset with VQA annotations
- Headline metrics are CARLA closed-loop (DS 77.74, SR 54.62%)
- Open-loop L2 (0.68 m) is also measured on Bench2Drive validation, not nuScenes

Both the open-loop and closed-loop paths consume Bench2Drive data. There is no nuScenes or
NAVSIM harness here. Real images would be out of distribution — the model has only ever
seen CARLA renders.

Camera rig: **6 cameras** — `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`,
`CAM_BACK_LEFT`, `CAM_BACK_RIGHT`. Images are 900×1600 native, resized to 320×640 via
`ida_aug_conf`.

---

## 5. Building the inference payload

`team_code/orion_b2d_agent.py::run_step()` shows the full contract. It builds an
mmdet3d-style `results` dict per tick:

```python
results = {
  "img":           [6 x HxWx3 arrays],       # CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT
  "lidar2img":     np.stack(6 x 4x4),
  "lidar2cam":     np.stack(6 x 4x4),
  "cam_intrinsic": [lidar2img @ inv(lidar2cam) per cam],
  "can_bus":       np.zeros(18),             # see layout below
  "command":       command2nohot(cmd),       # scalar
  "ego_fut_cmd":   command2hot(cmd),         # one-hot
  "ego_pose":      4x4, "ego_pose_inv": 4x4,
  "lidar2ego":     4x4,
  "l2g_r_mat":     3x3, "l2g_t": 3,
  "timestamp":     step / 20,                # CARLA runs at 20 Hz
  "frame_idx":     step,
  "folder": " ", "scene_token": " ",
  "box_type_3d":   get_box_type('LiDAR')[0],
  "img_shape" / "ori_shape" / "pad_shape": stacked_imgs.shape,
}
```

The 18-element `can_bus` layout, exactly as the agent fills it:

| index | contents |
| --- | --- |
| 0, 1 | ego x, **-y** (CARLA→nuScenes handedness flip) |
| 3:7 | quaternion of `ego_theta = -compass + π/2` |
| 7 | speed |
| 10:13 | acceleration (index 11 negated) |
| 13:16 | **negated** angular velocity |
| 16 | `ego_theta` in radians |
| 17 | `ego_theta` in degrees |

Those sign flips are the single easiest thing to get wrong when porting. Indices 2, 8, 9
stay zero.

Then:

```python
results = self.inference_only_pipeline(results)              # mmdet3d test pipeline
batch   = mm_collate_to_batch_form([results], samples_per_gpu=1)
# move tensors to cuda; input_ids is a nested list of tensors and needs manual .to()
custom_wrap_fp16_model(self.model)
out = self.model(batch, return_loss=False)
traj = out[0]['pts_bbox']['ego_fut_preds'].cpu().numpy()
```

The predicted trajectory goes through `pid_controller.control_pid(traj, speed,
local_command_xy)` to produce `carla.VehicleControl(steer, throttle, brake)`. The agent
clips throttle to 0.75 and zeroes it above 5 m/s.

---

## 6. Outline for a custom script

For an open-loop / offline run, reuse the mmdet3d machinery rather than hand-rolling:

```python
import os
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset, build_dataloader

cfg = Config.fromfile('adzoo/orion/configs/orion_stage3_fp16.py')
cfg.model.pretrained = None

model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
load_checkpoint(model, f"{os.environ['MODELS']}/Orion/Orion.pth", map_location='cpu')
model = MMDataParallel(model.cuda().eval(), device_ids=[0])

dataset = build_dataset(cfg.data.test)
loader  = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=1,
                           dist=False, shuffle=False)

for data in loader:
    with torch.no_grad():
        out = model(return_loss=False, rescale=True, **data)
    traj = out[0]['pts_bbox']['ego_fut_preds']    # future ego waypoints
```

For a **new sensor source** (your own CARLA agent or a real rig), subclass
`OrionAgent` and override `sensors()` and `tick()`, keeping `run_step()`'s `results` dict
shape intact. The two things you must supply correctly are the per-camera `lidar2img` /
`lidar2cam` matrices and the `can_bus` vector — everything else is bookkeeping.

For VQA, the model also accepts `input_ids` in the batch; see the `orion_stage3_cot.py`
config for how the CoT prompt is threaded through.

---

## 7. Gotchas

- QT-Former carries history across frames. Open-loop batches must stay in temporal order,
  and a closed-loop agent must not be reset mid-route.
- `custom_wrap_fp16_model(self.model)` is called **inside** `run_step`, every tick, in the
  released agent. Harmless but wasteful; hoist it if latency matters.
- `input_ids` in the collated batch is a nested list, not a tensor — the agent loops two
  levels deep to move it to the device. A naive `.to(device)` over the batch will miss it.
- CoT inference is "quite slow" per upstream. Budget for it.
- Python 3.8 + cu118 is a hard pin from upstream; the vendored mmcv will not build against
  much newer stacks.
