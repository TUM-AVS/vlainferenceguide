# Orion-Lite — Inference Guide

[CVPRW 2026] A **vision-only** student distilled from the 7B ORION teacher. A 6-layer
decoder takes the teacher's visual queries and predicts the ego planning feature directly,
skipping the LLM forward pass entirely at inference. 0.1B parameters, 267 ms latency, and
it *beats* its teacher: 80.6 Driving Score vs ORION's 77.7 on Bench2Drive220.

---

> **Paths.** This drive is portable, so it will mount somewhere else on the target
> machine. Every absolute path below is written as `$MODELS`. Set it once per shell:
>
> ```bash
> export MODELS=/media/$USER/KINGSTON/models   # adjust to wherever the drive is mounted
> ```

## 1. What is in this folder

```
Orion-Lite/
├── Orion-Lite/                  # upstream code (tue-mps/Orion-Lite)
└── fused_ckpts/
    └── orion_lite.pth           # 3.3 GB — fused student checkpoint
```

"Fused" means the student decoder has been merged with the retained ORION perception
modules into one self-contained checkpoint. This is the only weight file you need for
evaluation — no LLM, no `pretrain_qformer`, no `Orion.pth`.

The matching run config ships in the repo:

```
Orion-Lite/distill/results/orion_student_with_mimic_loss/config.json
```

which is the same content as `configs/orion_lite.json`:
`num_layers: 6, input_dim: 4096, hidden_dim: 1024, output_dim: 4096, num_heads: 16`,
with feature-mimic, boundary and collision losses enabled.

The upstream README points at `eval/fused_ckpts/orion_lite.pth`. Your copy lives one level
up, so either pass the absolute path or link it:

```bash
cd $MODELS/Orion-Lite/Orion-Lite
mkdir -p eval/fused_ckpts
ln -s $MODELS/Orion-Lite/fused_ckpts/orion_lite.pth eval/fused_ckpts/
```

---

## 2. Building the environment

Same lineage as ORION — Python 3.8, vendored `mmcv`.

```bash
cd $MODELS/Orion-Lite/Orion-Lite
conda create -n orion-lite python=3.8 -y
conda activate orion-lite

# CUDA 11.8
pip install torch==2.4.1+cu118 torchvision==0.19.1+cu118 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu118
# or CUDA 12.4
# pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1 \
#     --index-url https://download.pytorch.org/whl/cu124

pip install -v -e .
pip install -r requirements.txt
```

Unlike ORION, this one offers a cu124 build path, which is friendlier to newer drivers.

### Hardware requirements

The lightest model in the collection by a wide margin: 3.3 GB of weights, 0.1B parameters,
no LLM in the inference path, 267 ms measured latency. It runs on modest hardware, which
makes it the obvious first thing to stand up when bringing a new machine online.

---

## 3. Which script to run

One entry point covers both workflows:

### Open-loop

```bash
cd $MODELS/Orion-Lite/Orion-Lite
python eval/scripts/evaluate_fused_checkpoint.py \
    --task openloop \
    --config-json distill/results/orion_student_with_mimic_loss/config.json \
    --fused-ckpt $MODELS/Orion-Lite/fused_ckpts/orion_lite.pth \
    --gpus 1 \
    --base-port 29513
```

### Closed-loop (CARLA / Bench2Drive220)

```bash
python eval/scripts/evaluate_fused_checkpoint.py \
    --task closedloop \
    --config-json distill/results/orion_student_with_mimic_loss/config.json \
    --fused-ckpt $MODELS/Orion-Lite/fused_ckpts/orion_lite.pth \
    --mode full
```

All flags:

| Flag | Applies to | Meaning |
| --- | --- | --- |
| `--task` | both | `openloop` or `closedloop` (required) |
| `--config-json` | both | distilled run `config.json` (required) |
| `--fused-ckpt` | both | fused checkpoint (required) |
| `--mode` | closed-loop | `preflight` (default), `full`, `postprocess`, `all` |
| `--gpus` | open-loop | GPU count, default 1 |
| `--base-port` | open-loop | distributed master port, default 29503 |
| `--orion-root` | open-loop | original ORION repo root for data defaults |
| `--data-root` / `--info-root` / `--log-root` | open-loop | path overrides |
| `--b2d-root` | closed-loop | Bench2Drive repo root |
| `--reference-summary` | closed-loop | reference `summary.json` for postprocess |
| `--dry-run` | both | print the resolved command, run nothing |

**Use `--dry-run` first.** It prints the exact underlying command, which is the fastest way
to see which data paths it resolved and whether they exist.

Start closed-loop with the default `--mode preflight` before committing to `full` — the
full Bench2Drive220 sweep is long.

Reference results ship in `eval/eval_results/` for comparison.

---

## 4. Preferred input type

**CARLA.** Identical to ORION: Bench2Drive220 closed-loop and Bench2Drive open-loop.

It is distilled *from* ORION on ORION's own data, so it inherits the CARLA domain and the
6-camera Bench2Drive rig exactly. No nuScenes/NAVSIM path, no real-image evaluation.

The distillation data itself is collected from the teacher (`data_collection/`), one
compressed `.npz` per frame holding visual queries, the teacher planning token, and
planning supervision — but that path is for training, not inference.

---

## 5. Building the inference payload

Closed-loop inference uses `team_code/orion_b2d_agent.py`, which is inherited from ORION
with the LLM branch removed. The per-tick `results` dict is therefore the **same contract
documented in [`Orion/README.md`](../Orion/) §5** — 6 camera images, `lidar2img`/`lidar2cam`, the
18-element `can_bus` vector with its sign flips, `command`/`ego_fut_cmd`, ego poses, and
the mmdet3d shape bookkeeping.

The differences that matter:

- **No `input_ids`.** There is no language input at inference; the student never runs an
  LLM. Anything in the ORION payload related to tokenized prompts is gone.
- The decoder consumes **teacher visual queries** of `input_dim: 4096` and emits an ego
  planning feature of `output_dim: 4096`, which the retained planning head turns into
  waypoints.
- Output is still `out[0]['pts_bbox']['ego_fut_preds']`, fed to the same PID controller to
  produce `carla.VehicleControl`.

For closed-loop, wire it into Bench2Drive the same way:

```bash
TEAM_AGENT=team_code/orion_b2d_agent.py
TEAM_CONFIG=<config>+<fused_ckpt_path>
```

though in practice `evaluate_fused_checkpoint.py --task closedloop` assembles this for you.

---

## 6. Outline for a custom script

The supported path is the wrapper above. To go lower-level:

```python
import os, json, torch
from distill.student_model_with_orion_loss import OrionMimicModel

cfg = json.load(open("distill/results/orion_student_with_mimic_loss/config.json"))

model = OrionMimicModel(
    num_layers=cfg["num_layers"],
    input_dim=cfg["input_dim"],       # 4096  teacher visual queries
    hidden_dim=cfg["hidden_dim"],     # 1024
    output_dim=cfg["output_dim"],     # 4096  predicted ego planning feature
    num_heads=cfg["num_heads"],
    dropout=cfg["dropout"],
)
sd = torch.load(f"{os.environ['MODELS']}/Orion-Lite/fused_ckpts/orion_lite.pth",
                map_location="cpu")
model.load_state_dict(sd, strict=False)
model.cuda().eval()

with torch.no_grad():
    ego_plan_feature = model(visual_queries)   # [B, N, 4096] -> [B, 4096]
```

To run the whole perception→planning stack on your own frames, subclass the agent in
`team_code/orion_b2d_agent.py` and override `sensors()` / `tick()` while keeping the
`results` dict shape — exactly as described for ORION.

Inspect the fused checkpoint's key layout before assuming a plain `load_state_dict` works:

```bash
python -c "import torch; sd=torch.load('fused_ckpts/orion_lite.pth', map_location='cpu'); \
print(type(sd)); print(list(sd.keys())[:20] if isinstance(sd, dict) else '')"
```

`export_distill_fused_ckpt.py` in `eval/scripts/` is the script that produced it and is the
authoritative reference for that layout.

---

## 7. Gotchas

- Pass the **fused** checkpoint, not a raw `distill/runs/<name>/` training checkpoint. The
  public eval path only accepts fused.
- `config.json` and the checkpoint must come from the same run. Mismatched `num_layers` or
  `hidden_dim` will load with `strict=False` and then produce garbage silently.
- `--mode` defaults to `preflight`, so a plain closed-loop invocation does **not** run the
  full benchmark. Pass `--mode full` when you mean it.
- Comfortness is notably worse than the teacher (10.3 vs 17.4) even though DS and SR are
  better — the distilled planner is jerkier. Relevant if you care about ride quality.
