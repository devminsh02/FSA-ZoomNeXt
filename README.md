# FSA-ZoomNeXt Case02

Standalone **case02_av_stage5** experiment package for FSA-ZoomNeXt on camouflaged object detection (COD) datasets.

This repository contains the training/evaluation entry point, the FSA-ZoomNeXt model implementation, COD dataset configuration, and utility scripts for RunPod/Linux experiments. Datasets, pretrained backbone weights, and trained checkpoints are not included.

## Experiment configuration

| Item | Setting |
|---|---|
| Case | `case02_av_stage5` |
| Model | `PvtV2B2_FSA_ZoomNeXt` |
| Backbone | PVTv2-B2 |
| Input | `image_m` only |
| Input size | `384 x 384` |
| Mid dimension | `48` |
| A-V gate mode | `stage5` |
| Main metrics | `S`, `wF`, `MAE`, `adpE`, `meanE`, `maxE` |
| Training sets | COD10K-train, CAMO-train |
| Test sets | CHAMELEON, CAMO-test, COD10K-test, NC4K |

## Repository layout

```text
.
├── configs/
│   ├── case02_train.py              # full training config
│   ├── case02_debug.py              # short smoke-test config
│   └── dataset_cod_runpod.yaml      # COD dataset paths
├── methods/
│   ├── backbone/                    # PVT/EfficientNet backbones
│   └── zoomnext/                    # ZoomNeXt and FSA-ZoomNeXt modules
├── scripts/                         # setup, train, eval, profiling helpers
├── tools/                           # preflight, metric summary, FLOPs tools
├── utils/                           # data I/O, metrics, optimizer, scheduler
├── main_for_fsa.py                  # train/evaluate entry point
├── requirements.txt                 # project dependencies except PyTorch
└── pyproject.toml                   # formatter/linter settings
```

## Requirements

- Linux environment is recommended.
- Python 3.9+ is recommended.
- CUDA-capable GPU is recommended for training.
- Install a PyTorch build that matches your CUDA/GPU environment before installing the project dependencies.

`requirements.txt` intentionally does **not** install PyTorch. This avoids overwriting a CUDA-specific PyTorch installation.

## Installation

```bash
git clone <your-repo-url>
cd FSA-ZoomNeXt-Case02-Only

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install PyTorch separately for your environment first.
# Example only; choose the command that matches your CUDA setup.
# python -m pip install torch torchvision torchaudio --index-url <pytorch-cuda-wheel-index>

python -m pip install -r requirements.txt
```

For RunPod/Blackwell environments, the setup helper can check and repair common CUDA/PyTorch and NumPy ABI issues:

```bash
bash scripts/runpod_setup.sh
```

## Dataset layout

Set `DATASETS_ROOT` to the parent directory that contains the COD datasets:

```bash
export DATASETS_ROOT=/path/to/COD/datasets
```

Expected layout:

```text
${DATASETS_ROOT}/
├── COD10K-v3/
│   ├── Train/
│   │   ├── Image/
│   │   ├── GT_Object/
│   │   ├── GT_Edge/        # optional; edge maps can be generated from masks
│   │   └── GT_Instance/    # optional for this trainer
│   └── Test/
│       ├── Image/
│       ├── GT_Object/
│       ├── GT_Edge/        # optional
│       └── GT_Instance/    # optional
├── CAMO-V.1.0-CVIU2019/
│   ├── Images/Train/
│   ├── Images/Test/
│   └── GT/
├── CHAMELEON/
│   ├── Imgs/
│   ├── GT/
│   └── Edge/               # optional
└── NC4K/
    ├── Imgs/
    ├── GT/
    └── Instance/           # optional
```

Check dataset paths before running training:

```bash
bash scripts/check_dataset_paths.sh
```

The scripts also try to auto-detect common RunPod dataset locations such as `/workspace/COD/datasets`.

## Quick smoke test

Use the debug config to verify imports, dataset paths, model construction, and a few training iterations:

```bash
export DATASETS_ROOT=/path/to/COD/datasets
export USE_AMP=0
USE_PRETRAINED=0 bash scripts/debug_case02.sh
```

By default, scripts use `DEVICE=cuda:0`. Override it when needed:

```bash
DEVICE=cpu USE_PRETRAINED=0 RUNPOD_SKIP_PREFLIGHT=1 bash scripts/debug_case02.sh
```

## Training

```bash
export DATASETS_ROOT=/path/to/COD/datasets
bash scripts/train_case02.sh
```

Useful environment overrides:

| Variable | Default | Purpose |
|---|---:|---|
| `PYTHON_BIN` | `python3` | Python executable used by shell scripts |
| `DEVICE` | `cuda:0` | Training/evaluation device |
| `DATASETS_ROOT` | auto-detected or `/workspace/COD/datasets` | Dataset parent directory |
| `OUTPUT_ROOT` | `./outputs_case02` | Training output root |
| `OUTPUT_DIR` | `${OUTPUT_ROOT}/case02_av_stage5` | Exact training output directory |
| `USE_PRETRAINED` | `1` for train, `0` for debug example | Load pretrained backbone weights |
| `USE_AMP` | config value | Override mixed precision, e.g. `USE_AMP=0` |
| `RUNPOD_SKIP_PREFLIGHT` | `0` | Skip RunPod preflight when set to `1` |
| `RUNPOD_AUTO_FIX` | `1` | Allow preflight auto-fixes when set to `1` |

Outputs are written under:

```text
outputs_case02/
outputs_case02_debug/
```

Checkpoint files include:

```text
state_latest.pth
state_best.pth
state_final.pth
checkpoint_latest.pth
checkpoint_best.pth
checkpoint_final.pth
```

## Evaluation

Evaluate a trained checkpoint and save prediction maps:

```bash
CKPT=$(find outputs_case02 -name state_best.pth | head -n 1)
bash scripts/eval_case02.sh "$CKPT"
```

Evaluation outputs are written under:

```text
outputs_case02_eval/
```

Metric summaries are saved as JSON/CSV files in the run log directory.

## Summarize metrics

```bash
bash scripts/summarize_case02.sh
```

This creates paper-style summary files under `outputs_case02/`:

```text
case02_summary_paper_metrics.csv
case02_summary_paper_metrics.md
```

## Params/FLOPs profiling

```bash
bash scripts/profile_case02_params_flops.sh
```

Use all supported profilers:

```bash
TOOL=all bash scripts/profile_case02_params_flops.sh
```

Profiling outputs are written under:

```text
outputs_profile_case02/
```

Notes:

- `fvcore` and `thop` use different counting conventions.
- `thop` reports MACs; multiply by 2 only if your comparison protocol defines FLOPs as multiply plus add.
- Keep one profiler convention throughout a comparison table.

## Troubleshooting

### PyTorch/CUDA architecture mismatch

If CUDA fails with a message such as `no kernel image is available for execution on the device`, run:

```bash
bash scripts/runpod_setup.sh
bash scripts/diagnose_cuda.sh
```

### NumPy/SciPy/albumentations import failure

If a NumPy 2.x ABI issue appears, run:

```bash
python tools/runpod_preflight.py --auto-fix --clean-pycache
```

The preflight helper pins the project stack to `numpy==1.26.4` and reinstalls compatible dependencies.

### BatchNorm failure with batch size 1

This package includes `SafeSimpleASPP` to avoid BatchNorm on `[B, C, 1, 1]` tensors in the ASPP global branch. Verify the patch with:

```bash
bash scripts/verify_lite_patch.sh
```

### CUDA out of memory

Recommended first steps:

```bash
export USE_AMP=0
bash scripts/train_case02.sh
```

If memory is still insufficient, lower `train.batch_size` in `configs/case02_train.py` and optionally increase `grad_acc_step`.

## GitHub release checklist

Before making the repository public:

- Add a license file if the code can be redistributed.
- Add citations or acknowledgements for ZoomNeXt, PVTv2, COD datasets, and any reused code.
- Do not commit datasets, pretrained weights, trained checkpoints, TensorBoard logs, or generated predictions.
- Report metrics only from reproducible runs and include the exact checkpoint/config used.

## License

No license file is included in this package yet. Add one before public release if redistribution is intended.
