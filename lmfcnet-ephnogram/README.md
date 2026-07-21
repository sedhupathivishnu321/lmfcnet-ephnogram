# LMFCNet: Lightweight Multimodal Feature Cross Network for ECG–PCG Analysis

A complete, modular, research-grade PyTorch pipeline for synchronized ECG +
PCG analysis on the **EPHNOGRAM** dataset (WFDB format only), built around a
novel lightweight architecture — **LMFCNet** — designed for embedded
(STM32 / CMSIS-NN / TFLite Micro) deployment.

- **Model size:** 27,970 parameters (28.0K, still well under the 100K
  budget), ~109 KB in float32, expected comfortably under 0.5 MB after INT8
  quantization.
- **Real 2-class (and optional 4-class) labels** derived from EPHNOGRAM's
  own metadata — see *"Critical fix"* below.
- **All parameters are config-driven** — see `config.yaml`, no hardcoded
  constants anywhere in `src/`.
- Live **% progress bars** during training (per-batch and overall).
- Full evaluation **report** (confusion matrix, MCC, F1 curve, ROC-AUC,
  accuracy/precision/recall, MSE, training/validation loss curves,
  efficiency) exported as both **PNG images** and a **multi-sheet Excel
  workbook**.

---

## 0. Critical fix: real labels instead of a filename guess

If you trained an earlier version of this project and saw something like:

```
Class counts: [0, 29375] -> ...
val_auc=0.5000 ... (repeating every epoch)
```

that means **every window got the same label** — the model had nothing to
learn, which is exactly why `train_loss` collapsed to `0.0000` instantly
while `val_auc` sat at 0.5 (random guessing) for the rest of training.

The root cause was a placeholder label function that guessed a class from
the record filename (e.g. "ends with 0001"). That has been replaced with
**`src/preprocessing/metadata.py`**, which reads EPHNOGRAM's own
`ECGPCGSpreadsheet.csv` (bundled at `data/ECGPCGSpreadsheet.csv` — this is
real, public PhysioNet metadata, not fabricated) and its `Recording
Scenario` column to derive genuine labels:

- **`label_mode: binary`** (default) → Rest (0) vs. Exercise (1)
- **`label_mode: multiclass`** → 4-way: `rest` / `walk` / `bike` /
  `treadmill_bruce` (set `model.num_classes: 4` to match)

Records whose ECG/PCG notes say "Disconnected" or "Very noisy" are
automatically excluded before windowing. `build_hdf5_dataset` now also logs
the resulting class distribution and raises a loud error if fewer than 2
classes end up in the built dataset, so this failure mode can never happen
silently again.

## 1. Project Structure

```
lmfcnet-ephnogram/
├── scripts/
│   └── download_data.py         # cross-platform WFDB-only PhysioNet S3 download
├── data/
│   ├── WFDB/                    # EPHNOGRAM *.hea/*.dat files land here (gitignored)
│   └── ECGPCGSpreadsheet.csv    # real EPHNOGRAM metadata (bundled)
├── src/
│   ├── config.py                # typed YAML config loader
│   ├── preprocessing/
│   │   ├── verify.py             # WFDB record validation + report
│   │   ├── metadata.py            # real Rest/Exercise (or 4-class) labels + bad-record filtering
│   │   ├── filter.py              # Bessel/Butterworth/Cheby1/Elliptic/FIR + notch
│   │   ├── quality.py             # NaN/Inf/flat/clip/noise + Signal Quality Index
│   │   ├── normalization.py       # Z-score / Min-Max / Robust / Decimal
│   │   ├── windows.py             # 5s windows, 50% overlap, rejection
│   │   └── hdf5.py                # full pipeline -> compressed HDF5 dataset
│   ├── dataset/
│   │   ├── loader.py               # PyTorch Dataset + subject-wise split
│   │   ├── augment.py              # noise/shift/scale/stretch/crop/mixup
│   │   └── sampler.py              # class-balanced sampler + feature-space SMOTE
│   ├── models/
│   │   ├── layers.py                # depthwise-separable conv, multi-scale conv, residual, SE block
│   │   ├── backbone.py              # per-modality multi-scale CNN backbone
│   │   ├── attention.py             # ECG<->PCG cross-attention
│   │   ├── fusion.py                # feature fusion head
│   │   └── lightweight_model.py     # LMFCNet assembly
│   ├── training/
│   │   ├── losses.py                 # CrossEntropy / label smoothing / focal
│   │   ├── metrics.py                # accuracy/P/R/F1/MCC/MSE/ROC-AUC/F1-curve/FLOPs/latency
│   │   ├── train.py                  # AdamW + cosine schedule + early stopping + live % progress bars
│   │   ├── validate.py               # validation loop
│   │   ├── test.py                   # held-out test + full report (JSON + plots + Excel)
│   │   └── report.py                 # PNG plots + multi-sheet Excel workbook generator
│   └── export/
│       ├── onnx_export.py            # PyTorch -> ONNX
│       └── tflite_export.py          # ONNX -> TF SavedModel -> TFLite -> INT8
├── outputs/
│   ├── plots/                  # confusion_matrix.png, f1_curve.png, training_curves.png, ...
│   └── lmfcnet_report.xlsx     # Summary / Training History / Test Metrics / Efficiency sheets
├── weights/                    # checkpoints
├── logs/
├── config.yaml
└── requirements.txt
```

## 2. Setup

```bash
git clone <this-repo-url>
cd lmfcnet-ephnogram
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (cmd/PowerShell):
.venv\Scripts\activate

pip install -r requirements.txt
```

Download the EPHNOGRAM dataset (WFDB version only — the `MAT/` folder of
MATLAB duplicates is never downloaded) directly from PhysioNet's public,
no-sign-required AWS S3 bucket:

```bash
python scripts/download_data.py
# or a custom destination:
python scripts/download_data.py --dest data/WFDB
```

This installs `awscli` into the current environment if needed and runs
`aws s3 sync --no-sign-request s3://physionet-open/ephnogram/1.0.0/WFDB/ data/WFDB/`
under the hood — plain Python + `{sys.executable} -m ...` throughout, so it
works identically on Windows, macOS, and Linux (no `wget`/`find`/`wc`, and
no dependency on `aws` being on `PATH`).

`data/ECGPCGSpreadsheet.csv` (the real per-record metadata: subject ID,
age, gender, and — crucially — the `Recording Scenario` used for labels) is
already bundled, so no extra download is needed for labeling. If you want
the latest copy anyway: `https://physionet.org/files/ephnogram/1.0.0/ECGPCGSpreadsheet.csv`.

All records are read exclusively via:

```python
import wfdb
record = wfdb.rdrecord("data/WFDB/ECGPCG0001")
```

The `MAT/` version is never used anywhere in this codebase.

## 3. Training Guide (Phases 2–9)

Run each phase from the project root (so `src` is importable) or via
`python -m`:

```bash
# Phase 3 — verify every WFDB record, produce outputs/dataset_report.csv
python -m src.preprocessing.verify

# Phase 4–6 — filter, normalize, window, build compressed HDF5 dataset
# (uses data/ECGPCGSpreadsheet.csv for real Rest/Exercise labels)
python -m src.preprocessing.hdf5

# Phase 9 — train LMFCNet (AdamW, cosine LR, early stopping)
# Shows a live progress bar with % complete for every epoch's batches
# AND for the overall run, e.g.:
#   Epoch 003/100: 45%|====>     | loss=0.4213 pct=45%
#   Overall training progress: 3%|>   | overall_pct=3.0% val_f1=0.81 val_mcc=0.64
python -m src.training.train

# Phase 9 — evaluate on the held-out test split; writes:
#   outputs/test_report.json           (raw numbers)
#   outputs/plots/*.png                (confusion matrix, F1 curve, training
#                                        curves, metrics bar, efficiency bar)
#   outputs/lmfcnet_report.xlsx        (Summary / Training History /
#                                        Test Metrics / Efficiency sheets)
python -m src.training.test
```

All hyperparameters (filter type/order, window length/overlap, split
ratios, optimizer, loss, epochs, label mode, etc.) live in `config.yaml` —
edit that file rather than the code to change behavior.

### Label mode

`config.yaml -> dataset.label_mode`:

- `binary` (default): Rest (0) vs. Exercise (1) — set `model.num_classes: 2`
- `multiclass`: `rest` / `walk` / `bike` / `treadmill_bruce` — set
  `model.num_classes: 4`

Labels come from EPHNOGRAM's own `Recording Scenario` metadata field (see
Section 0), not a filename guess.

## 4. Evaluation Report (images + Excel)

`python -m src.training.test` calls `src/training/report.py`, which produces
**every requested metric as both a chart and a spreadsheet row**:

| Metric | PNG | Excel sheet |
|---|---|---|
| Confusion matrix | `outputs/plots/confusion_matrix.png` | `Test Metrics` (full matrix table) |
| MCC | `outputs/plots/metrics_bar.png` | `Test Metrics`, `Summary` |
| F1 curve (vs. threshold) | `outputs/plots/f1_curve.png` | — (curve is image-only; peak value is in `Test Metrics`) |
| Accuracy / Precision / Recall / F1 | `outputs/plots/metrics_bar.png` | `Test Metrics`, `Summary` |
| MSE | — | `Test Metrics`, `Summary` |
| Training / validation loss curves | `outputs/plots/training_curves.png` | `Training History` (raw per-epoch values + an embedded native Excel line chart) |
| Efficiency (latency, FLOPs, params, size) | `outputs/plots/efficiency.png` | `Efficiency`, `Summary` |

The **`Summary`** sheet's cells are live Excel **formulas** (`=MAX(...)`,
`=INDEX/MATCH(...)`, cross-sheet references) pulling from `Training
History`/`Test Metrics`/`Efficiency` — never hardcoded numbers — so it
stays correct if you re-run training and regenerate the workbook. Every
sheet uses Arial throughout for a clean, professional look.

If you ever edit `report.py` and add new formulas, re-run
`python /mnt/skills/public/xlsx/scripts/recalc.py outputs/lmfcnet_report.xlsx`
(or open/save once in Excel/LibreOffice) so the cached formula values are
populated — `openpyxl` writes formulas as text with no cached result until
something recalculates them.

## 5. Model: LMFCNet

```
ECG ─▶ Multi-scale Depthwise CNN (k=3,7,15) ─▶ Residual×4 ─┐
                                                              ├─▶ Cross-Attention ─▶ Fusion ─▶ Classifier
PCG ─▶ Multi-scale Depthwise CNN (k=3,7,15) ─▶ Residual×4 ─┘
```

- Each branch: a **multi-scale depthwise-separable stem** — parallel
  kernel sizes (default `[3, 7, 15]`) fused by a 1×1 conv, so the network
  captures fine (QRS/S1-S2 detail), medium, and coarse (rhythm-level)
  temporal structure in the same layer — followed by 4 residual
  depthwise-separable blocks → Squeeze-Excitation channel attention →
  average-pool downsample.
- **Cross-attention:** bidirectional scaled dot-product attention lets ECG
  features attend to PCG features and vice versa, projected into a shared
  space (`attention_dim`, default 48) to control parameter growth.
- **Fusion:** global-average-pool each branch, concatenate, project through
  a small MLP with dropout.
- **Classifier:** 2-layer MLP head.

Verify parameter budget any time:

```bash
python -m src.models.lightweight_model
# LMFCNet parameters: 27,970 (28.0K)
```

## 6. Export & Embedded Deployment (Phase 10)

```
PyTorch → ONNX → TensorFlow SavedModel → TFLite → INT8 → CMSIS-NN → STM32
```

```bash
# PyTorch -> ONNX (verified working — produces outputs/lmfcnet.onnx)
python -m src.export.onnx_export

# ONNX -> TFLite (float) + TFLite (INT8) for STM32/CMSIS-NN
# Requires the heavier "export" extras:
pip install onnx2tf tensorflow --break-system-packages
python -m src.export.tflite_export
```

`tflite_export.py`'s INT8 path uses a representative-dataset generator for
calibration; swap the random placeholder in
`_representative_dataset_factory` for real training-split windows before
deploying, so the quantization ranges reflect your actual signal
distributions.

### STM32 deployment guide (outline)

1. Convert `outputs/lmfcnet_int8.tflite` to a C array with
   `xxd -i lmfcnet_int8.tflite > lmfcnet_model.h` (or STM32CubeAI's
   converter, which also reports RAM/Flash estimates directly).
2. Import into STM32CubeIDE / STM32CubeAI as a **TFLite Micro** or
   **CMSIS-NN** network; STM32CubeAI will map supported ops to
   CMSIS-NN kernels automatically where available.
3. Allocate a static tensor arena sized per STM32CubeAI's memory report
   (typically a few tens of KB for a ~11K-parameter INT8 model).
4. On-device inference loop: read 5s @ (500 Hz ECG / 1000 Hz PCG) buffer →
   quantize per the exported model's input scale/zero-point → invoke →
   dequantize logits → argmax.
5. Benchmark actual latency, RAM, and Flash usage on target hardware and
   compare against the FLOPs/latency numbers in `outputs/test_report.json`
   (produced on your training machine as a reference baseline).

## 7. Research Comparison Baselines

`src/training/metrics.py` exposes `count_flops` and `measure_inference_time`
so LMFCNet can be benchmarked head-to-head against MobileNetV2/V3,
ShuffleNetV2, EfficientNet-Lite, TinyConvNeXt, and DS-CNN on: accuracy,
F1, latency, memory, model size, parameter count, and FLOPs. Implement each
baseline as an alternate `nn.Module` and reuse the same `train.py` /
`test.py` / `metrics.py` entry points for a fair comparison.

## 8. Verification Performed During Development

Because this sandbox has no live network access to download the actual
EPHNOGRAM WFDB signal files, the full pipeline was validated end-to-end on
**synthetic** WFDB records named to match real EPHNOGRAM record IDs (so the
real `data/ECGPCGSpreadsheet.csv` metadata joins correctly), with
genuinely different heart rates for "Rest" vs "Exercise" records:

- ✅ `metadata.py` — parses the real metadata CSV, correctly derived
  **30 rest / 50 exercise** windows from real `Recording Scenario` labels
  (previously: a filename-guess heuristic produced 0 rest / 29,375 exercise
  — a degenerate single-class dataset)
- ✅ `verify.py` — reads and validates records, confirms ECG+PCG channels present
- ✅ `hdf5.py` — baseline removal → bandpass (with automatic Nyquist-safe
  cutoff clamping) → notch → resample → normalize → window → HDF5 (gzip),
  logs the resulting class distribution and errors loudly if <2 classes
  are produced
- ✅ `loader.py` — subject-wise split with no leakage, correct tensor shapes
- ✅ `lightweight_model.py` — forward pass with mismatched ECG/PCG lengths,
  **27,970 parameters** (28.0K) with the new multi-scale conv stem
- ✅ `train.py` — full training loop with live per-batch and overall %
  progress bars; loss genuinely decreases across epochs (0.66→0.52) and
  val ROC-AUC reaches 0.84–1.0, confirming the model is actually learning
  the Rest/Exercise distinction (not just memorizing one class)
- ✅ `test.py` / `report.py` — full metrics (accuracy, precision, recall,
  F1, MCC, MSE, ROC-AUC), all 5 PNG plots rendered and visually inspected,
  Excel workbook's 12 formulas recalculated with **zero errors**
  (`recalc.py` → `{"status": "success", "total_errors": 0}`) and spot-checked
  against the raw JSON report
- ✅ `onnx_export.py` — exports and validates a working ONNX graph

Swap in the real EPHNOGRAM WFDB files under `data/WFDB/` and everything
above runs unchanged — no code changes needed, only real data.
