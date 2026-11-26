# AMCS-TCN (FC head) on UT-HAR

Fork of [AMCS-TCN-by-BoYuan](https://github.com/boyuanzhang759-rgb/AMCS-TCN-by-BoYuan)
(Zhang et al., *Complex & Intelligent Systems* 12:146, 2026), set up to train only `AMCS_TCN_FC` on UT-HAR.

Changes vs. upstream:
- Added `datasets/csi_dataset.py` (UT-HAR and SSHAR ESP loaders, missing upstream) and `requirements.txt`.
- Added `summarize_folds.py` (SSHAR ESP 5-fold summary + McNemar) and `kaggle.txt` (Kaggle cell).
- All dataset / training settings live in `config.py` (class names, number of classes, antennas,
  subcarriers, time steps, class weights, LR schedule, early stopping, noise).
- `AMCS_TCN` / `AMCS_TCN_FC` accept any number of antennas, subcarriers and time steps;
  the FC input size is computed from `time_steps`. Old checkpoints still load.
- Other models (GAP head, baselines) are commented out in `main.py` / `run_all.py`.

## Data

UT-HAR in SenseFi format (the `.csv` files are NumPy binaries):

```
UT_HAR/
  data/X_train.csv  X_val.csv  X_test.csv   # (N, 250, 90)
  label/y_train.csv y_val.csv  y_test.csv   # (N,) labels 0..6
```

The data is not in this repo. Locally the default path is set in `config.py`; on Kaggle the
loader searches `/kaggle/input` automatically. Use `--data_path` to point anywhere else.

### SSHAR ESP (`--dataset SSHAR_ESP`), protocol v5

```
sshar_amp_interp/room_02/esp/rx_{00,01,02}/subject_ZZ/amp_actAA_posBB_dirCC_repDD.npy   # (1, 56, 1000)
```

`--data_path` = the room folder (contains `esp/`); a parent folder also works (searched below).

Follows [docs/SSHAR_ESP_protocol_v5.md](docs/SSHAR_ESP_protocol_v5.md) (same protocol as WiFormer v5).
The 3 ESP32 receivers (1 antenna each) become the 3 AMCS streams: input `(3, 1000, 56)`. Room 02,
10 subjects. 7 classes: act01-04, 06, 07 plus `static` (act05 + act08), no class weights.
Split: **cross-user 5-fold, 6:2:2** (`--user_case 0..4`): test = subject pair f, val = pair (f + 1) mod 5,
train = the other 6 subjects -> 3840 / 1280 / 1280. Fold 0: train 01,03,04,09,11,12 / val 02,10 / test 13,14.

## Experiment protocol

Batch 32, Adam, lr 0.001 (paper Table 1), StepLR(20, 0.5) and Gaussian jitter 0.02 as in the authors'
code; checkpoint = best val accuracy.

- SSHAR ESP: **100 epochs, no early stopping**, val-accuracy ties keep the earliest epoch, one seed (42).
  Primary metric: **accuracy on the 6 action classes** (predicting `static` counts as wrong); also
  7-class accuracy and macro F1. Mean ± std (ddof=1) over the 5 folds with `summarize_folds.py`.
- UT-HAR: fixed SenseFi split, early stopping after 10 epochs without val improvement, ties keep the
  latest epoch (authors' `>=`), several seeds.

```
python run_all.py --dataset SSHAR_ESP --user_case 0     # -> results/sshar_esp_user_c0_amcs_tcn/
python summarize_folds.py --root results                # after the 5 folds
```

Shared Kaggle variables, CLI flags, run naming and result layout: [docs/kaggle_run_convention.md](docs/kaggle_run_convention.md).

## Signal preprocessing

`datasets/preprocess.py` implements the paper's serial denoising (low-pass -> Hamming -> Kalman,
along time, per sample). Defaults and parameters are in `config.PREPROCESS` (the paper gives none).
Select filters with `--filters`, e.g. the Fig. 10 ablation:

```
python run_all.py --filters none
python run_all.py --filters lowpass
python run_all.py --filters lowpass hamming
python run_all.py                      # lowpass hamming kalman (default)
```

## Run on Kaggle

SSHAR ESP: paste [kaggle.txt](kaggle.txt) into one Kaggle cell (notebook settings: **GPU**,
**Internet = On**) and edit only the config block (`FOLDS`, `FILTERS`, `NORMALIZE`). Each fold is one run:

```
python -u run_all.py --dataset SSHAR_ESP --filters none --user_case 0 \
    --data_path <room folder containing esp/> --results_dir results --run_name sshar_esp_user_c0_amcs_tcn
```

```
results/sshar_esp_user_c<fold>_<variant>/
  summary.txt          # fold + subjects, sizes, acc 6 actions / acc 7 classes / P / R / F1 on test (+ val)
  summary.csv, config.json, environment.json
  best.pth, history.csv, curve.png
  test/  predictions.csv (sample,true,pred,subject,file,correct,p_*), metrics.json,
         cm.png, cm_normalized.png, confusion_matrix.csv, per_class_metrics.csv, ...
  val/   (same files on the val set, same checkpoint)
```

UT-HAR: `python run_all.py --dataset UT_HAR --filters none` (fixed SenseFi split; results in
`results/<RUN>/AMCS_TCN_FC/seed_<s>/`).

Clone into `/kaggle/working` so outputs are kept after the session.

For a private repo, store a GitHub token in Kaggle *Add-ons → Secrets* (e.g. `GITHUB_TOKEN`) and clone with:

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone https://{token}@github.com/<user>/<repo>.git
```

## Run locally

```
pip install -r requirements.txt
python main.py
python run_all.py --seeds 42 3407
```
