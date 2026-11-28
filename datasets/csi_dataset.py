"""CSI loaders for AMCS-TCN. Every sample is returned as (antennas, time_steps, subcarriers).

Two on-disk formats (config: DATASETS[...]['format']):

'sensefi' (UT-HAR; the .csv files are actually NumPy binaries):
    <data_path>/data/X_{train,val,test}.csv   -> (N, T, antennas * subcarriers), antenna-major
    <data_path>/label/y_{train,val,test}.csv  -> (N,) integer labels 0..num_classes-1
    (UT-HAR verified antenna-major: adjacent-column correlation breaks exactly at 29|30 and 59|60.)

'sshar' (SSHAR ESP, one .npy per receiver per recording), protocol docs/SSHAR_ESP_protocol_v5.md:
    <data_path>/<device>/rx_YY/subject_ZZ/amp_actAA_posBB_dirCC_repDD.npy -> (ant, sub, T)
    data_path = one room folder (config.build_config finds the folder holding <device>/ below the
    given path). The receivers in `rx_list` are stacked into
    rx * ant streams (ESP32: 3 rx x 1 ant = 3 streams, 56 subcarriers). Labels: `labels` maps the act id
    in the file name to a class (v5: 7 classes, act05 and act08 -> 'static').
    Split: cross-user 5-fold, 6:2:2. The 10 subjects form 5 fixed pairs (SSHAR_USER_PAIRS); fold f:
    test = pair f, val = pair (f + 1) mod 5, train = the other 6 subjects -> 3840 / 1280 / 1280.
    Sample order: subject ascending, then file name ascending (rx_00 listing), never shuffled; the
    (subject, file) of every sample is kept in CSIDataset.meta.

Pipeline (both formats): optional denoising (datasets/preprocess.py, per series, along time, at the
raw rate) -> optional time downsampling (mean over blocks of raw_T // time_steps samples) ->
optional scaling. normalize='minmax' uses the TRAIN split's global min/max (computed after the steps
above) for every split (SenseFi normalizes each split with its own statistics, which leaks test info);
normalize='zscore_sample' standardizes every (sample, stream, subcarrier) series over time,
(x - mean_T) / (std_T + 1e-6) with the unbiased std (one std per subcarrier: every subcarrier ends up
with the same scale); normalize='zscore_rx' is the WiFormer v5 normalization: minus mean_T per
(sample, stream, subcarrier), divided by ONE unbiased std per (sample, stream) computed over all
subcarriers and time (keeps the relative strength of the subcarriers). Neither uses dataset
statistics; both remove the absolute amplitude level. normalize='none' feeds the values as-is.
"""
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.preprocess import apply_filters

_cache = {}

SSHAR_PATTERN = re.compile(r'act(\d+)_pos(\d+)_dir(\d+)_rep(\d+)')
SSHAR_SPLIT_VERSION = 'v5'  # đổi khi sửa cách chia để cache trên đĩa không bị dùng nhầm

# Protocol v5 (docs/SSHAR_ESP_protocol_v5.md mục 2), giống hệt WiFormer v5 (datasets.py):
# 10 người ghép thành 5 cặp cố định; fold f: test = cặp f, val = cặp (f + 1) mod 5, train = 6 người còn lại.
SSHAR_ALL_SUBJECTS = [1, 2, 3, 4, 9, 10, 11, 12, 13, 14]
SSHAR_USER_PAIRS = [(13, 14), (2, 10), (3, 11), (1, 9), (4, 12)]
SSHAR_NUM_FOLDS = len(SSHAR_USER_PAIRS)

# act trong tên file -> lớp (mục 3): nằm im (act05) và phòng trống (act08) gộp thành 'static'
SSHAR_LABEL_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 5: 6, 8: 6}
SSHAR_CLASS_NAMES = ['sit_down', 'stand_up', 'pick_up', 'fall', 'walk', 'run', 'static']
SSHAR_ACTION_CLASSES = [0, 1, 2, 3, 4, 5]  # thước đo chính: accuracy trên 6 lớp hành động

# Cache mảng thô của từng split ra đĩa (.npy) để lần chạy sau trong cùng phiên nạp nhanh.
# Mặc định bật trên Kaggle (/tmp/csi_cache); đặt CSI_CACHE_DIR="" để tắt, hoặc trỏ thư mục khác.
CACHE_DIR = os.environ.get('CSI_CACHE_DIR', '/tmp/csi_cache' if os.path.isdir('/kaggle/working') else '')
LOAD_WORKERS = int(os.environ.get('CSI_LOAD_WORKERS', '16'))  # số luồng đọc file song song


def _log(msg):
    print(msg, flush=True)


def clear_cache():
    """Free the raw / filtered arrays kept between CSIDataset constructions."""
    _cache.clear()


# ---------------------------------------------------------------- raw loaders -> (N, A, T, S) float32

def _load_sensefi(data_path, split, antennas, subcarriers):
    x = np.load(os.path.join(data_path, 'data', f'X_{split}.csv')).astype(np.float32)
    y = np.load(os.path.join(data_path, 'label', f'y_{split}.csv')).astype(np.int64)
    n = len(x)
    if x.reshape(n, -1).shape[1] % (antennas * subcarriers):
        raise ValueError(f"{split}: data shape {x.shape} incompatible with antennas={antennas}, "
                         f"subcarriers={subcarriers}")
    x = x.reshape(n, -1, antennas, subcarriers).transpose(0, 2, 1, 3)  # (N, T, A, S) -> (N, A, T, S)
    return np.ascontiguousarray(x), y


def sshar_user_folds(fold=0):
    """(train, val, test) subject ids of cross-user fold `fold` (protocol v5, 6:2:2)."""
    if not 0 <= fold < SSHAR_NUM_FOLDS:
        raise ValueError(f"fold (--user_case) must be 0..{SSHAR_NUM_FOLDS - 1}, got {fold}")
    test = list(SSHAR_USER_PAIRS[fold])
    val = list(SSHAR_USER_PAIRS[(fold + 1) % SSHAR_NUM_FOLDS])
    train = [s for s in SSHAR_ALL_SUBJECTS if s not in test + val]
    return train, val, test


def sshar_user_split_of(subject_id, fold=0):
    _, val, test = sshar_user_folds(fold)
    return 'test' if subject_id in test else 'val' if subject_id in val else 'train'


def _label_map(labels):
    """`labels`: dict {act: class} (v5) or list of acts (act -> index in the list)."""
    if isinstance(labels, dict):
        return {int(a): int(c) for a, c in labels.items()}
    return {int(a): i for i, a in enumerate(labels)}


_index_cache = {}


def _sshar_index(data_path, device, rx_list, labels, user_case=0):
    """[(split, label_idx, [file per rx], subject_id)] for every recording present in all receivers.

    Order: subject folder, then file name (rx_00), ascending. Built once per argument set;
    existence is checked with one directory listing per (receiver, subject) instead of one stat per
    file (much faster on network file systems).
    """
    sshar_user_folds(user_case)  # kiểm tra số fold
    key = _key(os.path.abspath(data_path), device, rx_list, labels, user_case)
    if key in _index_cache:
        return _index_cache[key]
    room, label_map, index = Path(data_path), _label_map(labels), []
    first = room / device / rx_list[0]
    if not first.is_dir():
        raise FileNotFoundError(f"{first} not found (data_path must contain {device}/{rx_list[0]}/)")
    for subject in sorted(p.name for p in first.iterdir() if p.is_dir() and p.name.startswith('subject')):
        listing = {rx: set(os.listdir(room / device / rx / subject))
                   if (room / device / rx / subject).is_dir() else set() for rx in rx_list}
        for name in sorted(n for n in listing[rx_list[0]] if n.endswith('.npy')):
            m = SSHAR_PATTERN.search(name)
            if m is None or int(m.group(1)) not in label_map:
                continue
            act = int(m.group(1))
            missing = [rx for rx in rx_list if name not in listing[rx]]
            if missing:
                raise FileNotFoundError(f"{name} missing in {missing} ({room.name}/{subject})")
            files = [room / device / rx / subject / name for rx in rx_list]
            sid = int(subject.split('_')[1])
            index.append((sshar_user_split_of(sid, user_case), label_map[act], files, sid))
    if not index:
        raise FileNotFoundError(f"No SSHAR files for device={device!r}, rx={rx_list}, labels={labels} "
                                f"under {data_path}")
    _index_cache[key] = index
    return index


def sshar_split_subjects(data_path, device, rx_list, labels, user_case=0):
    """{split: sorted subject folder names} for logging / reports."""
    out = {}
    for split, _, files, _ in _sshar_index(data_path, device, rx_list, labels, user_case):
        out.setdefault(split, set()).add(files[0].parent.name)
    return {k: sorted(v) for k, v in sorted(out.items())}


def sshar_meta(data_path, split, device, rx_list, labels, user_case=0):
    """[(subject_id, file name)] of `split`, in the same order as the loaded samples."""
    return [(sid, files[0].name) for s, _, files, sid in
            _sshar_index(data_path, device, rx_list, labels, user_case) if s == split]


def _load_sshar(data_path, split, antennas, subcarriers, device, rx_list, labels, user_case=0):
    cache = None
    if CACHE_DIR:
        h = hashlib.md5(_key(os.path.abspath(data_path), split, device, rx_list, labels,
                             user_case, SSHAR_SPLIT_VERSION).encode()).hexdigest()[:12]
        cache = os.path.join(CACHE_DIR, f'sshar_{device}_{split}_{h}')
        if os.path.isfile(cache + '_y.npy'):
            x, y = np.load(cache + '_x.npy'), np.load(cache + '_y.npy')
            _log(f"   [{split}] loaded from cache {cache}_*.npy: {x.shape}")
            return x, y

    t0 = time.time()
    items = [(lab, files) for s, lab, files, _ in _sshar_index(data_path, device, rx_list, labels, user_case)
             if s == split]
    if not items:
        raise ValueError(f"SSHAR split {split!r} is empty")
    first = np.load(items[0][1][0])  # (ant, sub, T)
    ant_per_rx, sub, t_raw = first.shape
    if ant_per_rx * len(rx_list) != antennas or sub != subcarriers:
        raise ValueError(f"SSHAR file shape {first.shape} x {len(rx_list)} rx gives "
                         f"{ant_per_rx * len(rx_list)} streams x {sub} subcarriers, config says "
                         f"antennas={antennas}, subcarriers={subcarriers}")
    x = np.empty((len(items), antennas, t_raw, sub), dtype=np.float32)

    def read(i):
        for r, f in enumerate(items[i][1]):
            a = np.load(f)
            if a.shape != first.shape:
                raise ValueError(f"{f}: shape {a.shape}, expected {first.shape}")
            x[i, r * ant_per_rx:(r + 1) * ant_per_rx] = a.transpose(0, 2, 1)  # (ant, T, sub)

    n, step = len(items), max(1, len(items) // 10)
    _log(f"   [{split}] reading {n} samples x {len(rx_list)} rx = {n * len(rx_list)} files ({LOAD_WORKERS} threads)...")
    with ThreadPoolExecutor(max_workers=LOAD_WORKERS) as ex:
        for done, _ in enumerate(ex.map(read, range(n)), 1):
            if done % step == 0 or done == n:
                _log(f"   [{split}] {done}/{n} ({time.time() - t0:.0f}s)")
    y = np.array([lab for lab, _ in items], dtype=np.int64)

    if cache:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.save(cache + '_x.npy', x)
            np.save(cache + '_y.npy', y)  # ghi sau cùng: có _y nghĩa là cache đầy đủ
        except OSError as e:
            _log(f"   [{split}] could not write cache ({e})")
    return x, y


# ---------------------------------------------------------------- cached pipeline

def _key(*parts):
    return json.dumps(parts, sort_keys=True, default=str)


def _load_raw(data_path, split, fmt, antennas, subcarriers, fmt_kwargs):
    key = _key('raw', os.path.abspath(data_path), split, fmt, antennas, subcarriers, fmt_kwargs)
    if key not in _cache:
        if fmt == 'sensefi':
            _cache[key] = _load_sensefi(data_path, split, antennas, subcarriers)
        elif fmt == 'sshar':
            _cache[key] = _load_sshar(data_path, split, antennas, subcarriers, **fmt_kwargs)
        else:
            raise ValueError(f"Unknown dataset format {fmt!r} (expected 'sensefi' or 'sshar')")
    return _cache[key]


def _load_processed(data_path, split, fmt, antennas, subcarriers, fmt_kwargs, time_steps, filters,
                    filter_params):
    key = _key('proc', os.path.abspath(data_path), split, fmt, antennas, subcarriers, fmt_kwargs,
               time_steps, filters, filter_params)
    if key not in _cache:
        x, y = _load_raw(data_path, split, fmt, antennas, subcarriers, fmt_kwargs)
        n, a, t_raw, s = x.shape
        if filters:  # filter each (sample, stream, subcarrier) series along time, at the raw rate
            x = apply_filters(x.reshape(n * a, t_raw, s), filters, filter_params).reshape(x.shape)
        if t_raw != time_steps:
            if time_steps > t_raw or t_raw % time_steps:
                raise ValueError(f"Raw length T={t_raw} cannot be downsampled to time_steps={time_steps} "
                                 f"(must divide it)")
            f = t_raw // time_steps
            x = x.reshape(n, a, time_steps, f, s).mean(axis=3, dtype=np.float32)
        _cache[key] = (x, y)
    return _cache[key]


NORMALIZE_MODES = ('minmax', 'zscore_sample', 'zscore_rx', 'none')


def zscore_per_sample(x, eps=1e-6, chunk=256):
    """z-score on x (N, A, T, S) per sample and per (stream, subcarrier), over time T (one std per
    subcarrier; NOT the WiFormer normalization, see zscore_per_rx).

    torch equivalent: (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-6)
    (torch.std is unbiased -> ddof=1). Computed in float64 over chunks of samples to bound memory.
    """
    out = np.empty(x.shape, dtype=np.float32)
    for i in range(0, len(x), chunk):
        c = x[i:i + chunk].astype(np.float64)
        out[i:i + chunk] = (c - c.mean(axis=2, keepdims=True)) / (c.std(axis=2, ddof=1, keepdims=True) + eps)
    return out


def zscore_per_rx(x, eps=1e-6, chunk=256):
    """WiFormer v5 normalization (models/wiformer_v5.py, WiFormerV5.preprocess) on x (N, A, T, S):
    minus the time mean of every (sample, stream, subcarrier), then divided by ONE std per
    (sample, stream) over all subcarriers and time, so the relative strength of the subcarriers is kept.
    On SSHAR ESP a stream is one receiver (1 antenna per RX).

    torch equivalent (WiFormer, x as (B, R, S, T)):
        x = x - x.mean(dim=-1, keepdim=True)
        x = x / (x.flatten(2).std(dim=-1).view(B, R, 1, 1) + 1e-6)     # unbiased std, ddof=1
    Computed in float64 over chunks of samples to bound memory.
    """
    out = np.empty(x.shape, dtype=np.float32)
    for i in range(0, len(x), chunk):
        c = x[i:i + chunk].astype(np.float64)
        c = c - c.mean(axis=2, keepdims=True)
        out[i:i + chunk] = c / (c.std(axis=(2, 3), ddof=1, keepdims=True) + eps)
    return out


class CSIDataset(Dataset):
    def __init__(self, data_path, split, antennas=3, subcarriers=30, time_steps=250,
                 filters=(), filter_params=None, normalize='minmax', fmt='sensefi', fmt_kwargs=None):
        if split not in ('train', 'val', 'test'):
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")
        if normalize not in NORMALIZE_MODES:
            raise ValueError(f"normalize must be one of {NORMALIZE_MODES}, got {normalize!r}")
        args = (fmt, antennas, subcarriers, fmt_kwargs or {}, time_steps, list(filters or []),
                filter_params or {})

        x, y = _load_processed(data_path, split, *args)
        if normalize == 'minmax':
            x_train, _ = _load_processed(data_path, 'train', *args)
            x_min, x_max = float(x_train.min()), float(x_train.max())
            x = (x - x_min) / (x_max - x_min)
        elif normalize == 'zscore_sample':
            x = zscore_per_sample(x)
        elif normalize == 'zscore_rx':
            x = zscore_per_rx(x)

        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.y = torch.from_numpy(y)
        # (subject_id, file name) của từng mẫu (chỉ SSHAR), cùng thứ tự với x, y
        self.meta = sshar_meta(data_path, split, **(fmt_kwargs or {})) if fmt == 'sshar' else None
        if self.meta is not None and len(self.meta) != len(self.y):
            raise RuntimeError(f"{split}: {len(self.meta)} meta rows for {len(self.y)} samples (stale cache?)")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
