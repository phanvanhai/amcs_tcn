"""Cấu hình dùng chung cho main.py và run_all.py.

Đổi dataset: thêm một mục vào DATASETS rồi chạy với --dataset <tên>.
"""
from pathlib import Path

from datasets.csi_dataset import (SSHAR_ACTION_CLASSES, SSHAR_CLASS_NAMES, SSHAR_LABEL_MAP,
                                  SSHAR_NUM_FOLDS)

_ROOT = Path(__file__).parent

DATASETS = {
    'UT_HAR': {
        'format': 'sensefi',   # data/X_{split}.csv + label/y_{split}.csv (xem datasets/csi_dataset.py)
        'data_path': str((_ROOT / '../../../CodeForPaper/benchmark/data/UT_HAR').resolve()),
        'antennas': 3,
        'subcarriers': 30,
        'time_steps': 250,
        # Tên nhãn theo đúng chỉ số trong y_*.csv (index 0..6).
        # Code gốc dùng thứ tự chữ cái ['bed','fall','pickup','run','sitdown','standup','walk'],
        # nhưng SenseFi ghi thứ tự UT-HAR là lie down, fall, walk, pickup, run, sit down, stand up.
        # Số mẫu (train) mỗi nhãn: [525, 354, 1172, 396, 967, 320, 243] -> nhãn 2 và 4 nhiều nhất,
        # khớp với walk/run (hoạt động liên tục, sinh nhiều cửa sổ) hơn là pickup/sitdown,
        # nên dùng thứ tự của SenseFi.
        'class_names': ['lie_down', 'fall', 'walk', 'pickup', 'run', 'sit_down', 'stand_up'],
        # Trọng số loss theo chỉ số nhãn. Giá trị dưới đây là của tác giả (giảm nhãn 2, 4 nhiều mẫu,
        # tăng nhãn 5, 6 ít mẫu). Có thể đặt 'auto' (nghịch tần suất) hoặc None (không trọng số).
        'class_weights': [1.0, 1.0, 0.8, 1.0, 0.8, 1.5, 2.0],
        'paper_reference': True,   # in số liệu bài báo trong summary.txt (bài báo có chạy UT-HAR)
        'checkpoint_tie': 'latest',  # val acc hoà -> lấy epoch muộn hơn (`>=`, như code gốc)
    },
    # SSHAR, thiết bị ESP32, theo docs/SSHAR_ESP_protocol_v5.md (giống WiFormer v5):
    # data_path = thư mục một phòng: <phòng>/esp/rx_YY/subject_ZZ/amp_actAA_posBB_dirCC_repDD.npy,
    # mỗi file (1, 56, 1000) -> mẫu (3, 1000, 56). Có thể đưa thư mục cha: tự tìm thư mục chứa esp/.
    # 10 người x 8 hành động x 80 bản ghi = 6400 mẫu, 7 lớp (act05 + act08 = 'static').
    # Cross-user 5-fold 6:2:2 (--user_case = fold 0..4): test = cặp f, val = cặp (f+1) mod 5,
    # train = 6 người còn lại -> 3840 / 1280 / 1280. Fold 0: train 1,3,4,9,11,12 | val 2,10 | test 13,14.
    'SSHAR_ESP': {
        'format': 'sshar',
        'data_path': str((_ROOT / '../../../CodeForPaper/benchmark/data/sshar_amp_interp/room_02').resolve()),
        'fmt_kwargs': {'device': 'esp', 'rx_list': ['rx_00', 'rx_01', 'rx_02'],
                       'labels': dict(SSHAR_LABEL_MAP),  # act -> lớp 0..6
                       'user_case': 0},               # fold 0..4
        'antennas': 3,          # = số rx x số anten mỗi rx -> 3 luồng MCS
        'subcarriers': 56,
        'raw_time_steps': 1000,
        # Độ dài đưa vào model; nhỏ hơn 1000 thì lấy trung bình khối (vd. --time_steps 250).
        'time_steps': 1000,     # T=1000, batch 32: ~11 GB activation khi train
        'class_names': list(SSHAR_CLASS_NAMES),
        'action_classes': list(SSHAR_ACTION_CLASSES),  # accuracy 6 hành động = thước đo chính
        'class_weights': None,  # giữ phân bố 2:1 của lớp static, không trọng số (giống WiFormer v5)
        'paper_reference': False,
        # Thiết lập riêng của protocol v5 (ghi đè TRAIN / PREPROCESS):
        'early_stop_patience': 0,    # chạy đủ 100 epoch
        'checkpoint_tie': 'earliest',  # val acc hoà -> giữ epoch sớm nhất (chỉ lưu khi lớn hơn hẳn)
        'filters': [],               # không lọc (kết quả UT-HAR: lọc không giúp ích); --filters để bật
        'seeds': [42],
        'expected_split_sizes': {'train': 3840, 'val': 1280, 'test': 1280},
    },
}

# Thiết lập thí nghiệm chung (benchmark): batch 32, 100 epoch, Adam, chọn model theo best val accuracy,
# LR theo bài gốc (AMCS-TCN, Table 1: Adam, lr 0.001; bài dùng batch 64), dừng sớm patience 10 theo
# val acc. StepLR giữ như code gốc của tác giả.
TRAIN = {
    'batch_size': 32,
    'lr': 1e-3,
    'epochs': 100,
    'lr_step': 20,             # StepLR step_size
    'lr_gamma': 0.5,           # StepLR gamma
    'early_stop_patience': 10,   # dừng sớm: 10 epoch liên tiếp val acc không cải thiện; 0 = tắt (SSHAR_ESP: 0)
    'noise_std': 0.02,         # độ lớn nhiễu Gaussian (jittering) khi train, 0 để tắt
    'save_dir': 'model',
    'log_dir': 'logs',
    # Hiện chỉ chạy 1 seed (42); thêm seed khi cần, vd. [42, 3407, 1024, 2024, 0] (hoặc --seeds ...).
    'seeds': [42],
}

# Tiền xử lý tín hiệu theo bài báo (mục "CSI processing"): Low-pass -> Hamming -> Kalman, nối tiếp
# theo trục thời gian. Bài báo không cho tham số -> giá trị dưới đây là do mình chọn, có thể chỉnh.
# Đổi khi chạy: --filters lowpass hamming kalman | --filters none (ablation như Fig. 10)
PREPROCESS = {
    'filters': ['lowpass', 'hamming', 'kalman'],
    'filter_params': {
        'lowpass': {'cutoff': 0.2, 'order': 4},   # cutoff: tỉ lệ so với Nyquist (0..1)
        'hamming': {'window': 5},                 # độ dài cửa sổ Hamming (số mẫu)
        'kalman': {'q_ratio': 1.0},               # Q/R; nhỏ hơn -> làm mượt mạnh hơn
    },
    # Chuẩn hoá sau khi lọc (repo gốc không có data loader, bài báo không nhắc chuẩn hoá):
    #   'minmax'        : min/max toàn cục của tập train (mặc định, tự thêm; giữ mức biên độ tuyệt đối)
    #   'zscore_sample' : z-score theo từng mẫu, từng (rx, subcarrier), trên trục thời gian:
    #                     (x - mean_T) / (std_T + 1e-6), mỗi subcarrier một std; bỏ mức biên độ tuyệt đối
    #   'zscore_rx'     : giống hệt WiFormer v5: trừ mean_T theo (rx, subcarrier), chia MỘT std cho mỗi
    #                     (mẫu, rx) tính trên mọi subcarrier và thời gian (giữ độ mạnh tương đối giữa
    #                     các subcarrier); xem docs/normalization_note.md
    #   'none'          : giữ giá trị thô
    # Lưu ý noise_std (jitter khi train) là độ lớn tuyệt đối nên mạnh/yếu tương đối khác nhau theo
    # cách chuẩn hoá (vd. 'none' trên UT-HAR thô std ~5.9: jitter 0.02 rất yếu).
    'normalize': 'minmax',
}


def _is_data_root(path, fmt, fmt_kwargs):
    import os
    if fmt == 'sensefi':
        return (os.path.isfile(os.path.join(path, 'data', 'X_train.csv'))
                and os.path.isfile(os.path.join(path, 'label', 'y_train.csv')))
    if fmt == 'sshar':
        dev, rx = fmt_kwargs['device'], fmt_kwargs['rx_list'][0]
        return os.path.isdir(os.path.join(path, dev, rx))
    raise ValueError(f"Unknown dataset format {fmt!r}")


def find_data_path(fmt='sensefi', fmt_kwargs=None, search_root='/kaggle/input', max_depth=5):
    """Tìm thư mục gốc của dataset theo định dạng (dùng trên Kaggle)."""
    import os

    root = os.path.abspath(search_root)
    if not os.path.isdir(root):
        return None
    base_depth = root.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, _ in os.walk(root, onerror=lambda e: None):
        if _is_data_root(dirpath, fmt, fmt_kwargs or {}):
            return dirpath
        if dirpath.count(os.sep) - base_depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
    return None


def build_config(dataset='UT_HAR', **overrides):
    """Gộp cấu hình dataset + train, thêm num_classes, áp dụng các giá trị ghi đè khác None."""
    import torch

    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}, available: {list(DATASETS)}")
    cfg = {**TRAIN, **PREPROCESS, **DATASETS[dataset], 'dataset': dataset}
    user_case = overrides.pop('user_case', None)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if user_case is not None:
        if cfg['format'] != 'sshar':
            raise ValueError(f"--user_case only applies to SSHAR datasets (dataset {dataset!r} has a fixed split)")
        if not 0 <= user_case < SSHAR_NUM_FOLDS:
            raise ValueError(f"--user_case (fold) must be 0..{SSHAR_NUM_FOLDS - 1}, got {user_case}")
        cfg['fmt_kwargs'] = {**cfg['fmt_kwargs'], 'user_case': user_case}
    if 'none' in (cfg.get('filters') or []):
        cfg['filters'] = []

    # Đường dẫn mặc định không tồn tại (vd. trên Kaggle) -> tự tìm trong /kaggle/input
    if overrides.get('data_path') is None and not Path(cfg['data_path']).exists():
        found = find_data_path(cfg['format'], cfg.get('fmt_kwargs'))
        if found is None:
            raise FileNotFoundError(f"Data not found at {cfg['data_path']} nor under /kaggle/input. "
                                    f"Pass --data_path <dataset root folder>")
        cfg['data_path'] = found
    # Đường dẫn đưa vào chưa phải thư mục dữ liệu (vd. SSHAR: thư mục cha của esp/) -> tìm bên dưới
    if not _is_data_root(cfg['data_path'], cfg['format'], cfg.get('fmt_kwargs', {})):
        found = find_data_path(cfg['format'], cfg.get('fmt_kwargs'), search_root=cfg['data_path'])
        if found is None:
            raise FileNotFoundError(f"No dataset folder for format {cfg['format']!r} under {cfg['data_path']}")
        cfg['data_path'] = found
    cfg['num_classes'] = len(cfg['class_names'])
    labels = cfg.get('fmt_kwargs', {}).get('labels')
    if labels is not None:
        n_lab = len(set(labels.values())) if isinstance(labels, dict) else len(labels)
        if n_lab != cfg['num_classes']:
            raise ValueError(f"fmt_kwargs.labels gives {n_lab} classes but class_names has {cfg['num_classes']}")
    cfg.setdefault('device', 'cuda' if torch.cuda.is_available() else 'cpu')

    w = cfg.get('class_weights')
    if isinstance(w, (list, tuple)) and len(w) != cfg['num_classes']:
        raise ValueError(f"class_weights has {len(w)} entries but there are {cfg['num_classes']} classes")
    return cfg


def model_kwargs(cfg):
    """Tham số chung để khởi tạo mọi model (AMCS_TCN, AMCS_TCN_FC, baselines)."""
    return {
        'num_classes': cfg['num_classes'],
        'antennas': cfg['antennas'],
        'subcarriers': cfg['subcarriers'],
        'time_steps': cfg['time_steps'],
    }


def dataset_kwargs(cfg):
    return {
        'antennas': cfg['antennas'],
        'subcarriers': cfg['subcarriers'],
        'time_steps': cfg['time_steps'],
        'filters': cfg.get('filters', []),
        'filter_params': cfg.get('filter_params', {}),
        'normalize': cfg.get('normalize', 'minmax'),
        'fmt': cfg['format'],
        'fmt_kwargs': cfg.get('fmt_kwargs', {}),
    }


def add_common_args(parser):
    parser.add_argument('--dataset', default='UT_HAR', choices=list(DATASETS))
    parser.add_argument('--data_path', default=None,
                        help='thư mục dataset (UT-HAR: chứa data/ và label/; SSHAR: thư mục phòng chứa esp/, '
                             'hoặc thư mục cha của nó)')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--user_case', type=int, default=None,
                        help='SSHAR cross-user: fold 0..4 (protocol v5; mặc định 0: train 1,3,4,9,11,12 | '
                             'val 2,10 | test 13,14)')
    parser.add_argument('--patience', type=int, default=None,
                        help='dừng sớm sau N epoch liên tiếp val acc không cải thiện '
                             '(mặc định 10, SSHAR_ESP 0; 0 = tắt)')
    parser.add_argument('--time_steps', type=int, default=None,
                        help='độ dài thời gian đưa vào model (phải chia hết độ dài gốc; giảm bằng trung bình khối)')
    parser.add_argument('--device', default=None)
    parser.add_argument('--filters', nargs='+', default=None,
                        choices=['lowpass', 'hamming', 'kalman', 'none'],
                        help="bộ lọc tiền xử lý (mặc định theo config.PREPROCESS); 'none' = dữ liệu thô")
    parser.add_argument('--normalize', default=None, choices=['minmax', 'zscore_sample', 'zscore_rx', 'none'],
                        help="chuẩn hoá sau lọc (mặc định minmax); zscore_sample = z-score theo từng mẫu, "
                             "từng subcarrier trên trục thời gian; zscore_rx = giống hệt WiFormer v5 (trừ "
                             "mean theo (rx, sub), chia một std cho mỗi (mẫu, rx)); none = không chuẩn hoá")
    return parser
