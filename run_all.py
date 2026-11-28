"""Train -> chọn checkpoint theo best val accuracy -> đánh giá checkpoint đó trên TEST (+ VAL).

SSHAR_ESP (protocol docs/SSHAR_ESP_protocol_v5.md, quy ước gọi docs/kaggle_run_convention.md):
một fold, một seed (42), tên run giống WiFormer v5, kết quả phẳng:
results/sshar_esp_user_c<fold>_amcs_tcn[<hậu tố>]/
    config.json, environment.json, summary.txt, summary.csv
    best.pth, history.csv, curve.png
    test/   metrics.json, predictions.csv (sample,true,pred,subject,file,correct,p_*),
            test_metrics_and_size.txt, classification_report.txt, per_class_metrics.csv,
            confusion_matrix.csv, cm.png, cm_normalized.png
    val/    cùng các file trên, đo trên val (cùng checkpoint)
Gộp 5 fold: summarize_folds.py.

Dataset có split cố định (UT-HAR): nhiều seed, mỗi seed một thư mục, kèm mean ± std:
results/<RUN>/      (mặc định RUN = <DATASET>_<MODEL>_p<PATIENCE>_seed<s...>)
    config.json, environment.json, summary.csv, summary.txt (+ so sánh với số liệu bài báo)
    <Model>/
        seed_<s>/   best.pth, history.csv, curve.png, metrics.json, ..., predictions.csv
                    val/  (cùng checkpoint, đo trên val)
        per_seed.csv, per_class_mean_std.csv, summary.json
"""
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# 把项目根目录加入Python路径，解决模块找不到问题
sys.path.append(str(Path(__file__).parent))

# Windows (cp1252) console/redirect cannot print emoji/Chinese in the logs -> force UTF-8
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, 'reconfigure'):  # không có khi chạy bằng %run trong Jupyter/Kaggle notebook
        _s.reconfigure(encoding='utf-8', line_buffering=True)  # in log ngay, kể cả khi chạy qua pipe (!python)

# 导入数据集和训练器
from datasets.csi_dataset import CSIDataset, clear_cache, sshar_split_subjects
from trainer import Trainer

# 仅使用 AMCS_TCN_FC。如需对比其他模型，取消下方 import 的注释并在 model_classes 中启用
from models.amcs_tcn_fc import AMCS_TCN_FC
# from models.amcs_tcn import AMCS_TCN
# from models.baselines.a_blstm import A_BLSTM
# from models.baselines.lstm_cnn import LSTM_CNN
# from models.baselines.cnn_gru_cnn import CNN_GRU_CNN
from config import build_config, model_kwargs, dataset_kwargs, add_common_args

# Số liệu bài báo (Zhang et al. 2026) trên public dataset, dùng để tham chiếu.
# Table 3 (AMCS-TCN, 5 seed, mean ± std, %), Table 2 (AMCS+FC, 1 lần), Table 5 (RRMSE, Brier).
# Lưu ý: bài báo tính RRMSE = sqrt(10 * BS) (coi là 10 lớp) -> so Brier thay vì RRMSE.
PAPER_REFERENCE = {
    'AMCS-TCN (GAP), Table 3': {'accuracy': (98.85, 0.12), 'precision': (98.78, 0.15),
                                'recall': (98.66, 0.18), 'f1': (98.68, 0.14)},
    'AMCS+FC, Table 2': {'accuracy': (98.72, None), 'precision': (98.76, None),
                         'recall': (98.69, None), 'f1': (98.76, None)},
    'AMCS-TCN, Table 5': {'rrmse': (0.3950, None), 'brier_score': (0.0156, None)},
}

# Tên các model được train (khớp model_classes trong main()); dùng cho tên run mặc định
MODEL_NAMES = ['AMCS_TCN_FC']

PCT_METRICS = ['accuracy', 'precision', 'recall', 'f1']
RAW_METRICS = ['brier_score', 'rrmse', 'latency_ms', 'best_epoch', 'epochs_trained', 'train_time_s']
METRIC_LABELS = {'accuracy_actions': 'acc 6 actions (primary)', 'accuracy': 'accuracy (all classes)'}

# Thiết lập chuẩn của protocol SSHAR v5; lệch khỏi đó thì tên run có thêm hậu tố để không ghi đè
SSHAR_STANDARD = {'epochs': 100, 'batch_size': 32, 'lr': 1e-3, 'early_stop_patience': 0, 'time_steps': 1000,
                  'normalize': 'minmax', 'filters': [], 'seed': 42}
SSHAR_VARIANT = 'amcs_tcn'  # tên mô hình trong tên run (sshar_esp_user_c<fold>_<variant>)


def pct_keys(rows):
    """Các metric phần trăm có trong kết quả (accuracy_actions chỉ có ở SSHAR)."""
    return (['accuracy_actions'] if 'accuracy_actions' in rows[-1] else []) + PCT_METRICS


def sshar_variant(config, seed):
    """amcs_tcn + hậu tố cho mỗi thiết lập khác chuẩn (vd. amcs_tcn_zscore, amcs_tcn_lowpass-hamming-kalman)."""
    st, parts = SSHAR_STANDARD, [SSHAR_VARIANT]
    if config.get('filters'):
        parts.append('-'.join(config['filters']))
    if config.get('normalize', 'minmax') != st['normalize']:
        parts.append({'zscore_sample': 'zscore', 'zscore_rx': 'zscore_rx',
                      'none': 'nonorm'}.get(config['normalize'], config['normalize']))
    for key, tag in (('time_steps', 't'), ('epochs', 'e'), ('batch_size', 'b'), ('lr', 'lr'),
                     ('early_stop_patience', 'p')):
        if config[key] != st[key]:
            parts.append(f"{tag}{config[key]:g}" if key == 'lr' else f"{tag}{config[key]}")
    if seed != st['seed']:
        parts.append(f"s{seed}")
    return '_'.join(parts)


def default_run_name(config, seeds, model_names):
    """SSHAR: sshar_esp_user_c<fold>_<variant> (giống WiFormer v5, docs/kaggle_run_convention.md).
    Dataset có split cố định (UT-HAR): <DATASET>_<MODEL>_p<PATIENCE>_seed<s1-s2-...>[_<normalize>]."""
    if config.get('format') == 'sshar':
        fold = config['fmt_kwargs'].get('user_case', 0)
        return f"{config['dataset'].lower()}_user_c{fold}_{sshar_variant(config, seeds[0])}"
    parts = [config['dataset'], '+'.join(model_names),
             f"p{config['early_stop_patience']}", 'seed' + '-'.join(map(str, seeds))]
    if config.get('normalize', 'minmax') != 'minmax':  # chuẩn hoá khác mặc định -> thêm hậu tố
        parts.append(config['normalize'])
    return '_'.join(parts)


def set_seed(seed=3407):
    """固定所有随机种子，确保每次独立实验的绝对公平与可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def environment_info():
    info = {'python': sys.version.split()[0], 'platform': platform.platform(), 'torch': torch.__version__,
            'cuda_available': torch.cuda.is_available()}
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
        info['cuda'] = torch.version.cuda
    return info


def mean_std(values):
    # np.std 默认 ddof=0 (与原代码一致)
    return float(np.mean(values)), float(np.std(values))


def summarize_model(model_dir, model_name, per_seed, class_names, write_files=True):
    """写 per_seed.csv / per_class_mean_std.csv / summary.json，返回汇总字典。
    write_files=False (SSHAR, 1 seed): chỉ trả về dict tổng hợp."""
    seeds = [r['seed'] for r in per_seed]
    pct = pct_keys(per_seed)
    summary = {'model': model_name, 'seeds': seeds, 'n_runs': len(per_seed), 'pct_keys': pct,
               'params': per_seed[-1]['params'], 'size_mb': per_seed[-1]['size_mb']}
    for k in pct:
        summary[k + '_mean'], summary[k + '_std'] = (v * 100 for v in mean_std([r[k] for r in per_seed]))
    for k in RAW_METRICS:
        summary[k + '_mean'], summary[k + '_std'] = mean_std([r[k] for r in per_seed])
    if 'val_accuracy' in per_seed[-1]:  # cùng checkpoint, đo thêm trên val
        for k in pct:
            summary[f'val_{k}_mean'], summary[f'val_{k}_std'] = (
                v * 100 for v in mean_std([r[f'val_{k}'] for r in per_seed]))
    if not write_files:
        return summary

    keys = pct + RAW_METRICS
    write_csv(os.path.join(model_dir, 'per_seed.csv'), ['seed'] + keys + ['params', 'size_mb'],
              [[r['seed']] + [r[k] for k in keys] + [r['params'], r['size_mb']] for r in per_seed])

    # 每个类别的 precision / recall / f1 在各 seed 间的 mean ± std
    per_class = {}
    for r in per_seed:
        with open(os.path.join(model_dir, f"seed_{r['seed']}", 'per_class_metrics.csv'), encoding='utf-8') as f:
            for row in csv.DictReader(f):
                d = per_class.setdefault(int(row['class_id']), {'precision': [], 'recall': [], 'f1': []})
                for k in d:
                    d[k].append(float(row[k]))
    rows = []
    for cid in sorted(per_class):
        row = [cid, class_names[cid]]
        for k in ('precision', 'recall', 'f1'):
            m, s = mean_std(per_class[cid][k])
            row += [round(m * 100, 2), round(s * 100, 2)]
        rows.append(row)
    write_csv(os.path.join(model_dir, 'per_class_mean_std.csv'),
              ['class_id', 'class_name', 'precision_mean', 'precision_std', 'recall_mean', 'recall_std',
               'f1_mean', 'f1_std'], rows)

    with open(os.path.join(model_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'per_seed': per_seed}, f, indent=2)
    return summary


def write_run_summary(run_dir, summaries, config):
    pct = summaries[-1]['pct_keys'] if summaries else PCT_METRICS
    write_csv(os.path.join(run_dir, 'summary.csv'),
              ['model', 'n_runs'] + [f'{k}_{s}' for k in pct + RAW_METRICS for s in ('mean', 'std')]
              + ['params', 'size_mb'],
              [[s['model'], s['n_runs']] + [round(s[f'{k}_{t}'], 4) for k in pct + RAW_METRICS
                                            for t in ('mean', 'std')] + [s['params'], round(s['size_mb'], 4)]
               for s in summaries])

    def pm(s, key, fmt='.2f', unit=''):  # "m ± sd" nếu nhiều seed, chỉ "m" nếu 1 seed
        m, sd = s[key + '_mean'], s[key + '_std']
        return f"{m:{fmt}}{unit}" if s['n_runs'] == 1 else f"{m:{fmt}} ± {sd:{fmt}}{unit}"

    lines = [f"Dataset: {config['dataset']} ({config['num_classes']} classes, {config['antennas']} antennas, "
             f"{config['subcarriers']} subcarriers, T={config['time_steps']}"
             + (f" <- {config['raw_time_steps']} raw" if config.get('raw_time_steps', config['time_steps'])
                != config['time_steps'] else '') + ')',
             f"Data path: {config['data_path']}",
             f"Epochs: {config['epochs']} | batch: {config['batch_size']} | lr: {config['lr']} | "
             f"StepLR({config['lr_step']}, {config['lr_gamma']}) | early stop: "
             f"{config['early_stop_patience'] if config['early_stop_patience'] > 0 else 'off'} | "
             f"checkpoint tie: {config.get('checkpoint_tie', 'latest')} epoch | class weights: "
             f"{config.get('class_weights')}",
             f"Filters: {' -> '.join(config.get('filters') or []) or 'none (raw)'} | "
             f"params: {json.dumps({k: v for k, v in config.get('filter_params', {}).items() if k in (config.get('filters') or [])})}",
             f"Normalize: {config.get('normalize', 'minmax')} | noise_std: {config.get('noise_std')}",
             f"Model = best val accuracy -> metrics on TEST (+ VAL) | split sizes: {config['split_sizes']}",
             *([f"Split: {config['split_desc']}"] if config.get('split_desc') else []),
             '', "=== Kết quả trên TEST" + (" (mean ± std qua các seed, std với ddof=0)"
                                              if summaries and summaries[-1]['n_runs'] > 1 else "") + " ==="]
    for s in summaries:
        lines.append(f"\n{s['model']}  (seeds: {s['seeds']})")
        for k in s['pct_keys']:
            lines.append(f"  {METRIC_LABELS.get(k, k):<24}: {pm(s, k, unit=' %')}")
        if 'val_accuracy_mean' in s:
            lines.append('  VAL (cùng checkpoint): ' + ' | '.join(
                f"{METRIC_LABELS.get(k, k)} {pm(s, f'val_{k}')}" for k in s['pct_keys']))
        lines.append(f"  {'brier':<24}: {pm(s, 'brier_score', '.4f')}")
        lines.append(f"  {'rrmse':<24}: {pm(s, 'rrmse', '.4f')}")
        lines.append(f"  {'params':<24}: {s['params']:,} ({s['size_mb']:.3f} MB) | latency: "
                     f"{s['latency_ms_mean']:.2f} ms | best epoch: {s['best_epoch_mean']:.1f} | "
                     f"epochs: {s['epochs_trained_mean']:.1f} | train time: {s['train_time_s_mean']:.0f} s/seed")

    if config.get('paper_reference'):
        lines += ['', '=== Số liệu bài báo (public dataset; split/tiền xử lý có thể khác) ===']
        for name, vals in PAPER_REFERENCE.items():
            parts = [f"{k}={m}" + (f" ± {sd}" if sd is not None else '') for k, (m, sd) in vals.items()]
            lines.append(f"  {name}: " + ', '.join(parts))
    if summaries and config.get('paper_reference'):
        s = summaries[-1]
        lines += ['', f"=== Chênh lệch {s['model']} so với bài báo (điểm %) ==="]
        for ref in ('AMCS+FC, Table 2', 'AMCS-TCN (GAP), Table 3'):
            diffs = [f"{k}: {s[k + '_mean'] - PAPER_REFERENCE[ref][k][0]:+.2f}" for k in PCT_METRICS]
            lines.append(f"  vs {ref}: " + ', '.join(diffs))

    text = '\n'.join(lines) + '\n'
    with open(os.path.join(run_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    return text


def main():
    import argparse
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help="danh sách seed (mặc định config['seeds'] = [42]; SSHAR: đúng 1 seed)")
    parser.add_argument('--results_dir', default='results', help='thư mục gốc chứa kết quả')
    parser.add_argument('--run_name', default=None,
                        help='tên thư mục lần chạy (mặc định theo docs/kaggle_run_convention.md, '
                             'vd. sshar_esp_user_c0_amcs_tcn)')
    args = parser.parse_args()

    # 配置见 config.py (默认 100 轮，严格对齐论文)
    config = build_config(args.dataset, data_path=args.data_path, epochs=args.epochs,
                          batch_size=args.batch_size, lr=args.lr, device=args.device,
                          filters=args.filters, normalize=args.normalize,
                          time_steps=args.time_steps, early_stop_patience=args.patience,
                          user_case=args.user_case)
    class_names = config['class_names']

    seed_list = args.seeds or config['seeds']
    flat = config['format'] == 'sshar'  # SSHAR: 1 seed, kết quả phẳng run_dir/{test,val}/ (protocol v5)
    if flat and len(seed_list) != 1:
        raise ValueError(f"SSHAR protocol v5 runs one seed per fold (got {seed_list}); "
                         f"run each seed separately (the seed is part of the run name)")

    run_name = args.run_name or default_run_name(config, seed_list, MODEL_NAMES)
    run_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"🖥️ 当前使用的计算设备: {config['device'].upper()}")
    print(f"📁 Results: {os.path.abspath(run_dir)}")

    # 定义要训练的模型类列表 (只存入类名，不提前实例化！)
    model_classes = [
        # ("A_BLSTM", A_BLSTM),
        # ("LSTM_CNN", LSTM_CNN),
        # ("CNN_GRU_CNN", CNN_GRU_CNN),
        # ("AMCS_TCN", AMCS_TCN),
        ("AMCS_TCN_FC", AMCS_TCN_FC)
    ]
    assert [n for n, _ in model_classes] == MODEL_NAMES, "cập nhật MODEL_NAMES cho khớp model_classes (tên run)"

    # 数据只加载一次 (数据集本身不依赖随机种子)
    # Model chọn theo val, báo cáo trên test (và val).
    print(f"⏳ Đang nạp dữ liệu ({config['dataset']}, {config['data_path']})...", flush=True)
    t_load = time.time()
    train_set = CSIDataset(config['data_path'], 'train', **dataset_kwargs(config))
    val_set = CSIDataset(config['data_path'], 'val', **dataset_kwargs(config))
    test_set = CSIDataset(config['data_path'], 'test', **dataset_kwargs(config))
    clear_cache()  # dataset đã giữ bản cần dùng, bỏ bản thô/đã lọc để tiết kiệm RAM
    print(f"✅ Nạp dữ liệu xong sau {time.time() - t_load:.0f}s", flush=True)
    if config['format'] == 'sshar':
        fk = config['fmt_kwargs']
        subj = sshar_split_subjects(config['data_path'], **fk)
        config['split_desc'] = (f"user fold {fk['user_case']} | "
                                + ' | '.join(f"{k}: {', '.join(s.replace('subject_', '') for s in subj.get(k, []))}"
                                             for k in ('train', 'val', 'test')))
        print(f"👥 Split {config['split_desc']}", flush=True)
    config['split_sizes'] = {'train': len(train_set), 'val': len(val_set), 'test': len(test_set)}
    expected = config.get('expected_split_sizes')
    if expected and config['split_sizes'] != expected:
        print(f"⚠️ WARNING: split sizes {config['split_sizes']} != protocol {expected} "
              f"(wrong data folder / missing files?)", flush=True)
    print(f"📦 sizes: {config['split_sizes']} | seeds: {seed_list} | "
          f"sample shape: {tuple(train_set.x.shape[1:])} (antennas, T, subcarriers)")
    with open(os.path.join(run_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({**config, 'seeds': seed_list}, f, indent=2)
    with open(os.path.join(run_dir, 'environment.json'), 'w', encoding='utf-8') as f:
        json.dump(environment_info(), f, indent=2)

    summaries = []

    # 自动化串行训练与测试 (外层循环：模型)
    for model_name, ModelClass in model_classes:
        print("=" * 70)
        print(f"🚀 开始评估模型: {model_name} (共需执行 {len(seed_list)} 次独立实验)")
        print("=" * 70)

        model_dir = run_dir if flat else os.path.join(run_dir, model_name)
        per_seed = []

        # 内层循环：不同的随机种子
        for i, current_seed in enumerate(seed_list):
            print(f"\n---> 正在进行第 {i + 1}/{len(seed_list)} 次实验 (Seed: {current_seed})")

            # 在每一次实验前，严格重置全局随机状态
            set_seed(current_seed)

            # DataLoader 在循环内创建，打乱顺序受当前种子控制
            train_loader = DataLoader(train_set, config['batch_size'], shuffle=True)
            val_loader = DataLoader(val_set, config['batch_size'], shuffle=False)
            test_loader = DataLoader(test_set, config['batch_size'], shuffle=False)

            # 动态实例化模型与 Trainer，每个 seed 独立输出目录
            seed_dir = run_dir if flat else os.path.join(model_dir, f'seed_{current_seed}')
            seed_config = {**config, 'output_dir': seed_dir}
            model = ModelClass(**model_kwargs(config))
            trainer = Trainer(model, train_loader, val_loader, test_loader, seed_config)

            trainer.run()
            # SSHAR: run_dir/test/ (summarize_folds.py đọc test/predictions.csv); UT-HAR: seed_<s>/
            metrics_dict = trainer.test(class_names, subdir='test' if flat else None, title='TEST')
            # cùng checkpoint, đo thêm trên val (file trong .../val/)
            val_metrics = trainer.test(class_names, loader=val_loader, subdir='val', title='VAL')
            metrics_dict.update({f'val_{k}': val_metrics[k] for k in pct_keys([val_metrics])})
            per_seed.append({'seed': current_seed, **metrics_dict})

            # 每个 seed 结束后立即更新汇总 (会话中断也不会丢失已完成的结果)
            summary = summarize_model(model_dir, model_name, per_seed, class_names, write_files=not flat)
            write_run_summary(run_dir, summaries + [summary], config)

            # 清理显存，防止下一个循环 OOM
            del trainer, model, train_loader, val_loader, test_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"✨ 第 {i + 1} 次实验执行完毕 (acc={metrics_dict['accuracy']:.4f}"
                  + (f", acc 6 actions={metrics_dict['accuracy_actions']:.4f}" if 'accuracy_actions' in metrics_dict
                     else '') + ")，显存已清理。")

        summaries.append(summary)
        print(f"\n🎉 {model_name} {len(seed_list)}次完整评估结束！平均 Accuracy: "
              f"{summary['accuracy_mean']:.2f} ± {summary['accuracy_std']:.2f}%\n")
    if flat:
        print(f"📄 Predictions for summarize_folds.py: {os.path.abspath(os.path.join(run_dir, 'test', 'predictions.csv'))}")

    text = write_run_summary(run_dir, summaries, config)
    print("\n" + "=" * 75)
    print(text)
    print(f"📄 详细汇总报告已保存至: {os.path.abspath(run_dir)}")


if __name__ == "__main__":
    main()
