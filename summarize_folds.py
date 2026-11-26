"""Gộp kết quả cross-user 5 fold của SSHAR ESP (protocol docs/SSHAR_ESP_protocol_v5.md, mục 5-6).

Tìm mọi thư mục tên `sshar_esp_user_c<fold>_<variant>` ở mọi độ sâu dưới --root có
`test/predictions.csv` (cột bắt buộc `true`, `pred`; `subject`, `file` nếu có). Với mỗi variant:
  - mỗi fold: accuracy 6 hành động (chính; nhãn thật 0..5, đoán ra 'static' là sai), accuracy 7 lớp,
    F1 macro 7 lớp;
  - qua các fold: mean ± std (ddof=1), và giá trị tính trên dự đoán gộp của mọi fold.
Nếu có từ hai variant trở lên: McNemar (exact, hai phía) từng cặp, trên dự đoán gộp của các fold
mà cả hai cùng có; mẫu được ghép theo vị trí, nên nhãn thật (và subject/file nếu có) phải trùng.

Không phụ thuộc repo khác; định dạng tương thích với summarize_folds.py của WiFormer v5.

    python summarize_folds.py --root results
    python summarize_folds.py --root <thư mục chứa kết quả nhiều mô hình> --variants amcs_tcn full
"""
import argparse
import csv
import math
import os
import re
import sys

import numpy as np

DIR_RE = re.compile(r'^(?P<dataset>.+)_user_c(?P<fold>\d+)_(?P<variant>.+)$')
NUM_FOLDS = 5
NUM_CLASSES = 7
ACTION_CLASSES = list(range(6))
CLASS_NAMES = ['sit_down', 'stand_up', 'pick_up', 'fall', 'walk', 'run', 'static']


def read_predictions(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'true' not in rows[0] or 'pred' not in rows[0]:
        raise ValueError(f"{path}: need columns 'true' and 'pred'")
    out = {'true': np.array([int(r['true']) for r in rows]), 'pred': np.array([int(r['pred']) for r in rows])}
    if 'subject' in rows[0] and 'file' in rows[0]:
        out['key'] = [(r['subject'], r['file']) for r in rows]
    return out


def find_runs(root, dataset, variants=None):
    """{variant: {fold: (dir, predictions)}}"""
    runs = {}
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        m = DIR_RE.match(os.path.basename(dirpath))
        if not m or m['dataset'] != dataset:
            continue
        pred = os.path.join(dirpath, 'test', 'predictions.csv')
        if not os.path.isfile(pred) or (variants and m['variant'] not in variants):
            continue
        variant, fold = m['variant'], int(m['fold'])
        if fold in runs.get(variant, {}):
            sys.exit(f"Duplicate run for variant {variant!r} fold {fold}:\n  {runs[variant][fold][0]}\n  {dirpath}")
        runs.setdefault(variant, {})[fold] = (dirpath, read_predictions(pred))
    return runs


def metrics(true, pred):
    act = np.isin(true, ACTION_CLASSES)
    f1s = []
    for c in range(NUM_CLASSES):
        tp = np.sum((pred == c) & (true == c))
        denom = 2 * tp + np.sum((pred == c) & (true != c)) + np.sum((pred != c) & (true == c))
        f1s.append(2 * tp / denom if denom else 0.0)
    return {'acc_actions': float(np.mean(pred[act] == true[act])) if act.any() else float('nan'),
            'acc_7': float(np.mean(pred == true)), 'f1_macro': float(np.mean(f1s)),
            'n_actions': int(act.sum()), 'n': int(len(true))}


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='results', help='thư mục tìm kết quả (mọi độ sâu)')
    ap.add_argument('--variants', nargs='+', default=None, help='chỉ lấy các variant này (mặc định: tất cả)')
    ap.add_argument('--dataset', default='sshar_esp', help='tiền tố tên thư mục (mặc định sshar_esp)')
    ap.add_argument('--out', default=None, help='ghi bảng từng fold ra file CSV')
    args = ap.parse_args()

    runs = find_runs(args.root, args.dataset, args.variants)
    if not runs:
        sys.exit(f"No {args.dataset}_user_c<fold>_<variant>/test/predictions.csv under {args.root}")
    variants = args.variants or sorted(runs)
    for v in variants:
        if v not in runs:
            sys.exit(f"Variant {v!r} not found under {args.root} (found: {sorted(runs)})")

    rows = []
    print(f"=== {args.dataset}: cross-user folds (test set) ===")
    for v in variants:
        folds = sorted(runs[v])
        missing = [f for f in range(NUM_FOLDS) if f not in folds]
        print(f"\n[{v}] folds: {folds}" + (f"  (MISSING: {missing})" if missing else ''))
        print(f"  {'fold':>4} | {'acc 6 actions':>13} | {'acc 7':>7} | {'F1 macro':>8} | n_act / n | dir")
        per_fold = []
        for f in folds:
            d, p = runs[v][f]
            m = metrics(p['true'], p['pred'])
            per_fold.append(m)
            rows.append({'variant': v, 'fold': f, **m, 'dir': d})
            print(f"  {f:>4} | {m['acc_actions'] * 100:12.2f}% | {m['acc_7'] * 100:6.2f}% | "
                  f"{m['f1_macro'] * 100:7.2f}% | {m['n_actions']} / {m['n']} | {d}")
        pooled = metrics(np.concatenate([runs[v][f][1]['true'] for f in folds]),
                         np.concatenate([runs[v][f][1]['pred'] for f in folds]))
        summ = {k: mean_std([m[k] for m in per_fold]) for k in ('acc_actions', 'acc_7', 'f1_macro')}
        print(f"  mean ± std (ddof=1, {len(folds)} folds): "
              + ' | '.join(f"{name} {summ[k][0] * 100:.2f} ± {summ[k][1] * 100:.2f}"
                           for k, name in (('acc_actions', 'acc 6 actions'), ('acc_7', 'acc 7'),
                                           ('f1_macro', 'F1 macro'))))
        print(f"  pooled over folds ({pooled['n_actions']} action samples / {pooled['n']}): "
              f"acc 6 actions {pooled['acc_actions'] * 100:.2f} | acc 7 {pooled['acc_7'] * 100:.2f} | "
              f"F1 macro {pooled['f1_macro'] * 100:.2f}")

    if len(variants) > 1:
        print("\n=== McNemar (exact, two-sided), pooled predictions of the common folds ===")
        print("  b = A right & B wrong, c = A wrong & B right")
        for i, a in enumerate(variants):
            for bvar in variants[i + 1:]:
                common = sorted(set(runs[a]) & set(runs[bvar]))
                if not common:
                    print(f"  {a} vs {bvar}: no common fold")
                    continue
                ta, pa, pb = [], [], []
                for f in common:
                    ra, rb = runs[a][f][1], runs[bvar][f][1]
                    if len(ra['true']) != len(rb['true']) or not np.array_equal(ra['true'], rb['true']):
                        sys.exit(f"fold {f}: true labels of {a} and {bvar} differ (sample order must match, "
                                 f"protocol v5 section 6)")
                    if 'key' in ra and 'key' in rb and ra['key'] != rb['key']:
                        sys.exit(f"fold {f}: subject/file order of {a} and {bvar} differs")
                    ta.append(ra['true']); pa.append(ra['pred']); pb.append(rb['pred'])
                t, pa, pb = np.concatenate(ta), np.concatenate(pa), np.concatenate(pb)
                for name, mask in (('6 actions', np.isin(t, ACTION_CLASSES)), ('7 classes', np.ones_like(t, bool))):
                    ca, cb = pa[mask] == t[mask], pb[mask] == t[mask]
                    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
                    print(f"  {a} vs {bvar} | folds {common} | {name}: acc {ca.mean() * 100:.2f} vs "
                          f"{cb.mean() * 100:.2f} | b={b} c={c} | p={mcnemar_exact(b, c):.4g}")

    if args.out:
        keys = ['variant', 'fold', 'acc_actions', 'acc_7', 'f1_macro', 'n_actions', 'n', 'dir']
        with open(args.out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nPer-fold table: {os.path.abspath(args.out)}")


if __name__ == '__main__':
    main()
