# -*- coding: utf-8 -*-
"""
Plot AgriFM v6 training/validation metrics from mmengine .log.json.

Output structure (4 top-level folders):
    整体指标/1_TensorBoard风格_平滑0.6/*.png   (raw + smoothed, no legend)
    整体指标/1_TensorBoard风格_平滑0.6/六项指标汇总_平滑.png
                                               (smoothed only, legend at lower right)
    整体指标/2_原始折线图/*.png                (raw only)
    整体指标/2_原始折线图/六项指标汇总.png      (all 6 overall metrics, legend
                                               at lower right)
    油菜/1_TensorBoard风格_平滑0.6/*.png
    油菜/1_TensorBoard风格_平滑0.6/油菜全部指标汇总_平滑.png
    油菜/2_原始折线图/*.png
    油菜/2_原始折线图/油菜全部指标汇总.png       (5 per-class metrics)
    小麦/...
    水稻/...

Usage:
    python plot_v6_metrics.py [log_json] [out_dir] [--smoothing 0.6]

Examples:
    python plot_v6_metrics.py
    python plot_v6_metrics.py work_dirs/crop_type_mapping_v6/20260820_xxxxxx/20260820_xxxxxx.log.json
    python plot_v6_metrics.py work_dirs/crop_type_mapping_v6/20260820_xxxxxx/20260820_xxxxxx.log

The script accepts three sources, in order of preference:
  1. *.log.json        (JSON Lines, structured)
  2. events.out.tfevents.*  (the TensorBoard event file, parsed with
                             tensorboard's EventAccumulator)
  3. *.log             (plain-text mmengine log)
If no path is given it auto-detects the newest one under --base-dir.
"""

import argparse
import glob
import json
import os
import re
from collections import OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ---------------- 中文标签定义 ----------------
OVERALL_METRICS = OrderedDict([
    ('aAcc', '总体准确率'),
    ('mIoU', '平均交并比'),
    ('mAcc', '平均准确率'),
    ('mFscore', '平均F1分数'),
    ('mPrecision', '平均精确率'),
    ('mRecall', '平均召回率'),
])

CLASS_ALIASES = OrderedDict([
    ('rapeseed', '油菜'),
    ('wheat', '小麦'),
    ('rice', '水稻'),
])

PERCLASS_METRICS = OrderedDict([
    ('IoU', '交并比'),
    ('Acc', '准确率'),
    ('Fscore', 'F1分数'),
    ('Precision', '精确率'),
    ('Recall', '召回率'),
])

# Tag naming actually seen in the wild:
#   v2: per_class/IoU_rapeseed        (class_names passed in config)
#   v1: IoU_rapeseed                  (no per_class/ prefix)
#   v1-no-class-names: IoU_0, IoU_1   (class_names not passed -> indices)
# All three are normalized to per_class/<Metric>_<class>.
V1_PERCLASS_RE = re.compile(
    r'^(IoU|Acc|Fscore|Precision|Recall)_'
    r'(background|rapeseed|wheat|rice)$')
INDEX_PERCLASS_RE = re.compile(
    r'^(IoU|Acc|Fscore|Precision|Recall)_(\d+)$')
CLASS_IDX_NAMES = {
    '0': 'background',
    '1': 'rapeseed',
    '2': 'wheat',
    '3': 'rice',
}


def normalize_val_tag(tag):
    """Normalize v1-style tags to v2-style per_class/<Metric>_<class>."""
    if tag.startswith('per_class/'):
        return tag
    m = V1_PERCLASS_RE.match(tag)
    if m:
        return f'per_class/{m.group(1)}_{m.group(2)}'
    m = INDEX_PERCLASS_RE.match(tag)
    if m:
        class_name = CLASS_IDX_NAMES.get(m.group(2))
        if class_name:
            return f'per_class/{m.group(1)}_{class_name}'
    return tag


# ---------------- 中文字体 ----------------
def _register_fonts_from_dir(font_dir, patterns):
    found = []
    if not os.path.isdir(font_dir):
        return found
    for pat in patterns:
        for fp in glob.glob(os.path.join(font_dir, '**', pat),
                            recursive=True):
            try:
                font_manager.fontManager.addfont(fp)
                found.append(fp)
            except Exception:
                pass
    return found


def setup_chinese_font():
    """Find a CJK font, register it and set matplotlib rcParams.
    Returns the font family name used, or None if none is found.
    """
    candidates = [
        'Noto Sans CJK SC', 'Noto Sans SC', 'Source Han Sans SC',
        'Source Han Sans CN', 'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei',
        'Microsoft YaHei', 'SimHei', 'PingFang SC', 'Hiragino Sans GB',
        'AR PL UMing CN', 'AR PL UKai CN', 'Droid Sans Fallback',
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False
            return name

    # scan common font directories for CJK font files
    file_patterns = [
        'NotoSansCJK*', 'NotoSansSC*', 'SourceHanSans*',
        'wqy*', 'WenQuanYi*', 'msyh*', 'simhei*', 'simsun*',
        'DroidSansFallback*', '*CJK*', '*YaHei*', '*Hei*',
    ]
    search_dirs = [
        '/usr/share/fonts', '/usr/local/share/fonts',
        os.path.expanduser('~/.fonts'),
        os.path.expanduser('~/.local/share/fonts'),
        'C:/Windows/Fonts',
    ]
    for d in search_dirs:
        _register_fonts_from_dir(d, file_patterns)

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            matplotlib.rcParams['axes.unicode_minus'] = False
            return name
    return None


# ---------------- 日志解析 ----------------
def find_log_source(base_dir):
    """Find the best metric source under base_dir.
    Priority: *.log.json > events.out.tfevents.* > *.log.
    """
    if not os.path.isdir(base_dir):
        return None, None
    jsonl = glob.glob(os.path.join(base_dir, '**', '*.log.json'),
                      recursive=True)
    if jsonl:
        return max(jsonl, key=os.path.getmtime), 'jsonl'
    events = glob.glob(
        os.path.join(base_dir, '**', 'events.out.tfevents.*'),
        recursive=True)
    if events:
        return max(events, key=os.path.getmtime), 'events'
    logs = glob.glob(os.path.join(base_dir, '**', '*.log'),
                     recursive=True)
    if logs:
        return max(logs, key=os.path.getmtime), 'text'
    return None, None


def list_files(base_dir):
    """Return a compact file listing under base_dir (for diagnostics)."""
    out = []
    for root, dirs, files in os.walk(base_dir):
        dirs.sort()
        for f in sorted(files):
            out.append(os.path.join(root, f))
    return out


def load_val_metrics_jsonl(log_path):
    """Parse .log.json into OrderedDict: epoch -> {metric_name: value}."""
    per_epoch = OrderedDict()
    skip_keys = {'mode', 'epoch', 'iter', 'time', 'data_time', 'memory'}
    with open(log_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get('mode') != 'val' or rec.get('epoch') is None:
                continue
            epoch = int(rec['epoch'])
            row = {}
            for key, val in rec.items():
                if key in skip_keys:
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    row[normalize_val_tag(key)] = float(val)
            if row:
                per_epoch[epoch] = row
    return per_epoch


EPOCH_VAL_RE = re.compile(r'Epoch\(val\)\s+\[(\d+)\]\[(\d+)/(\d+)\]')
METRIC_KV_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_/]*):\s*([0-9]+(?:\.[0-9]+)?)')


def load_val_metrics_text(log_path):
    """Parse the plain-text mmengine .log into epoch -> {metric: value}.
    One epoch can appear several times (one line per val batch); the last
    line of each epoch wins.
    """
    per_epoch = OrderedDict()
    with open(log_path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = EPOCH_VAL_RE.search(line)
            if not m:
                continue
            epoch = int(m.group(1))
            row = {}
            for km in METRIC_KV_RE.finditer(line):
                key = km.group(1)
                if key in ('time', 'data_time'):
                    continue
                row[normalize_val_tag(key)] = float(km.group(2))
            if row:
                per_epoch[epoch] = row
    return per_epoch


def load_val_metrics_events(events_path):
    """Parse the TensorBoard event file with EventAccumulator.
    This is the same data source TensorBoard displays, so any metric visible
    in TensorBoard will be found here.
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print('[警告] 未安装 tensorboard，无法解析 events 文件；'
              '请先 python -m pip install tensorboard，'
              '或改用 .log.json / .log 文件')
        return {}
    acc = event_accumulator.EventAccumulator(
        events_path, size_guidance={'scalars': 0})
    acc.Reload()
    tags = acc.Tags().get('scalars', [])
    per_epoch = OrderedDict()
    for tag in tags:
        ntag = normalize_val_tag(tag)
        if ntag not in OVERALL_METRICS and not ntag.startswith('per_class/'):
            continue
        for scalar in acc.Scalars(tag):
            try:
                epoch = int(scalar.step)
            except (ValueError, TypeError):
                continue
            per_epoch.setdefault(epoch, {})[ntag] = float(scalar.value)
    return per_epoch


def load_val_metrics(path, kind=None):
    """Auto-detect the log format and parse validation metrics."""
    if kind == 'events' or 'tfevents' in os.path.basename(path):
        return load_val_metrics_events(path), 'events'
    if path.lower().endswith('.json'):
        per_epoch = load_val_metrics_jsonl(path)
        if per_epoch:
            return per_epoch, 'jsonl'
    per_epoch = load_val_metrics_text(path)
    if per_epoch:
        return per_epoch, 'text'
    per_epoch = load_val_metrics_jsonl(path)
    if per_epoch:
        return per_epoch, 'jsonl'
    return {}, None


# ---------------- 平滑与绘图 ----------------
def ema_smooth(values, smoothing=0.6):
    """TensorBoard-style exponential moving average."""
    smoothed = []
    prev = None
    for v in values:
        if prev is None:
            prev = v
        else:
            prev = smoothing * prev + (1.0 - smoothing) * v
        smoothed.append(prev)
    return smoothed


def plot_metric(epochs, raw, ylabel, title, out_path, with_smooth=True,
                smoothing=0.6):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    if with_smooth:
        smooth = ema_smooth(raw, smoothing)
        ax.plot(epochs, raw, color='#9ecae1', lw=1.2, alpha=0.7,
                label='_nolegend_')
        ax.plot(epochs, smooth, color='#de2d26', lw=2.0,
                label='_nolegend_')
    else:
        ax.plot(epochs, raw, color='#3182bd', lw=1.6)
    ax.set_xlabel('训练轮次 (epoch)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.4)
    # 单个指标的图不显示图例（不区分真实值/平滑值）
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_combined(series, out_path, title, smoothing=None):
    """One figure containing several curves, legend fixed at lower right.
    series: list of (label, xs, ys). If smoothing is given, only the
    smoothed curves are drawn (no raw values behind).
    """
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b']
    for i, (label, xs, ys) in enumerate(series):
        if smoothing is not None:
            ys = ema_smooth(ys, smoothing)
        ax.plot(xs, ys, lw=1.6, color=colors[i % len(colors)], label=label)
    ax.set_xlabel('训练轮次 (epoch)')
    ax.set_ylabel('指标值 (%)')
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_one_metric(epochs, values, ylabel, title, dir_tb, dir_raw,
                    smoothing):
    plot_metric(epochs, values, ylabel, title,
                os.path.join(dir_tb, f'{ylabel}.png'),
                with_smooth=True, smoothing=smoothing)
    plot_metric(epochs, values, ylabel, title,
                os.path.join(dir_raw, f'{ylabel}.png'),
                with_smooth=False)


def make_dirs(root):
    dirs = {}
    for group in ['整体指标'] + list(CLASS_ALIASES.values()):
        dir_tb = os.path.join(root, group, '1_TensorBoard风格_平滑0.6')
        dir_raw = os.path.join(root, group, '2_原始折线图')
        os.makedirs(dir_tb, exist_ok=True)
        os.makedirs(dir_raw, exist_ok=True)
        dirs[group] = (dir_tb, dir_raw)
    return dirs


def main():
    parser = argparse.ArgumentParser(
        description='Plot AgriFM v6 metrics from mmengine .log.json')
    parser.add_argument('log_json', nargs='?', default=None,
                        help='path to *.log.json (auto-detect if omitted)')
    parser.add_argument('out_dir', nargs='?', default='metrics_figures',
                        help='output directory (default: metrics_figures)')
    parser.add_argument('--smoothing', type=float, default=0.6,
                        help='EMA smoothing, default 0.6')
    parser.add_argument('--base-dir', default='work_dirs/crop_type_mapping_v6',
                        help='base dir for auto-detecting log.json')
    args = parser.parse_args()

    font_name = setup_chinese_font()
    if font_name is None:
        print('[警告] 未找到中文字体，生成的图中文会乱码！')
        print('请先安装中文字体，任选其一：')
        print('  1) sudo apt-get install -y fonts-noto-cjk')
        print('  2) conda install -c conda-forge fonts-noto-cjk')
        print('  3) 从 Windows 复制 C:\\Windows\\Fonts\\msyh.ttc 到 ~/.fonts/ 后重跑')
        return 1
    print(f'[info] 使用中文字体: {font_name}')

    source_type = None
    log_path = args.log_json
    if log_path is None:
        log_path, source_type = find_log_source(args.base_dir)
        if log_path is None:
            print(f'[错误] 在 {args.base_dir} 下没有找到 .log.json、'
                  'events 或 .log 文件')
            files = list_files(args.base_dir)
            if files:
                print('目录里现有文件：')
                for fp in files:
                    print('  ' + fp)
            print('请手动传入日志路径，例如：')
            print('  python plot_v6_metrics.py '
                  'work_dirs/crop_type_mapping_v6/<时间戳>/<时间戳>.log')
            return 1
    if not os.path.isfile(log_path):
        print(f'[错误] 文件不存在: {log_path}')
        return 1
    print(f'[info] 日志文件: {log_path}')

    per_epoch, detected = load_val_metrics(log_path, source_type)
    if not per_epoch:
        print('[错误] 日志里没有解析到任何 val 指标记录'
              '（文件可能不是 mmengine 训练日志）')
        return 1
    print(f'[info] 日志格式: {detected or source_type}')
    all_tags = set()
    for row in per_epoch.values():
        all_tags.update(row.keys())
    overall_found = [k for k in OVERALL_METRICS if k in all_tags]
    perclass_found = [k for k in all_tags if k.startswith('per_class/')]
    print(f'[info] 找到整体指标 {len(overall_found)} 个，'
          f'每类指标 {len(perclass_found)} 个')
    if not perclass_found:
        sample = [t for t in all_tags if t not in OVERALL_METRICS][:10]
        if sample:
            print('[信息] 该日志里其他指标 tag 示例: ' + ', '.join(sample))
        print('[提示] 当前日志里没有每类指标；脚本已兼容两种命名'
              '（per_class/IoU_wheat 和 IoU_wheat）。如果 TensorBoard 里'
              '能看到每类指标，可能你看的是另一次运行的 events，请检查：')
        print('  find work_dirs/crop_type_mapping_v6 -name '
              '"events.out.tfevents.*"')
        print('  ls -lt work_dirs/crop_type_mapping_v6/*/')
    epochs = list(per_epoch.keys())
    print(f'[info] 解析到 {len(epochs)} 个验证轮次: '
          f'epoch {epochs[0]} ~ {epochs[-1]}')

    dirs = make_dirs(args.out_dir)

    # ---- 整体指标 ----
    overall_series = []
    for key, zh in OVERALL_METRICS.items():
        values = [per_epoch[e].get(key) for e in epochs]
        if all(v is None for v in values):
            print(f'[跳过] 整体指标 {key} 不存在')
            continue
        valid = [(e, v) for e, v in zip(epochs, values) if v is not None]
        if not valid:
            continue
        es, vs = zip(*valid)
        plot_one_metric(list(es), list(vs), zh,
                        f'整体 - {zh}',
                        dirs['整体指标'][0], dirs['整体指标'][1],
                        args.smoothing)
        overall_series.append((zh, list(es), list(vs)))
    if overall_series:
        plot_combined(overall_series,
                      os.path.join(dirs['整体指标'][1], '六项指标汇总.png'),
                      '整体六项指标汇总')
        plot_combined(overall_series,
                      os.path.join(dirs['整体指标'][0],
                                   '六项指标汇总_平滑.png'),
                      '整体六项指标汇总（平滑）',
                      smoothing=args.smoothing)
    print('[完成] 整体指标图已生成')

    # ---- 每个作物（每类）指标 ----
    for en_name, zh_name in CLASS_ALIASES.items():
        dir_tb, dir_raw = dirs[zh_name]
        crop_series = []
        for base, zh_metric in PERCLASS_METRICS.items():
            tag = f'per_class/{base}_{en_name}'
            values = [per_epoch[e].get(tag) for e in epochs]
            if all(v is None for v in values):
                print(f'[跳过] {tag} 不存在')
                continue
            valid = [(e, v) for e, v in zip(epochs, values) if v is not None]
            if not valid:
                continue
            es, vs = zip(*valid)
            plot_one_metric(list(es), list(vs), zh_metric,
                            f'{zh_name} - {zh_metric}',
                            dir_tb, dir_raw, args.smoothing)
            crop_series.append((zh_metric, list(es), list(vs)))
        if crop_series:
            plot_combined(crop_series,
                          os.path.join(dir_raw,
                                       f'{zh_name}全部指标汇总.png'),
                          f'{zh_name}全部指标汇总')
            plot_combined(crop_series,
                          os.path.join(dir_tb,
                                       f'{zh_name}全部指标汇总_平滑.png'),
                          f'{zh_name}全部指标汇总（平滑）',
                          smoothing=args.smoothing)
        print(f'[完成] {zh_name} 指标图已生成')

    print(f'[完成] 所有图已保存到: {os.path.abspath(args.out_dir)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
