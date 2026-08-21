# -*- coding: utf-8 -*-
import os, re, shutil, sys

CLASS_NAMES = ['background', 'rapeseed', 'wheat', 'rice']
METRIC_REL_PATH = os.path.join('AgriFM', 'evaluation', 'metric', 'iou_metric.py')

def patch_metric(path):
    s = open(path, encoding='utf-8').read()
    original = s
    if ('class_names: Optional[Sequence[str]] = None' in s
            and 'per-class metrics for TensorBoard' in s):
        print(f'[skip] {path} already patched')
        return False
    old_sig = ("                 format_only: bool = False,\n"
               "                 prefix: Optional[str] = None,\n"
               "                 **kwargs) -> None:")
    new_sig = ("                 format_only: bool = False,\n"
               "                 prefix: Optional[str] = None,\n"
               "                 class_names: Optional[Sequence[str]] = None,\n"
               "                 **kwargs) -> None:")
    assert old_sig in s, 'MARKER: __init__ signature'
    s = s.replace(old_sig, new_sig, 1)
    s = s.replace("        self.format_only = format_only\n",
                  "        self.format_only = format_only\n"
                  "        self.class_names = class_names\n", 1)
    old_block = (
        "        class_names = range(self.num_classes)\n"
        "\n"
        "        # summary table\n"
        "        ret_metrics_summary = OrderedDict({\n"
        "            ret_metric: np.round(np.nanmean(ret_metric_value) * 100, 2)\n"
        "            for ret_metric, ret_metric_value in ret_metrics.items()\n"
        "        })\n"
        "        metrics = dict()\n"
        "        for key, val in ret_metrics_summary.items():\n"
        "            if key == 'aAcc':\n"
        "                metrics[key] = val\n"
        "            else:\n"
        "                metrics['m' + key] = val\n"
        "\n"
        "        # each class table\n"
        "        ret_metrics.pop('aAcc', None)\n"
        "        ret_metrics_class = OrderedDict({\n"
        "            ret_metric: np.round(ret_metric_value * 100, 2)\n"
        "            for ret_metric, ret_metric_value in ret_metrics.items()\n"
        "        })\n"
        "        ret_metrics_class.update({'Class': class_names})\n"
        "        ret_metrics_class.move_to_end('Class', last=False)\n"
        "        class_table_data = PrettyTable()\n"
        "        for key, val in ret_metrics_class.items():\n"
        "            class_table_data.add_column(key, val)\n"
        "\n"
        "        print_log('per class results:', logger)\n"
        "        print_log('\\n' + class_table_data.get_string(), logger=logger)\n"
        "\n"
        "        return metrics")
    new_block = (
        "        # use class names if provided, otherwise class indices\n"
        "        if self.class_names is not None and len(self.class_names) == self.num_classes:\n"
        "            class_names = list(self.class_names)\n"
        "        else:\n"
        "            class_names = [str(i) for i in range(self.num_classes)]\n"
        "\n"
        "        # summary table\n"
        "        ret_metrics_summary = OrderedDict({\n"
        "            ret_metric: np.round(np.nanmean(ret_metric_value) * 100, 2)\n"
        "            for ret_metric, ret_metric_value in ret_metrics.items()\n"
        "        })\n"
        "        metrics = dict()\n"
        "        for key, val in ret_metrics_summary.items():\n"
        "            if key == 'aAcc':\n"
        "                metrics[key] = val\n"
        "            else:\n"
        "                metrics['m' + key] = val\n"
        "\n"
        "        # each class table\n"
        "        ret_metrics.pop('aAcc', None)\n"
        "        ret_metrics_class = OrderedDict({\n"
        "            ret_metric: np.round(ret_metric_value * 100, 2)\n"
        "            for ret_metric, ret_metric_value in ret_metrics.items()\n"
        "        })\n"
        "        ret_metrics_class.update({'Class': class_names})\n"
        "        ret_metrics_class.move_to_end('Class', last=False)\n"
        "        class_table_data = PrettyTable()\n"
        "        for key, val in ret_metrics_class.items():\n"
        "            class_table_data.add_column(key, val)\n"
        "\n"
        "        print_log('per class results:', logger)\n"
        "        print_log('\\n' + class_table_data.get_string(), logger=logger)\n"
        "\n"
        "        # ===== per-class metrics for TensorBoard =====\n"
        "        # e.g. IoU_rapeseed / Fscore_wheat / Precision_rice / Recall_rice / Acc_background\n"
        "        for ret_metric, ret_metric_value in ret_metrics.items():\n"
        "            for class_id, class_metric_value in enumerate(ret_metric_value):\n"
        "                metrics[f'{ret_metric}_{class_names[class_id]}'] = float(\n"
        "                    np.round(class_metric_value * 100, 2))\n"
        "\n"
        "        return metrics")
    assert old_block in s, 'MARKER: compute_metrics tail'
    s = s.replace(old_block, new_block, 1)
    shutil.copy(path, path + '.bak_v6')
    open(path, 'w', encoding='utf-8').write(s)
    print(f'[ok] patched {path}')

def patch_config(path):
    if not os.path.exists(path):
        print(f'[skip] config not found: {path}')
        return
    s = open(path, encoding='utf-8').read()
    original = s
    names = "['background', 'rapeseed', 'wheat', 'rice']"
    if 'class_names=' + names in s:
        print(f'[skip] {path} already patched')
        return
    for key in ('val_evaluator', 'test_evaluator'):
        pat = re.compile(r'(' + key + r'\s*=\s*dict\(.*?ignore_index\s*=\s*-?\d+)\)', flags=re.S)
        if pat.search(s):
            s = pat.sub(lambda m: m.group(1) + ', class_names=' + names + ')', s, count=1)
    shutil.copy(path, path + '.bak_v6')
    open(path, 'w', encoding='utf-8').write(s)
    print(f'[ok] patched {path}')

patch_metric(METRIC_REL_PATH)
if len(sys.argv) > 1:
    patch_config(sys.argv[1])
