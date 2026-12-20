"""
测试脚本: 加载 train.py 训练好的权重, 在测试集上评估, 并输出
    1. 整体准确率随信噪比变化曲线
    2. 各个类别准确率随信噪比变化曲线
    3. 总体混淆矩阵 (所有 SNR)
    4. 0 dB 混淆矩阵 (可用 --cm_snr 改成其他 SNR)

用法:
    python test.py                                   # 使用 cfgs.yaml 中的 dataset, 自动查找最新的 "验证集最优" 权重
    python test.py --dataset rml2016
    python test.py --dataset rml2018
    python test.py --weights ./IC-AMC-rml2016-2026-11-10-12-0.9876.pkl
    python test.py --cm_snr 10 --show                # 画 10 dB 的混淆矩阵, 并弹出窗口显示

输出 (默认保存在 ./results_<dataset>/):
    acc_vs_snr_<tag>.png            整体准确率-SNR 曲线
    class_acc_vs_snr_<tag>.png      各类别准确率-SNR 曲线
    confusion_matrix_all_<tag>.png  总体混淆矩阵
    confusion_matrix_0dB_<tag>.png  0 dB 混淆矩阵
    acc_vs_snr_<tag>.csv            每个 SNR 下的整体/各类别准确率数值
    confusion_matrix_*.csv          混淆矩阵 (样本数)
"""
import sys

import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')            # 不弹窗, 只保存图片 (服务器/无显示环境也能运行)
import matplotlib.pyplot as plt

import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import importlib
ICAMC = importlib.import_module('ic-amc').ICAMC     # 文件名含连字符, 不能用 from ic-amc import
from load_data import load_data, read_cfg

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
plt.rcParams['axes.unicode_minus'] = False


def find_weights(tag, weights_dir='.'):
    """
    在 weights_dir 下查找 train.py 保存的 "验证集最优" 权重:
        IC-AMC-<tag>-<start_time>-<val_acc>.pkl
    (名字里带 -train- 的是 "训练集最优" 权重, 不使用)。有多个时取最新修改的那个。
    """
    pattern = os.path.join(weights_dir, 'IC-AMC-{}-*.pkl'.format(tag))
    train_prefix = 'IC-AMC-{}-train-'.format(tag)
    files = [f for f in glob.glob(pattern) if not os.path.basename(f).startswith(train_prefix)]
    if not files:
        raise FileNotFoundError('在 {} 下找不到 {} 的权重文件, 请用 --weights 指定'.format(
            os.path.abspath(weights_dir), pattern))
    files.sort(key=os.path.getmtime, reverse=True)
    if len(files) > 1:
        print('找到 {} 个权重文件, 使用最新的一个 (可用 --weights 手动指定):'.format(len(files)))
        for f in files:
            print('   ', f)
    return files[0]


def load_model(weights_path, num_classes, model_cfg=None):
    """model_cfg: cfgs.yaml 中 model 段的结构超参数 (必须与训练时一致, 没写则用默认值)"""
    try:
        state = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:                                  # 旧版 PyTorch 没有 weights_only 参数
        state = torch.load(weights_path, map_location=device)

    cls_keys = [k for k in state if k.startswith('classifier.') and k.endswith('.weight')]
    ckpt_classes = state[max(cls_keys, key=lambda k: int(k.split('.')[1]))].shape[0] if cls_keys else None
    if ckpt_classes is not None and ckpt_classes != num_classes:
        raise ValueError('权重文件是 {} 类, 但当前测试集有 {} 类, 请检查 --dataset / --path / min_snr 是否与训练时一致'
                         .format(ckpt_classes, num_classes))

    model = ICAMC(num_classes=num_classes, **(model_cfg or {})).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X, batch_size, use_amp, amp_dtype):
    """X: [N,1,2,L] (CPU tensor), 返回预测类别 np.ndarray [N]"""
    preds = []
    for i in tqdm(range(0, X.size(0), batch_size), desc='Testing', unit='batch',
                  dynamic_ncols=True, file=sys.stdout):
        xb = X[i:i + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(xb)
        preds.append(out.argmax(1).cpu())
    return torch.cat(preds).numpy()


def acc_by_snr(labels, preds, snr, snrs, num_classes):
    """返回 overall [S], per_class [C,S], count [S]; 某个 SNR 下没有样本的位置为 NaN"""
    S = len(snrs)
    overall = np.full(S, np.nan)
    per_class = np.full((num_classes, S), np.nan)
    count = np.zeros(S, dtype=np.int64)
    for j, s in enumerate(snrs):
        m = snr == s
        count[j] = m.sum()
        if count[j] == 0:
            continue
        overall[j] = (preds[m] == labels[m]).mean()
        for c in range(num_classes):
            mc = m & (labels == c)
            if mc.any():
                per_class[c, j] = (preds[mc] == c).mean()
    return overall, per_class, count


def confusion_matrix(labels, preds, num_classes):
    """行: 真实类别, 列: 预测类别, 元素为样本数"""
    return np.bincount(labels * num_classes + preds,
                       minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def plot_overall(snrs, overall, title, save_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(snrs, overall * 100, 'o-', lw=2, ms=5, color='tab:blue')
    k = int(np.nanargmax(overall))
    ax.annotate('max {:.2f}% @ {} dB'.format(overall[k] * 100, snrs[k]),
                xy=(snrs[k], overall[k] * 100), xytext=(0, -22), textcoords='offset points',
                ha='center', fontsize=9, arrowprops=dict(arrowstyle='-', color='gray'))
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title)
    ax.set_ylim(max(0, np.nanmin(overall) * 100 - 5), 101)
    ax.grid(True, ls='--', alpha=0.5)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_per_class(snrs, per_class, overall, mods, title, save_path):
    C = len(mods)
    cmap = plt.get_cmap('tab10' if C <= 10 else 'tab20')
    markers = ['o', 's', '^', 'v', 'D', '<', '>', 'p', '*', 'h', 'X', 'P']
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for c, name in enumerate(mods):
        ax.plot(snrs, per_class[c] * 100, marker=markers[c % len(markers)], ms=4, lw=1.5,
                color=cmap(c % cmap.N), label=name)
    ax.plot(snrs, overall * 100, 'k--', lw=2.5, label='Overall')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title)
    ax.set_ylim(-2, 102)
    ax.grid(True, ls='--', alpha=0.5)
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), ncol=1 if C <= 12 else 2, fontsize=9)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_confusion(cm, mods, title, save_path):
    """按行归一化 (每行 = 该真实类别被分到各类的比例) 后绘制"""
    C = len(mods)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    side = max(6.0, 0.55 * C + 3.0)
    fig, ax = plt.subplots(figsize=(side, side * 0.9))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(C))
    ax.set_yticks(range(C))
    ax.set_xticklabels(mods, rotation=45, ha='right')
    ax.set_yticklabels(mods)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title(title)

    fs = 10 if C <= 10 else (8 if C <= 16 else 6)
    for i in range(C):
        for j in range(C):
            v = cm_norm[i, j]
            if v < 0.005:                       # 太小的格子不写数字, 避免拥挤
                continue
            ax.text(j, i, '{:.2f}'.format(v), ha='center', va='center', fontsize=fs,
                    color='white' if v > 0.5 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default=None, help='rml2016 / rml2018, 默认读取 cfgs.yaml')
    parser.add_argument('--path', default=None, help='数据路径, 默认读取 cfgs.yaml')
    parser.add_argument('--cfg', default='./cfgs.yaml')
    parser.add_argument('--weights', default=None, help='权重文件路径, 默认自动查找最新的验证集最优权重')
    parser.add_argument('--weights_dir', default='.', help='自动查找权重时搜索的目录')
    parser.add_argument('--batch_size', type=int, default=None, help='测试 batch 大小, 默认 cfgs.yaml 中的 2 倍')
    parser.add_argument('--cm_snr', type=float, default=20, help='"指定 SNR 混淆矩阵" 使用的 SNR, 默认 0 dB')
    parser.add_argument('--out_dir', default=None, help='输出目录, 默认 ./results_<dataset>')
    parser.add_argument('--amp', action='store_true', help='推理时使用混合精度 (默认 fp32, 精度更稳)')
    parser.add_argument('--show', action='store_true', help='保存后同时弹出图像窗口')
    opt = parser.parse_args()

    args, ds_cfg = read_cfg(opt.cfg, opt.dataset, opt.path)
    tag = ds_cfg['name']
    out_dir = opt.out_dir or './results_{}'.format(tag)
    os.makedirs(out_dir, exist_ok=True)

    info, _, _, test = load_data(tag, ds_cfg['path'], min_snr=ds_cfg['min_snr'], splits=('test',))
    mods = info['mods']
    C = info['num_classes']
    labels = test.Y.argmax(dim=1).numpy().astype(np.int64)
    snr = np.asarray(test.snr)
    snrs = np.unique(snr)

    weights = opt.weights or find_weights(tag, opt.weights_dir)
    print('加载权重: {}'.format(weights))
    model = load_model(weights, C, args.get('model'))

    use_amp = bool(opt.amp and device.type == 'cuda')
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    batch_size = opt.batch_size or ds_cfg['batch_size'] * 2
    print('device: {}  batch_size: {}  AMP: {}'.format(device, batch_size, use_amp))

    preds = predict(model, test.X, batch_size, use_amp, amp_dtype)

    total_acc = float((preds == labels).mean())
    overall, per_class, count = acc_by_snr(labels, preds, snr, snrs, C)
    cm_all = confusion_matrix(labels, preds, C)


    cm_target = float(opt.cm_snr)
    k = int(np.argmin(np.abs(snrs - cm_target)))
    cm_snr = snrs[k]
    if float(cm_snr) != cm_target:
        print('[警告] 测试集中没有 {} dB 的样本, 改用最接近的 {} dB'.format(cm_target, cm_snr))
    m_cm = snr == cm_snr
    cm_snr_mat = confusion_matrix(labels[m_cm], preds[m_cm], C)
    acc_cm_snr = float((preds[m_cm] == labels[m_cm]).mean())

    table = pd.DataFrame({'snr': snrs, 'num_samples': count, 'overall': overall})
    for c, name in enumerate(mods):
        table[name] = per_class[c]
    print('\n测试样本数: {}   总体准确率: {:.4f}'.format(len(labels), total_acc))
    print('{} dB 准确率: {:.4f} ({} 个样本)'.format(cm_snr, acc_cm_snr, int(m_cm.sum())))
    print('\n各 SNR 下的准确率:')
    print(table[['snr', 'num_samples', 'overall']].to_string(index=False, float_format=lambda v: '{:.4f}'.format(v)))
    print('\n各类别总体准确率 (所有 SNR):')
    for c, name in enumerate(mods):
        n_c = cm_all[c].sum()
        print('  {:<12s} {:.4f}  ({} 个样本)'.format(name, cm_all[c, c] / max(n_c, 1), n_c))

    table.to_csv(os.path.join(out_dir, 'acc_vs_snr_{}.csv'.format(tag)), index=False, encoding='utf-8-sig')
    cm_name = '{}dB'.format(int(cm_snr) if float(cm_snr).is_integer() else cm_snr)
    pd.DataFrame(cm_all, index=mods, columns=mods).to_csv(
        os.path.join(out_dir, 'confusion_matrix_all_{}.csv'.format(tag)), encoding='utf-8-sig')
    pd.DataFrame(cm_snr_mat, index=mods, columns=mods).to_csv(
        os.path.join(out_dir, 'confusion_matrix_{}_{}.csv'.format(cm_name, tag)), encoding='utf-8-sig')

    title_ds = info.get('title', tag)
    figs = [
        plot_overall(snrs, overall,
                     '{}: overall accuracy vs. SNR'.format(title_ds),
                     os.path.join(out_dir, 'acc_vs_snr_{}.png'.format(tag))),
        plot_per_class(snrs, per_class, overall, mods,
                       '{}: per-class accuracy vs. SNR'.format(title_ds),
                       os.path.join(out_dir, 'class_acc_vs_snr_{}.png'.format(tag))),
        plot_confusion(cm_all, mods,
                       'Confusion matrix (all SNR), Acc = {:.2f}%'.format(total_acc * 100),
                       os.path.join(out_dir, 'confusion_matrix_all_{}.png'.format(tag))),
        plot_confusion(cm_snr_mat, mods,
                       'Confusion matrix (SNR = {} dB), Acc = {:.2f}%'.format(cm_snr, acc_cm_snr * 100),
                       os.path.join(out_dir, 'confusion_matrix_{}_{}.png'.format(cm_name, tag))),
    ]
    print('\n结果已保存到: {}'.format(os.path.abspath(out_dir)))

    if opt.show:
        plt.show()
    for f in figs:
        plt.close(f)


if __name__ == '__main__':
    main()
