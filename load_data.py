"""
统一数据加载模块 (合并原 load_data2016.py 与 load_data2018.py)

支持的数据集 (dataset 参数, 大小写/下划线/点号不敏感):
    'rml2016' / '2016'          RML2016.10a_dict.pkl          样本 2 x 128,  11 类
    'rml2018' / '2018'          RML2018.01a 的 hdf5 (X/Y/Z)   样本 2 x 1024, 24 类(或其子集)

统一的返回值:
    info, train, val, test = load_data('rml2016')

    info  : dict, 键为 name / mods / snrs / num_classes / seq_len
    train / val / test : Split(X, Y, snr) 命名元组
        X   : torch.float32, [N, 1, 2, L]
        Y   : torch.float32, one-hot, [N, num_classes]
        snr : np.ndarray, [N], 每个样本的 SNR (dB)

划分方式:
    rml2016 / rml2018 : 固定随机种子 2022, 按 8:1:1 划分训练/验证/测试
                        (训练集与原代码的 8:2 划分中的训练集完全相同, 原 20% 测试部分再均分为验证集和测试集)。
"""
import os
import pickle
from collections import namedtuple

import numpy as np
import torch

Split = namedtuple('Split', ['X', 'Y', 'snr'])

# ---------------------------------------------------------------------------
# 默认路径 (也可以在 cfgs.yaml 中或调用时用 path 参数覆盖)
# ---------------------------------------------------------------------------
DEFAULT_PATHS = {
    'rml2016': r'E:/data/radioML/RML2016.10a/RML2016.10a_dict.pkl',
    'rml2018': r'E:/data/radioML/2018.01.OSC.0001_1024x2M.h5/GOLD_XYZ_OSC.0001_1024.hdf5',
}

DATASET_TITLES = {
    'rml2016': 'RadioML 2016.10a',
    'rml2018': 'RadioML 2018.01a',
}

RML2018_MODS = ['OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
                '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
                '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
                'FM', 'GMSK', 'OQPSK']

_ALIASES = {
    '2016': 'rml2016', 'rml2016': 'rml2016', 'rml201610a': 'rml2016', 'radioml2016': 'rml2016',
    '2018': 'rml2018', 'rml2018': 'rml2018', 'rml201801a': 'rml2018', 'radioml2018': 'rml2018',
}


def normalize_name(name):
    """把各种写法统一成 'rml2016' / 'rml2018'"""
    key = str(name).lower()
    for ch in ' ._-':
        key = key.replace(ch, '')
    if key not in _ALIASES:
        raise ValueError("未知数据集 '{}', 可选: rml2016 / rml2018".format(name))
    return _ALIASES[key]


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _to_onehot(labels, num_classes):
    labels = np.asarray(labels, dtype=np.int64)
    y = np.zeros((len(labels), num_classes), dtype=np.float32)
    y[np.arange(len(labels)), labels] = 1.0
    return y


def _tidy_snr(snr):
    """SNR 若全为整数则转为 int, 便于打印/作图; 否则保持 float32"""
    snr = np.asarray(snr).reshape(-1)
    if np.all(np.isclose(snr, np.round(snr))):
        return np.round(snr).astype(np.int64)
    return snr.astype(np.float32)


def _random_split(n, train_ratio=0.8, seed=2022):
    """与原 load_data2016/2018 完全相同的划分方式 (相同种子得到相同的训练集)"""
    np.random.seed(seed)
    train_idx = np.random.choice(range(0, int(n)), size=int(n * train_ratio), replace=False)
    test_idx = np.setdiff1d(np.arange(n), train_idx)
    return train_idx, test_idx


def _random_split3(n, train_ratio=0.8, seed=2022):
    """
    按 train_ratio : (1-train_ratio)/2 : (1-train_ratio)/2 划分, train_ratio=0.8 即 8:1:1。
    训练集下标与原来的 _random_split 完全一致 (相同种子得到相同训练集),
    原来的 "测试集" 这 20% 再被随机均分为验证集和测试集。
    """
    train_idx, rest_idx = _random_split(n, train_ratio, seed)
    rest_idx = np.random.RandomState(seed).permutation(rest_idx)
    n_val = len(rest_idx) // 2
    val_idx = np.sort(rest_idx[:n_val])
    test_idx = np.sort(rest_idx[n_val:])
    return train_idx, val_idx, test_idx


def _make_split(X, labels, snr, num_classes, idx=None):
    if idx is not None:
        X, labels, snr = X[idx], labels[idx], snr[idx]
    x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).unsqueeze(1)  # [N,1,2,L]
    y = torch.from_numpy(_to_onehot(labels, num_classes))                        # [N,C]
    return Split(x, y, np.asarray(snr))


def _filter_snr(X, labels, snr, min_snr):
    if min_snr is None:
        return X, labels, snr
    keep = np.where(snr >= min_snr)[0]
    return X[keep], labels[keep], snr[keep]


def _compact(labels, names):
    """去掉没有任何样本的类别, 重新编号为 0..C-1 (例如只取了 24 类中的 8 类)"""
    present = np.unique(labels)
    if len(present) == len(names):
        return labels, names
    remap = -np.ones(len(names), dtype=np.int64)
    remap[present] = np.arange(len(present))
    new_names = [names[i] for i in present]
    print('[load_data] 数据中只出现了 {}/{} 个类别, 已重新编号: {}'.format(
        len(present), len(names), new_names))
    return remap[labels], new_names


# ---------------------------------------------------------------------------
# RML2016.10a
# ---------------------------------------------------------------------------
def _load_rml2016(path, train_ratio, seed, min_snr):
    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')      # data.keys() = [('8PSK', -10), ...]
    snrs, mods = map(lambda j: sorted(list(set(map(lambda x: x[j], data.keys())))), [1, 0])

    X, labels, snr = [], [], []
    for mi, mod in enumerate(mods):
        for s in snrs:
            x = data[(mod, s)]                        # [1000, 2, 128]
            X.append(x)
            labels.append(np.full(x.shape[0], mi, dtype=np.int64))
            snr.append(np.full(x.shape[0], s))
    X = np.vstack(X).astype(np.float32)
    X = X / (np.sqrt((X ** 2).sum(axis=1).mean(axis=1))[:, None, None] + 1e-12)
    labels = np.concatenate(labels)
    snr = _tidy_snr(np.concatenate(snr))
    mods = [m.decode() if isinstance(m, bytes) else str(m) for m in mods]

    X, labels, snr = _filter_snr(X, labels, snr, min_snr)
    train_idx, val_idx, test_idx = _random_split3(X.shape[0], train_ratio, seed)
    C = len(mods)
    train = _make_split(X, labels, snr, C, train_idx)
    val = _make_split(X, labels, snr, C, val_idx)
    test = _make_split(X, labels, snr, C, test_idx)
    return mods, train, val, test


# ---------------------------------------------------------------------------
# RML2018.01a (hdf5: X [N,1024,2], Y [N,24] one-hot, Z [N,1] SNR)
# ---------------------------------------------------------------------------
def _load_rml2018(path, train_ratio, seed, min_snr, class_names=None, compact=True):
    import h5py
    with h5py.File(path, 'r') as f:
        X = f['X'][:]                                 # [N, 1024, 2]
        Y = f['Y'][:]                                 # [N, 24]
        Z = f['Z'][:]                                 # [N, 1]
    X = X.transpose(0, 2, 1)                          # -> [N, 2, 1024]
    labels = np.argmax(Y, axis=1).astype(np.int64)
    snr = _tidy_snr(Z)
    n_cls = Y.shape[1]
    del Y, Z

    if class_names is not None:
        names = list(class_names)
    elif n_cls == len(RML2018_MODS):
        names = list(RML2018_MODS)
    else:
        names = ['class{}'.format(i) for i in range(n_cls)]
    if len(names) != n_cls:
        raise ValueError('class_names 数量 ({}) 与 Y 的列数 ({}) 不一致'.format(len(names), n_cls))
    if compact:
        labels, names = _compact(labels, names)

    X, labels, snr = _filter_snr(X, labels, snr, min_snr)
    train_idx, val_idx, test_idx = _random_split3(X.shape[0], train_ratio, seed)
    C = len(names)
    train = _make_split(X, labels, snr, C, train_idx)
    val = _make_split(X, labels, snr, C, val_idx)
    test = _make_split(X, labels, snr, C, test_idx)
    return names, train, val, test


# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------
def load_data(dataset='rml2016', path=None, train_ratio=0.8, seed=2022, min_snr=None,
              class_names=None, compact_classes=True, splits=('train', 'val', 'test')):
    """
    参数
        dataset         : 'rml2016' / 'rml2018' (也可写 '2016' / '2018')
        path            : 数据路径, None 时使用 DEFAULT_PATHS
        train_ratio     : 随机划分时训练集比例, 默认 0.8; rml2016 / rml2018 中剩余部分均分给验证集和测试集 (8:1:1)
        seed            : 随机划分种子, 默认 2022 (与原代码一致)
        min_snr         : 只保留 SNR >= min_snr 的样本, None 表示全部保留
                          (对应原 load_data_2018 中的 select_SNR=True, 当时阈值为 -6)
        class_names     : rml2018 的自定义类别名 (数量需与 Y 的列数一致)
        compact_classes : rml2018 中去掉没有样本的类别 (如只抽取了 24 类中的 8 类)
        splits          : 需要的子集, 例如测试时只要 ('test',)
    返回
        info, train, val, test
    """
    name = normalize_name(dataset)
    path = path or DEFAULT_PATHS[name]
    if not os.path.exists(path):
        raise FileNotFoundError('{} 数据路径不存在: {}'.format(name, path))
    print('[load_data] 读取 {} : {}'.format(name, path))

    if name == 'rml2016':
        mods, train, val, test = _load_rml2016(path, train_ratio, seed, min_snr)
    else:
        mods, train, val, test = _load_rml2018(path, train_ratio, seed, min_snr,
                                               class_names, compact_classes)

    train = train if 'train' in splits else None
    val = val if 'val' in splits else None
    test = test if 'test' in splits else None

    parts = [s for s in (train, val, test) if s is not None]
    snrs = sorted(set(np.concatenate([s.snr for s in parts]).tolist()))
    info = {
        'name': name,
        'title': DATASET_TITLES[name],
        'mods': list(mods),
        'snrs': snrs,
        'num_classes': len(mods),
        'seq_len': int(parts[0].X.shape[-1]),
    }

    print('[load_data] 类别 ({}): {}'.format(info['num_classes'], info['mods']))
    print('[load_data] SNR: {} ~ {} dB, 共 {} 个点'.format(snrs[0], snrs[-1], len(snrs)))
    for k, s in (('train', train), ('val', val), ('test', test)):
        if s is not None:
            same = ' (与 test 相同)' if k == 'val' and s is test else ''
            print('[load_data] {:5s}: X {} Y {}{}'.format(k, tuple(s.X.shape), tuple(s.Y.shape), same))
    return info, train, val, test


def read_cfg(cfg_path='./cfgs.yaml', dataset=None, path=None):
    """
    读取 cfgs.yaml, 返回 (args, ds_cfg)
        args   : 整个 yaml 字典
        ds_cfg : 当前数据集的配置 {'name', 'path', 'batch_size', 'min_snr'}
    dataset / path 不为 None 时覆盖 yaml 中的设置 (用于命令行参数)
    """
    import yaml
    with open(cfg_path, encoding='utf-8') as f:
        args = yaml.load(f, Loader=yaml.FullLoader)
    name = normalize_name(dataset or args.get('dataset', 'rml2016'))
    sub = (args.get('datasets') or {}).get(name) or {}
    ds_cfg = {
        'name': name,
        'path': path or sub.get('path') or DEFAULT_PATHS[name],
        'batch_size': int(sub.get('batch_size') or args.get('batch_size', 500)),
        'min_snr': sub.get('min_snr'),
    }
    return args, ds_cfg


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='rml2016')
    p.add_argument('--path', default=None)
    a = p.parse_args()
    load_data(a.dataset, a.path)
