"""
训练脚本, 可选择两种数据集:
    python train.py                       # 使用 cfgs.yaml 中的 dataset
    python train.py --dataset rml2016
    python train.py --dataset rml2018

训练设置 (对应论文 IV-B):
    Adam, 初始学习率 1e-3; 验证损失连续 5 个 epoch 不下降 -> 学习率减半 (ReduceLROnPlateau);
    验证损失连续 50 个 epoch 不下降 -> 早停, 并保存验证损失最低的权重; 最多 1000 个 epoch; batch_size = 100。
    以上数值均可在 cfgs.yaml 中修改。
    开始训练前会打印 Param / FLOPs 统计表, 之后每个 epoch 的进度条上也会显示 Param / FLOPs。

"""
import importlib
_ic_amc = importlib.import_module('ic-amc')      # 文件名含连字符, 不能用 from ic-amc import
ICAMC, ic_amc_loss = _ic_amc.ICAMC, _ic_amc.ic_amc_loss
import copy
import math
import torch
import argparse
import pandas as pd
from load_data import load_data, read_cfg
import torch.utils.data as Data
import torch.nn as nn
from datetime import datetime
from tqdm import tqdm
import sys
import os


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_cuda = device.type == 'cuda'

if use_cuda:
    torch.backends.cudnn.benchmark = True          # 输入尺寸固定, 让 cuDNN 自动挑选最快的卷积算法
    torch.backends.cuda.matmul.allow_tf32 = True   # Ampere 及以上显卡: 矩阵乘使用 TF32
    torch.backends.cudnn.allow_tf32 = True

USE_AMP = False
AMP_DTYPE = torch.bfloat16 if (use_cuda and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
LOG_EVERY = 20      # 每隔多少个 batch 才刷新一次进度条上的数值 (避免每个 batch 都 .item() 同步 GPU)
FLOPS_AS_MACS = True
AUG_PHASE_ROTATION = True


def make_scaler(enabled):
    try:
        from torch.amp import GradScaler            # torch >= 2.3
        return GradScaler('cuda', enabled=enabled)
    except ImportError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def random_phase_rotation(x):
    """
    x: [B,1,2,L], 第 0 行为 I, 第 1 行为 Q
    给每个样本各抽一个 [0, 2*pi) 的随机角度 theta, 把 I/Q 当作复数 I+jQ 乘以 exp(j*theta):
        I' = I*cos(theta) - Q*sin(theta)
        Q' = I*sin(theta) + Q*cos(theta)
    幅度 A 不变 (所以每个样本的功率仍为 1, 与 load_data 里的功率归一化一致), 只有相位 P 整体平移 theta; 标签不变。
    返回形状仍为 [B,1,2,L]。
    """
    theta = torch.rand(x.size(0), 1, device=x.device, dtype=x.dtype) * (2.0 * math.pi)
    c, s = theta.cos(), theta.sin()
    i, q = x[:, 0, 0], x[:, 0, 1]
    return torch.stack([i * c - q * s, i * s + q * c], dim=1).unsqueeze(1)


def make_loader(dataset, batch_size, shuffle):
    """
    数据已经全部在内存里 (TensorDataset), 原来的 DataLoader 会逐样本取 100 次再 stack, 并且 num_workers=1
    (Windows 下还要 spawn 进程 + 进程间拷贝)。这里改成"一次按下标列表取整个 batch", 不需要 worker 进程。
    """
    sampler = Data.RandomSampler(dataset) if shuffle else Data.SequentialSampler(dataset)
    batch_sampler = Data.BatchSampler(sampler, batch_size=batch_size, drop_last=False)
    return Data.DataLoader(dataset, sampler=batch_sampler, batch_size=None,
                           num_workers=0, pin_memory=use_cuda)


def train_valid(model, args, train_dataloader, valid_dataloader, criterion, optimizer, tag, alpha=0.5,
                scheduler=None, early_stop_patience=50, cost=None):
    """
    tag                 : 数据集名称, 用于区分不同数据集的模型文件和日志
    alpha               : 论文式 (18) 中 CNN / RNN 两条支路损失的权重, Loss = alpha*(L_CNN+L_RNN) + L_combine
    scheduler           : ReduceLROnPlateau 调度器, 每个 epoch 末用验证损失调用一次 (论文: 5 个 epoch 不降 -> 学习率减半)
    early_stop_patience : 验证损失连续多少个 epoch 不下降就提前停止 (论文: 50); 0 表示不早停
    cost                : print_model_cost 返回的统计结果, 用于在进度条和日志里显示 Param / FLOPs
    """
    train_loss_all = []
    train_acc_all = []
    valid_loss_all = []
    valid_acc_all = []
    train_ce_all = []
    valid_ce_all = []
    best_loss = float('inf')
    best_acc = 0.0
    best_epoch = -1
    bad_epochs = 0
    lr_all = []
    best_train_acc = 0.0
    start_time = datetime.now().strftime("%Y-%m-%d-%H")
    best_path = None
    log_file = 'output_{}.txt'.format(tag)

    scaler = make_scaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)   # bf16 不需要 loss scaling

    cost_str = cost['text'] if cost else ''
    with open(log_file, 'a') as file:
        file.write('==== train start {} | optimizer {} lr={} | epochs={} | batch={} | early_stop_patience={} | aug_phase_rotation={} | {} ====\n'.format(
            datetime.now().strftime("%Y-%m-%d %H:%M"), type(optimizer).__name__, optimizer.param_groups[0]['lr'],
            args['epochs'], getattr(train_dataloader.sampler, 'batch_size', '?'), early_stop_patience,
            AUG_PHASE_ROTATION, cost_str))

    for epoch in range(args['epochs']):
        cur_lr = optimizer.param_groups[0]['lr']
        lr_all.append(cur_lr)
        make_desc = lambda stage='': 'Epoch {}/{}{}{}'.format(epoch, args['epochs'], stage, ' | ' + cost_str if cost_str else '')
        train_loss_t = torch.zeros((), device=device)
        train_corr_t = torch.zeros((), dtype=torch.long, device=device)
        train_num = 0
        train_ce_t = torch.zeros((), device=device)
        valid_loss_t = torch.zeros((), device=device)
        valid_corr_t = torch.zeros((), dtype=torch.long, device=device)
        valid_num = 0
        valid_ce_t = torch.zeros((), device=device)

        bar = tqdm(total=len(train_dataloader) + len(valid_dataloader),
                   desc=make_desc(),
                   unit='batch', dynamic_ncols=True, mininterval=1.0, file=sys.stdout)

        model.train()     # 训练
        for batch_idx, (input, target) in enumerate(train_dataloader):
            input = input.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if AUG_PHASE_ROTATION:
                input = random_phase_rotation(input)
            with torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                output, out_cnn, out_rnn = model(input, aux=True)
                loss, ce_comb = ic_amc_loss((output, out_cnn, out_rnn), target, criterion, alpha)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = input.size(0)
            pre_lab = torch.argmax(output, 1)
            target_lab = torch.argmax(target, 1)
            train_loss_t += loss.detach().float() * bs
            train_ce_t += ce_comb.float() * bs
            train_corr_t += (pre_lab == target_lab).sum()
            train_num += bs

            bar.update(1)
            if (batch_idx + 1) % LOG_EVERY == 0:
                bar.set_postfix(tr_loss='{:.4f}'.format(train_loss_t.item() / train_num),
                                tr_acc='{:.4f}'.format(train_corr_t.item() / train_num),
                                refresh=False)
        train_loss = train_loss_t.item()
        train_corrects = train_corr_t.item()

        model.eval()     # 验证
        with torch.no_grad():
            bar.set_description(make_desc(' [valid]'), refresh=False)
            for batch_idx, (input, target) in enumerate(valid_dataloader):
                input = input.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=False):
                    output, out_cnn, out_rnn = model(input, aux=True)
                    loss, ce_comb = ic_amc_loss((output, out_cnn, out_rnn), target, criterion, alpha)
                bs = input.size(0)
                valid_loss_t += loss.detach().float() * bs
                valid_ce_t += ce_comb.float() * bs
                valid_corr_t += (torch.argmax(output, 1) == torch.argmax(target, 1)).sum()
                valid_num += bs

                bar.update(1)
                if (batch_idx + 1) % LOG_EVERY == 0:
                    bar.set_postfix(tr_loss='{:.4f}'.format(train_loss / train_num),
                                    tr_acc='{:.4f}'.format(train_corrects / train_num),
                                    val_loss='{:.4f}'.format(valid_loss_t.item() / valid_num),
                                    val_acc='{:.4f}'.format(valid_corr_t.item() / valid_num),
                                    refresh=False)
        valid_loss = valid_loss_t.item()
        valid_corrects = valid_corr_t.item()

        train_loss_all.append(train_loss / train_num)
        train_acc_all.append(train_corrects / train_num)
        valid_loss_all.append(valid_loss / valid_num)
        valid_acc_all.append(valid_corrects / valid_num)
        train_ce_all.append(train_ce_t.item() / train_num)
        valid_ce_all.append(valid_ce_t.item() / valid_num)

        if train_acc_all[-1] > best_train_acc:
            old = './IC-AMC-{}-train-{}-{:.4f}.pkl'.format(tag, start_time, best_train_acc)
            if os.path.exists(old):
                os.remove(old)
            best_train_acc = train_acc_all[-1]
            torch.save(model.state_dict(),
                       './IC-AMC-{}-train-{}-{:.4f}.pkl'.format(tag, start_time, best_train_acc),
                       _use_new_zipfile_serialization=False)

        if valid_loss_all[-1] < best_loss:
            if best_path is not None and os.path.exists(best_path):
                os.remove(best_path)
            best_loss = valid_loss_all[-1]
            best_acc = valid_acc_all[-1]
            best_epoch = epoch
            bad_epochs = 0
            best_path = './IC-AMC-{}-{}-{:.4f}.pkl'.format(tag, start_time, best_acc)
            torch.save(model.state_dict(), best_path, _use_new_zipfile_serialization=False)
        else:
            bad_epochs += 1

        with open(log_file, 'a') as file:
            file.write('time:{}\n'.format(datetime.now().strftime("%Y-%m-%d %H:%M")))
            file.write('{} Train Loss: {:.4f}  Train CE(comb): {:.4f}  Train Acc: {:.4f}  lr: {:.3e}\n'.format(
                epoch, train_loss_all[-1], train_ce_all[-1], train_acc_all[-1], cur_lr))
            file.write('{} Val Loss: {:.4f}  Val CE(comb): {:.4f}  val Acc: {:.4f}  best_loss:{:.4f} (acc {:.4f}, epoch {})  no_improve:{}/{}\n'.format(
                epoch, valid_loss_all[-1], valid_ce_all[-1], valid_acc_all[-1], best_loss, best_acc, best_epoch,
                bad_epochs, early_stop_patience))

        bar.set_description(make_desc(), refresh=False)
        bar.set_postfix(tr_loss='{:.4f}'.format(train_loss_all[-1]),
                        tr_acc='{:.4f}'.format(train_acc_all[-1]),
                        val_loss='{:.4f}'.format(valid_loss_all[-1]),
                        val_acc='{:.4f}'.format(valid_acc_all[-1]),
                        best_loss='{:.4f}'.format(best_loss),
                        lr='{:.0e}'.format(cur_lr),
                        stall='{}/{}'.format(bad_epochs, early_stop_patience),
                        refresh=True)
        bar.close()

        if scheduler is not None:
            scheduler.step(valid_loss_all[-1])
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr < cur_lr:
                print('  [LR] 验证损失长时间未下降, 学习率 {:.3e} -> {:.3e}'.format(cur_lr, new_lr))

        if early_stop_patience and bad_epochs >= early_stop_patience:
            print('  [EarlyStop] 验证损失已连续 {} 个 epoch 未下降, 在 epoch {} 提前停止训练'.format(bad_epochs, epoch))
            break

    if best_path is not None:
        model.load_state_dict(torch.load(best_path, map_location=device))
        print('最低验证损失 {:.4f} (epoch {}), 对应验证精度 {:.4f}, 模型已保存为 {}'.format(best_loss, best_epoch, best_acc, best_path))

    train_process = pd.DataFrame(
        data={"epoch": range(len(train_loss_all)),
              "train_loss_all": train_loss_all,
              "val_loss_all": valid_loss_all,
              "train_ce_comb_all": train_ce_all,
              "val_ce_comb_all": valid_ce_all,
              "train_acc_all": train_acc_all,
              "val_acc_all": valid_acc_all,
              "lr": lr_all})
    return model, train_process


def _macs_conv2d(m, inp, out):
    """Conv2d: MACs = (输出元素个数) x (C_in/groups x k_h x k_w)。
    扩张率 dilation 只改变卷积核取样的位置, 不改变核内权重个数, 所以不影响 Param 和 MACs (只扩大感受野)。"""
    kh, kw = m.kernel_size
    return out.numel() // out.shape[0] * (m.in_channels // m.groups) * kh * kw


def _macs_linear(m, inp, out):
    """Linear: 对输入的每个位置做一次 in x out 的矩阵乘, MACs = (位置数) x in x out。"""
    return out.numel() // out.shape[0] * m.in_features


def _macs_lstm(m, inp, out):
    """LSTM: 每层、每个方向、每个时间步有 4 个门, 每个门 H x (in + H) 次乘加 (in 为该层输入维度, H 为隐藏单元数)。
    第 0 层 in = input_size, 之后各层 in = 方向数 x H (双向时是 2H)。"""
    x = inp[0]
    T = x.shape[1] if m.batch_first else x.shape[0]
    H = m.hidden_size
    D = 2 if m.bidirectional else 1
    total = 0
    for layer in range(m.num_layers):
        in_sz = m.input_size if layer == 0 else D * H
        total += D * T * 4 * H * (in_sz + H)
    return total


def _macs_mha(m, inp, out):
    """MultiheadAttention (query 长度 Lq, key/value 长度 Lk, 嵌入维度 E):
        Q 投影 Lq*E*E + K 投影 Lk*E*E + V 投影 Lk*E*E        (线性投影, 与头数无关)
      + QK^T 的 Lq*Lk*E + (注意力权重)xV 的 Lq*Lk*E            (各头加起来恰好是 E)
      + 输出投影 Lq*E*E
    本工程最后一层编码器只用最后 1 个 query (Lq=1), 但 key/value 仍是全部 L 个位置 (Lk=L), 钩子按真实形状计算, 自动反映这一点。"""
    q, k = inp[0], inp[1]
    seq = lambda t: t.shape[0] if (t.dim() == 2 or not m.batch_first) else t.shape[1]
    Lq, Lk, E = seq(q), seq(k), m.embed_dim
    return Lq * E * E + Lk * m.kdim * E + Lk * m.vdim * E + 2 * Lq * Lk * E + Lq * E * E


_MAC_FUNCS = ((nn.Conv2d, _macs_conv2d), (nn.Linear, _macs_linear),
              (nn.LSTM, _macs_lstm), (nn.MultiheadAttention, _macs_mha))
_PARAM_ONLY = (nn.modules.batchnorm._BatchNorm, nn.LayerNorm)


def profile_model(model, sample):
    """
    统计模型的参数量与单样本推理计算量, 不改动原模型 (在 CPU 的深拷贝上做一次前向)。
    sample: 任意 [B,1,2,L] 的输入张量, 只取第 1 个样本。
    返回 dict:
        params_inference / params_total : 推理参数量 (不含 aux_*) / 全部参数量 (含训练用辅助头)
        macs / flops                    : 乘加次数 / 按 FLOPS_AS_MACS 口径得到的 FLOPs
        groups : [(顶层模块名, 参数量, MACs, 是否仅训练使用)]
        leaves : [(层名, 类型, 参数量, MACs)]  (每个带参数的最底层算子)
        text   : 进度条上显示的简短字符串
    """
    m = copy.deepcopy(model).cpu().train()
    x = sample[:1].detach().cpu().float()
    macs, handles = {}, []

    def make_hook(name, fn):
        def hook(mod, inp, out):
            macs[name] = macs.get(name, 0) + fn(mod, inp, out)
        return hook

    skip = {id(c) for mod in m.modules() if isinstance(mod, nn.MultiheadAttention) for c in mod.children()}
    for name, mod in m.named_modules():
        if id(mod) in skip:
            continue
        for cls, fn in _MAC_FUNCS:
            if isinstance(mod, cls):
                handles.append(mod.register_forward_hook(make_hook(name, fn)))
                break
    try:
        with torch.no_grad():
            m(x)                      # aux=False: 推理路径, 不经过 aux_* 辅助头
    finally:
        for h in handles:
            h.remove()

    groups = []
    for name, child in m.named_children():
        p = sum(q.numel() for q in child.parameters())
        mc = sum(v for k, v in macs.items() if k == name or k.startswith(name + '.'))
        groups.append((name, p, mc, name.startswith('aux_')))
    leaves, unknown = [], []
    for name, mod in m.named_modules():
        if not name or id(mod) in skip:
            continue
        if any(True for _ in mod.children()) and not isinstance(mod, nn.MultiheadAttention):
            continue
        n_p = sum(q.numel() for q in mod.parameters())
        if n_p:
            leaves.append((name, type(mod).__name__, n_p, macs.get(name, 0)))
            if not isinstance(mod, tuple(c for c, _ in _MAC_FUNCS) + _PARAM_ONLY):
                unknown.append((name, type(mod).__name__))

    total_macs = sum(macs.values())
    p_inf = sum(q.numel() for n, q in m.named_parameters() if not n.startswith('aux_'))
    p_all = sum(q.numel() for q in m.parameters())
    flops = total_macs if FLOPS_AS_MACS else 2 * total_macs
    return {'params_inference': p_inf, 'params_total': p_all, 'macs': total_macs, 'flops': flops,
            'groups': groups, 'leaves': leaves, 'unknown': unknown, 'seq_len': x.shape[-1],
            'text': 'Param {:.3f}M | FLOPs {:.2f}M'.format(p_inf / 1e6, flops / 1e6)}


def print_model_cost(model, sample, detail=False):
    """训练开始前打印一次 Param / FLOPs 统计表; 返回 profile_model 的结果 (统计失败返回 None, 不影响训练)。"""
    try:
        c = profile_model(model, sample)
    except Exception as e:
        print('参数量/计算量统计失败 (不影响训练):', e)
        return None
    p_inf, macs = c['params_inference'], c['macs']
    line = '-' * 76
    print('=' * 76)
    print('模型复杂度 (单样本一次推理, 输入 [1,1,2,{}])'.format(c['seq_len']))
    print(line)
    print('{:<28s}{:>12s}{:>8s}{:>14s}{:>8s}'.format('module', 'Param', '%', 'MACs(M)', '%'))
    for name, p, mc, train_only in c['groups']:
        if train_only:
            print('{:<28s}{:>12,d}{:>8s}{:>14s}{:>8s}'.format(name + ' (train only)', p, '-', '-', '-'))
        else:
            print('{:<28s}{:>12,d}{:>7.1f}%{:>14.3f}{:>7.1f}%'.format(name, p, 100.0 * p / p_inf, mc / 1e6, 100.0 * mc / macs))
    print(line)
    print('Param (inference) : {:>12,d}  = {:.3f}M   (训练时含 aux 辅助头: {:,d})'.format(p_inf, p_inf / 1e6, c['params_total']))
    print('MACs              : {:>12,d}  = {:.3f}M'.format(int(macs), macs / 1e6))
    print('FLOPs (2 x MACs)  : {:>12,d}  = {:.3f}M'.format(int(2 * macs), 2 * macs / 1e6))
    print('进度条 / 日志中显示的 FLOPs = {} (FLOPS_AS_MACS={})'.format('MACs' if FLOPS_AS_MACS else '2 x MACs', FLOPS_AS_MACS))
    if c['unknown']:
        print('注意: 下列算子有参数但未统计 MACs: {}'.format(c['unknown']))
    if detail:
        print(line)
        print('{:<46s}{:<20s}{:>10s}{:>14s}'.format('layer', 'type', 'Param', 'MACs(M)'))
        for name, typ, p, mc in c['leaves']:
            print('{:<46s}{:<20s}{:>10,d}{:>14.3f}'.format(name, typ, p, mc / 1e6))
    print('=' * 76)
    return c


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default=None, help='rml2016 / rml2018, 默认读取 cfgs.yaml')
    parser.add_argument('--path', default=None, help='数据路径, 默认读取 cfgs.yaml')
    parser.add_argument('--cfg', default='./cfgs.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None, help='覆盖 cfgs.yaml 中的 batch_size')
    parser.add_argument('--alpha', type=float, default=None, help='覆盖 cfgs.yaml 中的 loss_alpha')
    parser.add_argument('--lr', type=float, default=None, help='覆盖 cfgs.yaml 中的 lr')
    parser.add_argument('--no_amp', action='store_true', help='关闭混合精度 (默认开启)')
    parser.add_argument('--no_aug_phase', action='store_true', help='默认开启')
    parser.add_argument('--cost_detail', action='store_true', help='打印每一层的 Param / MACs 明细')
    opt = parser.parse_args()
    if opt.no_amp:
        USE_AMP = False
    if opt.no_aug_phase:
        AUG_PHASE_ROTATION = False

    args, ds_cfg = read_cfg(opt.cfg, opt.dataset, opt.path)
    if opt.epochs is not None:
        args['epochs'] = opt.epochs
    if opt.batch_size is not None:
        ds_cfg['batch_size'] = opt.batch_size
    tag = ds_cfg['name']
    print('AMP: {}{}'.format(USE_AMP, ' ({})'.format(str(AMP_DTYPE).split('.')[-1]) if USE_AMP else ''))

    info, train, val, test = load_data(tag, ds_cfg['path'], min_snr=ds_cfg['min_snr'],
                                       splits=('train', 'val'))
    classes = info['mods']

    train_data = Data.TensorDataset(train.X, train.Y)
    valid_data = Data.TensorDataset(val.X, val.Y)
    train_dataloader = make_loader(train_data, ds_cfg['batch_size'], shuffle=True)
    valid_dataloader = make_loader(valid_data, ds_cfg['batch_size'] * 2, shuffle=False)

    alpha = opt.alpha if opt.alpha is not None else float(args.get('loss_alpha', 0.5))
    print('loss: alpha*(L_CNN+L_RNN)+L_combine, alpha = {}'.format(alpha))
    model = ICAMC(num_classes=info['num_classes'], **(args.get('model') or {}))
    model = model.to(device)
    cost = print_model_cost(model, train.X[:1], detail=opt.cost_detail)

    criterion = nn.CrossEntropyLoss()

    lr = opt.lr if opt.lr is not None else float(args.get('lr', 1e-3))
    method = str(args.get('method', 'Adam')).lower()
    if method == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=float(args.get('momentum', 0.9)),
                                    weight_decay=float(args.get('weight_decay', 0.0)))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    lr_patience = int(args.get('lr_patience', 5))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=float(args.get('lr_factor', 0.5)), patience=lr_patience, threshold=0.0)
    early_stop_patience = int(args.get('early_stop_patience', 50))
    print('optimizer: {} lr={} | ReduceLROnPlateau(factor={}, patience={}) | early stop patience={} | max epochs={} | batch_size={}'.format(
        type(optimizer).__name__, lr, scheduler.factor, lr_patience, early_stop_patience, args['epochs'], ds_cfg['batch_size']))

    model, train_process = train_valid(model, args, train_dataloader, valid_dataloader,
                                       criterion, optimizer, tag, alpha,
                                       scheduler=scheduler, early_stop_patience=early_stop_patience, cost=cost)
    train_process.to_csv('train_process_{}.csv'.format(tag), index=False)

