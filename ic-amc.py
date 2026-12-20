
import copy
import torch
import torch.nn as nn


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class TransformerClassifier(nn.Module):
    def __init__(self, d_model=256, nhead=8, ffn_dim=200, dropout=0.3, num_layers=2):
        """
        d_model   : 模型维度 = IC-CNN 输出维度 + BiLSTM 输出维度 (论文 Table 1: 256)
        nhead     : 注意力头数 (论文 Table 1: 8)
        ffn_dim   : 前馈层隐藏维度 (论文 Fig.4: Linear 256*100 -> Linear 100*256, 即 100)
        dropout   : 编码器内 Dropout 概率
        num_layers: 编码器层数 (论文 Fig.4 只画了 1 层)
        """
        super(TransformerClassifier, self).__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, nhead, ffn_dim, dropout, batch_first=True)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        返回 [B, d_model], 即 "完整编码器输出的最后一个时间步" (数学上与逐层完整计算后再取 [:, -1, :] 等价)。

        原因: 下游只用到最后一个时间步的输出, 而最后一层 Transformer 中, 只有
        "最后一个 query" 的结果会被用到, 所以最后一层只需计算 1 个 query 对全部 key/value 的注意力,
        可省掉一整层 L x L (L=1024) 的注意力矩阵及其 FFN 计算。
        前面各层 (若有) 仍然完整计算 (后一层的 key/value 依赖前一层所有位置的输出)。
        这里直接复用 nn.TransformerEncoderLayer 内部的子模块, 计算顺序与其 forward (post-norm) 一致。
        """
        for layer in self.layers[:-1]:
            x = layer(x)

        last = self.layers[-1]
        q = x[:, -1:, :]
        sa = last.self_attn(q, x, x, need_weights=False)[0]
        h = last.norm1(q + last.dropout1(sa))
        ff = last.linear2(last.dropout(last.activation(last.linear1(h))))
        h = last.norm2(h + last.dropout2(ff))
        return h[:, 0, :]


def icdc_group(in_ch, out_ch, pad_h, p, use_bn):
    """
    in_ch / out_ch : 输入 / 输出通道数
    pad_h          : 高度方向上下各补几行 0 (1 -> 高度 +2, 0 -> 不补)
    p              : Dropout 概率
    use_bn         : 是否在卷积后加 BatchNorm (论文未写, 原代码有, 默认保留)

    卷积核 2x4, 只在宽度(时间)方向扩张, dilation=(1,3):
        有效宽度 = 3*(4-1)+1 = 10, 即 2x4 的核感受野扩大为 2x10 (论文贡献 1)。
    宽度方向共需补 10-1=9 个 0 才能保持长度 L 不变, 左补 4、右补 5。
    高度方向: 核高 2, 不补则高度 H -> H-1; 上下各补 pad_h 行则 H -> H+2*pad_h-1。
    """
    layers = [
        nn.ZeroPad2d((4, 5, pad_h, pad_h)),
        nn.Conv2d(in_ch, out_ch, kernel_size=(2, 4), stride=1, dilation=(1, 3)),
    ]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers += [nn.ReLU(), nn.Dropout(p)]
    return nn.Sequential(*layers)


class ICCNN(nn.Module):
    """
    第 1 阶段 (两路各自提取, 对应 Fig.2 前两行):
        AP / IQ 各自:  ZeroPad(上下各补 1 行) -> 2x4 扩张卷积 -> 2x4 扩张卷积
        高度变化: 2 -> 4 (补零) -> 3 (第1次卷积) -> 2 (第2次卷积)
        得到 AP' = [A'; P'] 与 IQ' = [I'; Q'], 形状均为 [B, hidden_ch, 2, L]
        (第1次卷积时 2x4 核会同时覆盖 (0,A)、(A,P)、(P,0) 三种相邻行组合, 使 A 与 P、I 与 Q 在行方向上先融合)

    第 2 阶段 (信息交叉, 对应 Fig.2 第三行):
        把 AP' 与 IQ' 的行重新配对: [A'; I'] 与 [P'; Q'], 即振幅配同相、相位配正交,
        每对各自经过 1 次 2x4 扩张卷积 (高度 2 -> 1), 再在高度方向拼回 2 行,
        得到 [B, out_ch, 2, L], 展平 (通道x高度) 为 [B, 2*out_ch, L] = [B, 32, L]。
    """
    def __init__(self, hidden_ch=32, out_ch=16, p=0.3, use_bn=True):
        """
        hidden_ch: 第 1 阶段卷积的通道数 (论文未给出, 可调)
        out_ch   : 第 2 阶段卷积的输出通道数, 最终特征维度 = 2 * out_ch (= 32 时对应 Table 1)
        p        : 卷积组内 Dropout 概率
        use_bn   : 是否使用 BatchNorm
        """
        super(ICCNN, self).__init__()
        self.ap1 = icdc_group(1, hidden_ch, 1, p, use_bn)
        self.ap2 = icdc_group(hidden_ch, hidden_ch, 0, p, use_bn)
        self.iq1 = icdc_group(1, hidden_ch, 1, p, use_bn)
        self.iq2 = icdc_group(hidden_ch, hidden_ch, 0, p, use_bn)
        self.cross_ai = icdc_group(hidden_ch, out_ch, 0, p, use_bn)
        self.cross_pq = icdc_group(hidden_ch, out_ch, 0, p, use_bn)

    def forward(self, iq, ap):
        ap = self.ap2(self.ap1(ap))
        iq = self.iq2(self.iq1(iq))

        ai = torch.stack([ap[:, :, 0, :], iq[:, :, 0, :]], dim=2)
        pq = torch.stack([ap[:, :, 1, :], iq[:, :, 1, :]], dim=2)
        ai = self.cross_ai(ai)
        pq = self.cross_pq(pq)

        out = torch.cat([ai, pq], dim=2)
        return out.reshape(out.size(0), out.size(1) * out.size(2), out.size(3))


class ICAMC(nn.Module):
    def __init__(self, num_classes=11, hidden_ch=32, cnn_out=32, cnn_dropout=0.3, use_bn=True,
                 lstm_hidden=112, rnn_layers=2,
                 nhead=8, ffn_dim=100, enc_layers=1, enc_dropout=0.3,
                 fc_hidden=64, fc_dropout=0.3):
        """
        num_classes: 类别数, RML2016 为 11, RML2018 为 24 (或子集)
        hidden_ch  : IC-CNN 第 1 阶段通道数
        cnn_out    : IC-CNN 输出特征维度 (论文 Table 1: 32, 必须为偶数: 振幅/相位两路各 cnn_out/2 个通道)
        cnn_dropout: IC-CNN 卷积组内 Dropout 概率 (论文全局 dropout 为 0.5, 此处默认与原代码的 0.3 保持一致)
        use_bn     : IC-CNN 是否使用 BatchNorm
        lstm_hidden: BiLSTM 每个方向的隐藏单元数 (论文 Table 1: 112, 双向输出 2*112 = 224)
        rnn_layers : BiLSTM 层数 (论文 Fig.3 为 2 层)
        nhead      : Transformer 注意力头数 (论文 Table 1: 8)
        ffn_dim    : Transformer 前馈层隐藏维度 (论文 Fig.4: 100)
        enc_layers : Transformer 编码器层数 (论文 Fig.4: 1)
        enc_dropout: Transformer 内 Dropout 概率
        fc_hidden  : 最终分类器 "两层全连接" 的隐藏维度
        fc_dropout : 分类器 Dropout 概率

        Transformer 的 d_model = cnn_out + 2 * lstm_hidden (默认 32 + 224 = 256), 必须能被 nhead 整除。
        """
        super(ICAMC, self).__init__()
        d_model = cnn_out + 2 * lstm_hidden
        assert cnn_out % 2 == 0, 'cnn_out 必须为偶数'
        assert d_model % nhead == 0, 'd_model={} 必须能被 nhead={} 整除'.format(d_model, nhead)

        self.ic_cnn = ICCNN(hidden_ch=hidden_ch, out_ch=cnn_out // 2, p=cnn_dropout, use_bn=use_bn)

        self.lstm = nn.LSTM(
            input_size=2,
            hidden_size=lstm_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True
        )

        self.transformer_classifier = TransformerClassifier(d_model, nhead, ffn_dim, enc_dropout, enc_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, fc_hidden),
            nn.Dropout(fc_dropout),
            nn.ReLU(),
            nn.Linear(fc_hidden, num_classes)
        )

        self.aux_cnn = nn.Linear(cnn_out, num_classes)
        self.aux_rnn = nn.Linear(2 * lstm_hidden, num_classes)

    @staticmethod
    def iq_to_ap(x):
        """
        x: [B,1,2,L], 第 0 行为 I, 第 1 行为 Q
        返回 [B,1,2,L], 第 0 行为幅度 A = sqrt(I^2+Q^2), 第 1 行为相位 P = atan2(Q, I)
        注: 论文式 (4) 写作 arctan(I/Q), 这里采用标准的 atan2(Q, I), 取值范围 (-pi, pi], 且分母为 0 时不会出错。
        """
        i = x[:, :, 0, :]
        q = x[:, :, 1, :]
        a = torch.sqrt(i * i + q * q)
        p = torch.atan2(q, i)
        return torch.stack([a, p], dim=2)

    def forward(self, x, aux=False):
        """
        aux=False (默认, 推理/测试): 返回 logits [B,num_classes]
        aux=True  (训练):            返回 (logits, cnn_logits, rnn_logits), 用于计算式 (18) 的三路损失
        """
        ap = self.iq_to_ap(x)

        cnn_out = self.ic_cnn(x, ap).permute(0, 2, 1)

        rnn_in = x.flatten(1, 2)
        rnn_in = rnn_in.permute(0, 2, 1)
        rnn_out, _ = self.lstm(rnn_in)

        fused = torch.cat([cnn_out, rnn_out], dim=2)
        z = self.transformer_classifier(fused)
        logits = self.classifier(z)

        if not aux:
            return logits
        return logits, self.aux_cnn(cnn_out.mean(dim=1)), self.aux_rnn(rnn_out.mean(dim=1))



def ic_amc_loss(outputs, target, criterion, alpha=0.5):
    """
    outputs  : model(x, aux=True) 的返回值 (logits, cnn_logits, rnn_logits)
    target   : 标签 (与 criterion 匹配, 本工程为 one-hot 概率形式)
    criterion: 交叉熵损失 (softmax 在其内部)
    alpha    : 支路损失权重, 论文验证集上取 0.5; alpha=0 等价于消融实验中 "只用 L_combine"
    返回 (总损失, L_combine), 后者仅用于日志, 便于不同 alpha 之间比较。
    """
    logits, cnn_logits, rnn_logits = outputs
    l_combine = criterion(logits, target)
    l_cnn = criterion(cnn_logits, target)
    l_rnn = criterion(rnn_logits, target)
    return alpha * (l_cnn + l_rnn) + l_combine, l_combine.detach()


def count_params(model, inference=True):
    """
    inference=True : 推理时真正用到的参数量 (扣除只在训练时使用的 aux_* 辅助分类头) -> 论文里应报告这个数
    inference=False: 模型全部参数 (含训练用辅助头)
    直接遍历 model.parameters(), 不会像 thop 那样漏掉 nn.MultiheadAttention 里的 in_proj 权重。
    """
    return sum(p.numel() for n, p in model.named_parameters()
               if not (inference and n.startswith('aux_')))


def count_macs(model, sample):
    """
    单个样本一次前向的乘加次数 (MACs, 论文里常称 FLOPs 的那个数, 即 thop 的口径), 只统计矩阵乘类算子:
    卷积 / 全连接 / 注意力 (FlopCounterMode, 它给出的是 2*MACs) + LSTM (FlopCounterMode 不统计, 这里解析计算)。
    BatchNorm / 激活 / LayerNorm / 逐元素运算不计入。
    sample: [1,1,2,L] 的输入张量。
    """
    from torch.utils.flop_counter import FlopCounterMode
    m = copy.deepcopy(model).cpu().train()
    x = sample[:1].detach().cpu().float()
    with FlopCounterMode(display=False) as fc:
        m(x)
    macs = fc.get_total_flops() / 2
    L = x.size(-1)
    H = m.lstm.hidden_size
    for layer in range(m.lstm.num_layers):
        in_sz = m.lstm.input_size if layer == 0 else 2 * H
        macs += 2 * L * 4 * H * (in_sz + H)
    return macs


def model_cost(model, sample):
    """返回 dict: 推理参数量 / 总参数量 / 各模块参数量 / MACs, train.py 开始训练前会打印"""
    parts = {name: sum(p.numel() for p in mod.parameters()) for name, mod in model.named_children()}
    return {
        'params_inference': count_params(model, inference=True),
        'params_total': count_params(model, inference=False),
        'parts': parts,
        'macs': count_macs(model, sample),
    }


if __name__ == "__main__":
    for L, K in [(128, 11), (1024, 24)]:
        x = torch.randn(4, 1, 2, L)
        model = ICAMC(num_classes=K)
        ap = model.iq_to_ap(x)
        feat = model.ic_cnn(x, ap)
        assert feat.shape == (4, 32, L), feat.shape
        out = model(x)
        assert out.shape == (4, K), out.shape
        model.train()
        o = model(x, aux=True)
        assert [t.shape for t in o] == [(4, K)] * 3
        target = torch.nn.functional.one_hot(torch.randint(0, K, (4,)), K).float()
        loss, _ = ic_amc_loss(o, target, nn.CrossEntropyLoss(), 0.5)
        loss.backward()
        dead = [n for n, p in model.named_parameters() if p.grad is None]
        assert not dead, '存在不参与计算的参数: {}'.format(dead)
        c = model_cost(model, x)
        print('L={:4d} K={:2d}  参数量(推理) {:,}  参数量(含训练辅助头) {:,}  MACs {:.3f}M'.format(
            L, K, c['params_inference'], c['params_total'], c['macs'] / 1e6))
        print('        分模块:', {k: '{:,}'.format(v) for k, v in c['parts'].items()})
