"""变压器油温长序列预测：Informer(精简版) 与 LSTM 对比 —— ETTh1 课堂演示（2026-11-30）

数据：ETDataset 的 ETT-small/ETTh1.csv（2016-07~2018-06，每小时 1 点，目标列 OT=油温）。
  数据许可 CC BY-ND 4.0，本仓库不附带 csv，脚本运行时从 GitHub 下载到本目录（或手动放置）。
设定：单变量（只用 OT 自身历史，对应论文中的 "S" 设定），输入过去 96 h → 预测未来 24 h / 96 h。
划分沿用 Informer 代码库对 ETTh 的做法：前 12 个月训练、4 个月验证、4 个月测试；
  用训练段均值/标准差做标准化，MSE/MAE 在标准化尺度上报告（与论文表格同口径），另给 °C 尺度 MAE。
对比模型：
  persist      最后一个观测值一直延续（持续性基线）
  snaive24     重复前 24 h（日周期朴素基线）
  linear       一层线性 96→H（最小二乘闭式解，类似 LTSF-Linear 的思路）
  lstm         2 层 LSTM 编码 + 线性头直接多步输出
  informer     精简版 Informer：ProbSparse 自注意力 + 蒸馏层(Conv+ELU+MaxPool) + 生成式解码器(48 点引导 + H 个占位)
  informer-full 同上，但编码器换成普通全注意力（看 ProbSparse 是否损失精度/省时间）
依赖：numpy、torch（CPU 即可）。所有数字只用于课堂讲清概念，不代表论文原版模型的性能。
"""
import math, os, sys, time, urllib.request
import numpy as np
import torch
import torch.nn as nn

URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "ETTh1.csv")
SEQ, LABEL = 96, 48
HORIZONS = [24, 96]
SEEDS = [0, 1, 2]
EPOCHS, BATCH, LR, PATIENCE = 8, 64, 1e-3, 3
torch.set_num_threads(min(8, os.cpu_count() or 1))


def load_ot():
    if not os.path.exists(CSV):
        print("下载", URL)
        urllib.request.urlretrieve(URL, CSV)
    ot = np.loadtxt(CSV, delimiter=",", skiprows=1, usecols=7, dtype=np.float64)
    m = 30 * 24
    b1 = [0, 12 * m - SEQ, 16 * m - SEQ]          # 与 Informer data_loader 的 border1s 相同
    b2 = [12 * m, 16 * m, 20 * m]
    mu, sd = ot[:12 * m].mean(), ot[:12 * m].std()
    z = (ot - mu) / sd
    return ot, z, mu, sd, [(z[a:b]) for a, b in zip(b1, b2)]


def windows(seg, H):
    n = len(seg) - SEQ - H + 1
    idx = np.arange(n)[:, None]
    X = seg[idx + np.arange(SEQ)]
    Y = seg[idx + SEQ + np.arange(H)]
    return X.astype(np.float32), Y.astype(np.float32)


# ---------------- 模型 ----------------
class LSTMNet(nn.Module):
    def __init__(self, H, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(1, hid, num_layers=2, batch_first=True, dropout=0.05)
        self.head = nn.Linear(hid, H)

    def forward(self, x):
        h, _ = self.lstm(x.unsqueeze(-1))
        return self.head(h[:, -1])


class ProbAttention(nn.Module):
    """ProbSparse：随机采样 U_part 个 key 估计每个 query 的"稀疏度" M=max-mean，
    只给 top-u 个"活跃" query 做完整注意力，其余 query 输出 V 的均值。u = c·ln(L)。"""
    def __init__(self, factor=5, full=False):
        super().__init__()
        self.factor, self.full = factor, full

    def forward(self, q, k, v):            # (B, h, L, d)
        B, h, L, d = q.shape
        scale = 1.0 / math.sqrt(d)
        if self.full or L <= 8:
            a = torch.softmax(q @ k.transpose(-2, -1) * scale, -1)
            return a @ v
        u = min(L, int(self.factor * math.ceil(math.log(L))))
        samp = torch.randint(L, (L, u), device=q.device)
        k_s = k[:, :, samp, :]                                   # (B,h,L,u,d)
        qk_s = (q.unsqueeze(-2) @ k_s.transpose(-2, -1)).squeeze(-2)
        M = qk_s.max(-1)[0] - qk_s.sum(-1) / L
        top = M.topk(u, sorted=False)[1]                          # (B,h,u)
        out = v.mean(-2, keepdim=True).expand(B, h, L, d).clone()
        q_red = torch.gather(q, 2, top.unsqueeze(-1).expand(-1, -1, -1, d))
        a = torch.softmax(q_red @ k.transpose(-2, -1) * scale, -1)
        out.scatter_(2, top.unsqueeze(-1).expand(-1, -1, -1, d), a @ v)
        return out


class MHA(nn.Module):
    def __init__(self, dm, nh, attn=None, causal=False):
        super().__init__()
        self.nh, self.causal = nh, causal
        self.q, self.k, self.v, self.o = (nn.Linear(dm, dm) for _ in range(4))
        self.attn = attn

    def forward(self, x, mem=None):
        mem = x if mem is None else mem
        B, L, D = x.shape
        S = mem.shape[1]
        sp = lambda t, n: t.view(B, n, self.nh, D // self.nh).transpose(1, 2)
        q, k, v = sp(self.q(x), L), sp(self.k(mem), S), sp(self.v(mem), S)
        if self.attn is not None:
            y = self.attn(q, k, v)
        else:
            s = q @ k.transpose(-2, -1) / math.sqrt(D // self.nh)
            if self.causal:
                s = s.masked_fill(torch.triu(torch.ones(L, S, dtype=torch.bool), 1), -1e9)
            y = torch.softmax(s, -1) @ v
        return self.o(y.transpose(1, 2).reshape(B, L, D))


class EncLayer(nn.Module):
    def __init__(self, dm, nh, full):
        super().__init__()
        self.att = MHA(dm, nh, ProbAttention(full=full))
        self.ff = nn.Sequential(nn.Linear(dm, 2 * dm), nn.GELU(), nn.Linear(2 * dm, dm))
        self.n1, self.n2, self.dp = nn.LayerNorm(dm), nn.LayerNorm(dm), nn.Dropout(0.05)

    def forward(self, x):
        x = self.n1(x + self.dp(self.att(x)))
        return self.n2(x + self.dp(self.ff(x)))


class Distil(nn.Module):                     # 蒸馏：Conv1d + BN + ELU + MaxPool(stride 2)，序列长度减半
    def __init__(self, dm):
        super().__init__()
        self.c = nn.Conv1d(dm, dm, 3, padding=1, padding_mode="circular")
        self.bn, self.act, self.pool = nn.BatchNorm1d(dm), nn.ELU(), nn.MaxPool1d(3, 2, 1)

    def forward(self, x):
        return self.pool(self.act(self.bn(self.c(x.transpose(1, 2))))).transpose(1, 2)


class DecLayer(nn.Module):
    def __init__(self, dm, nh):
        super().__init__()
        self.sa, self.ca = MHA(dm, nh, causal=True), MHA(dm, nh)
        self.ff = nn.Sequential(nn.Linear(dm, 2 * dm), nn.GELU(), nn.Linear(2 * dm, dm))
        self.n = nn.ModuleList(nn.LayerNorm(dm) for _ in range(3))

    def forward(self, x, mem):
        x = self.n[0](x + self.sa(x))
        x = self.n[1](x + self.ca(x, mem))
        return self.n[2](x + self.ff(x))


def pos_enc(L, dm):
    pe = torch.zeros(L, dm)
    pos = torch.arange(L).unsqueeze(1)
    div = torch.exp(torch.arange(0, dm, 2) * (-math.log(10000.0) / dm))
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class InformerLite(nn.Module):
    def __init__(self, H, dm=64, nh=4, full=False):
        super().__init__()
        self.H = H
        self.emb = nn.Conv1d(1, dm, 3, padding=1, padding_mode="circular")   # 值嵌入（论文同为 Conv1d）
        self.register_buffer("pe", pos_enc(SEQ + H, dm))
        self.enc = nn.ModuleList([EncLayer(dm, nh, full), EncLayer(dm, nh, full)])
        self.dist = Distil(dm)
        self.dec = DecLayer(dm, nh)
        self.out = nn.Linear(dm, 1)

    def embed(self, s):
        return self.emb(s.unsqueeze(1)).transpose(1, 2) + self.pe[: s.shape[1]]

    def forward(self, x):
        m = self.enc[0](self.embed(x))
        m = self.enc[1](self.dist(m))                          # 96 → 48
        dec_in = torch.cat([x[:, -LABEL:], torch.zeros(x.shape[0], self.H)], 1)   # 生成式解码：引导段 + 0 占位
        y = self.dec(self.embed(dec_in), m)
        return self.out(y[:, -self.H:]).squeeze(-1)           # 一次前向输出全部 H 步


# ---------------- 训练与评估 ----------------
def fit(model, Xtr, Ytr, Xva, Yva, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xtr, Ytr, Xva, Yva = map(torch.from_numpy, (Xtr, Ytr, Xva, Yva))
    best, best_state, bad, ep_done = 1e9, None, 0, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = nn.functional.mse_loss(model(Xtr[b]), Ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        for pg in opt.param_groups:
            pg["lr"] *= 0.5                                     # 与 Informer 代码默认的逐轮减半一致
        va = predict(model, Xva, as_np=False)
        v = nn.functional.mse_loss(va, Yva).item()
        ep_done = ep + 1
        if v < best:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return time.time() - t0, ep_done


@torch.no_grad()
def predict(model, X, as_np=True):
    model.eval()
    X = torch.as_tensor(X)
    out = torch.cat([model(X[i:i + 512]) for i in range(0, len(X), 512)])
    return out.numpy() if as_np else out


def metrics(P, Y, sd):
    e = P - Y
    return (e ** 2).mean(), np.abs(e).mean(), np.abs(e).mean() * sd


def main():
    t_all = time.time()
    ot, z, mu, sd, (tr, va, te) = load_ot()
    print(f"ETTh1: {len(ot)} 点（小时），OT 范围 {ot.min():.2f}~{ot.max():.2f} °C；"
          f"训练段均值 {mu:.2f} °C、标准差 {sd:.2f} °C")
    print(f"切分：训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}（验证、测试段各含前置 {SEQ} 点作输入）")
    rows = {}
    for H in HORIZONS:
        Xtr, Ytr = windows(tr, H); Xva, Yva = windows(va, H); Xte, Yte = windows(te, H)
        print(f"\n=== 96 → {H}：训练样本 {len(Xtr)}，测试样本 {len(Xte)} ===")
        res = {}
        res["persist"] = [metrics(np.repeat(Xte[:, -1:], H, 1), Yte, sd)]
        rep = np.tile(Xte[:, -24:], (1, math.ceil(H / 24)))[:, :H]
        res["snaive24"] = [metrics(rep, Yte, sd)]
        A = np.c_[Xtr, np.ones(len(Xtr))]
        W = np.linalg.lstsq(A, Ytr, rcond=None)[0]
        res["linear"] = [metrics(np.c_[Xte, np.ones(len(Xte))] @ W, Yte, sd)]
        times, params = {}, {}
        for name, mk in [("lstm", lambda: LSTMNet(H)),
                         ("informer", lambda: InformerLite(H)),
                         ("informer-full", lambda: InformerLite(H, full=True))]:
            res[name], times[name] = [], []
            for s in SEEDS:
                torch.manual_seed(s); np.random.seed(s)
                m = mk()
                params[name] = sum(p.numel() for p in m.parameters())
                dt, ep = fit(m, Xtr, Ytr, Xva, Yva, s)
                torch.manual_seed(1000 + s)
                r = metrics(predict(m, Xte), Yte, sd)
                res[name].append(r); times[name].append(dt)
                print(f"  {name:13s} seed={s} 轮数={ep} 训练 {dt:5.1f}s  MSE={r[0]:.4f} MAE={r[1]:.4f} MAE={r[2]:.3f}°C")
        print(f"\n  {'模型':13s} {'参数量':>8s} {'MSE':>16s} {'MAE':>16s} {'MAE(°C)':>8s} {'训练耗时s':>9s}")
        for k, v in res.items():
            a = np.array(v)
            pstr = f"{params[k]:8d}" if k in params else ("%8d" % (SEQ * H + H) if k == "linear" else "%8s" % "—")
            tstr = f"{np.mean(times[k]):9.1f}" if k in times else "%9s" % "—"
            sdstr = (lambda j: f"{a[:, j].mean():.4f}±{a[:, j].std():.4f}") if len(a) > 1 else (lambda j: f"{a[0, j]:.4f}       ")
            print(f"  {k:13s} {pstr} {sdstr(0):>16s} {sdstr(1):>16s} {a[:, 2].mean():8.3f} {tstr}")
        rows[H] = res
    print(f"\n总耗时 {time.time() - t_all:.0f} s；torch {torch.__version__}，CPU 线程 {torch.get_num_threads()}")


if __name__ == "__main__":
    main()
