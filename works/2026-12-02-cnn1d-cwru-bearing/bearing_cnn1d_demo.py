# -*- coding: utf-8 -*-
"""
轴承故障分类课堂演示：包络谱手工特征 + 随机森林  vs  原始波形 1D-CNN
三种数据划分协议：随机窗口划分（有泄漏）/ 按录音划分 / 跨负载划分

数据：全部在本脚本内合成（"CWRU 风格"：12 kHz 采样、驱动端 6205 轴承故障特征倍频、
0–3 hp 四档负载），不下载、不使用 CWRU 原始文件。
依赖：numpy + PyTorch（CPU 版即可）。随机森林为本文件内的 numpy 简易实现（无 sklearn）。
用法：python bearing_cnn1d_demo.py
"""
import time
import numpy as np
import torch
import torch.nn as nn

T0 = time.time()
FS = 12000                      # 采样率 Hz（与 CWRU 12k 数据一致）
DUR = 6.0                       # 每条"录音"时长 s
WIN, HOP = 2048, 1024           # 窗长 2048 点，50% 重叠
LOADS = {0: 1797, 1: 1772, 2: 1750, 3: 1730}   # 负载 hp -> 转速 rpm（合成取值，落在 CWRU 说明的 1797–1720 rpm 范围）
# CWRU 网站列出的驱动端 6205-2RS JEM SKF 缺陷频率（转频倍数）
K_IR, K_OR, K_CAGE, K_BALL = 5.4152, 3.5848, 0.39828, 4.7135
CLASSES = ["Normal", "IR", "Ball", "OR"]
N_REC = 4                       # 每个（类别, 负载）组合的录音条数

def synth_recording(cls, load, rng):
    """合成一条录音。每条录音有自己的结构共振频率、增益、故障严重度和一个窄带干扰音
    （模拟"录音指纹"：同一条录音切出的窗口共享这些特征）。"""
    n = int(FS * DUR)
    t = np.arange(n) / FS
    fr = LOADS[load] / 60.0 * (1 + rng.normal(0, 0.002))
    gain = rng.uniform(0.6, 1.6)
    x = np.zeros(n)
    # 转频及谐波（不平衡/不对中）
    for h, a in [(1, 0.35), (2, 0.15), (3, 0.06)]:
        x += a * rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * h * fr * t + rng.uniform(0, 2 * np.pi))
    # 录音专属窄带干扰音（电磁/其他设备），与故障无关
    f_tone = rng.uniform(300, 5500)
    x += rng.uniform(0.05, 0.25) * np.sin(2 * np.pi * f_tone * t)
    # 宽带背景噪声
    x += rng.normal(0, 0.20, n)
    if cls != "Normal":
        f_res = rng.uniform(2200, 4800)          # 激起的结构共振频率
        zeta = rng.uniform(0.03, 0.08)
        sev = rng.uniform(0.4, 1.0)             # 严重度（含弱故障）
        L = 400
        tt = np.arange(L) / FS
        kernel = np.exp(-zeta * 2 * np.pi * f_res * tt) * np.sin(2 * np.pi * f_res * tt)
        if cls == "IR":
            f_imp, amp0 = K_IR * fr, 1.5
        elif cls == "OR":
            f_imp, amp0 = K_OR * fr, 1.5
        else:
            f_imp, amp0 = K_BALL * fr, 1.0
        imp = np.zeros(n)
        tk = rng.uniform(0, 1 / f_imp)
        while tk < DUR:
            idx = int(tk * FS)
            if cls == "IR":     # 内圈缺陷随轴转动进出载荷区 -> 转频调制
                a = 0.6 + 0.4 * np.cos(2 * np.pi * fr * tk)
            elif cls == "Ball": # 滚动体缺陷随保持架转动 -> 保持架频率调制，且冲击不规则
                a = (0.5 + 0.5 * np.cos(2 * np.pi * K_CAGE * fr * tk)) * (rng.random() < 0.8)
            else:               # 外圈缺陷固定在载荷区 -> 幅值稳定
                a = 1.0
            imp[idx] += a * rng.uniform(0.8, 1.2)
            tk += (1 / f_imp) * (1 + rng.normal(0, 0.01))   # 1% 滑移抖动
        x += amp0 * sev * np.convolve(imp, kernel)[:n]
    return gain * x

def windows(x):
    k = (len(x) - WIN) // HOP + 1
    return np.stack([x[i * HOP:i * HOP + WIN] for i in range(k)])

# ---------------- 生成数据集 ----------------
rng = np.random.default_rng(2026)
Xw, y, rec_id, load_id = [], [], [], []
r = 0
for ci, c in enumerate(CLASSES):
    for ld in LOADS:
        for k in range(N_REC):
            w = windows(synth_recording(c, ld, rng))
            Xw.append(w); y += [ci] * len(w); rec_id += [r] * len(w); load_id += [ld] * len(w)
            r += 1
Xw = np.concatenate(Xw).astype(np.float32)
y, rec_id, load_id = map(np.array, (y, rec_id, load_id))
print(f"录音 {r} 条，窗口 {len(Xw)} 个（每条 {len(Xw)//r} 个），窗长 {WIN} 点 = {WIN/FS*1000:.1f} ms")

# ---------------- 包络谱特征 ----------------
def envelope_spectrum(w):
    """FFT 带通(1.5–5.8 kHz) -> 解析信号 -> 包络 -> 包络谱"""
    n = w.shape[-1]
    F = np.fft.fft(w - w.mean(-1, keepdims=True), axis=-1)
    f = np.fft.fftfreq(n, 1 / FS)
    H = np.zeros(n); H[(f > 1500) & (f < 5800)] = 2.0          # 只保留正频带并 ×2 => 解析信号
    env = np.abs(np.fft.ifft(F * H, axis=-1))
    E = np.abs(np.fft.rfft(env - env.mean(-1, keepdims=True), axis=-1))
    return E, np.fft.rfftfreq(n, 1 / FS)

def features(X, loads):
    E, fe = envelope_spectrum(X)
    df = fe[1] - fe[0]
    base = np.median(E[:, (fe > 10) & (fe < 600)], axis=1) + 1e-9
    feats = []
    for i in range(len(X)):
        fr = LOADS[int(loads[i])] / 60.0     # 假设转速已知（转速计/铭牌）
        row = []
        for k in (K_IR, K_OR, K_BALL):
            for h in (1, 2):
                b = int(round(h * k * fr / df))
                row.append(np.log(E[i, b - 2:b + 3].max() / base[i]))
        row.append(np.log(E[i, int(round(fr / df)) - 1:int(round(fr / df)) + 2].max() / base[i]))  # 包络谱转频
        feats.append(row)
    F = np.array(feats)
    xc = X - X.mean(1, keepdims=True)
    rms = np.sqrt((xc ** 2).mean(1))
    kurt = (xc ** 4).mean(1) / rms ** 4
    crest = np.abs(xc).max(1) / rms
    return np.column_stack([F, np.log(kurt), crest]).astype(np.float64)   # 不含 RMS 绝对值（增益因录音而异）
FEAT = features(Xw, load_id)
print(f"手工特征 {FEAT.shape[1]} 维：IR/OR/Ball 特征频率 1×、2× 包络谱峰值比 + 包络谱转频 + 峭度 + 峰值因子")

# ---------------- numpy 简易随机森林 ----------------
def gini_best_split(X, y, feats, n_cls, min_leaf):
    best = (None, None, 1e9)
    n = len(y)
    for j in feats:
        o = np.argsort(X[:, j]); xs = X[o, j]; ys = y[o]
        oh = np.eye(n_cls)[ys]
        cl = np.cumsum(oh, 0)[:-1]; cr = oh.sum(0) - cl
        nl = np.arange(1, n); nr = n - nl
        g = (nl * (1 - ((cl / nl[:, None]) ** 2).sum(1)) + nr * (1 - ((cr / nr[:, None]) ** 2).sum(1))) / n
        valid = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (nr >= min_leaf)
        if valid.any():
            g[~valid] = 1e9; i = int(np.argmin(g))
            if g[i] < best[2]:
                best = (j, (xs[i] + xs[i + 1]) / 2, g[i])
    return best

def build_tree(X, y, rng, n_cls, depth=0, max_depth=10, min_leaf=3, mtry=3):
    counts = np.bincount(y, minlength=n_cls)
    if depth >= max_depth or counts.max() == len(y) or len(y) < 2 * min_leaf:
        return counts / counts.sum()
    j, thr, _ = gini_best_split(X, y, rng.choice(X.shape[1], mtry, replace=False), n_cls, min_leaf)
    if j is None:
        return counts / counts.sum()
    m = X[:, j] <= thr
    return (j, thr, build_tree(X[m], y[m], rng, n_cls, depth + 1, max_depth, min_leaf, mtry),
            build_tree(X[~m], y[~m], rng, n_cls, depth + 1, max_depth, min_leaf, mtry))

def tree_predict(node, x):
    while isinstance(node, tuple):
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node

def rf_fit_predict(Xtr, ytr, Xte, n_trees=60, seed=0):
    rng = np.random.default_rng(seed)
    P = np.zeros((len(Xte), len(CLASSES)))
    for _ in range(n_trees):
        b = rng.integers(0, len(ytr), len(ytr))
        tr = build_tree(Xtr[b], ytr[b], rng, len(CLASSES))
        P += np.array([tree_predict(tr, x) for x in Xte])
    return P.argmax(1)

# ---------------- 1D-CNN（WDCNN 风格：首层宽卷积核） ----------------
class CNN1D(nn.Module):
    def __init__(self, n_cls=4):
        super().__init__()
        def blk(i, o, k, s=1, p=1):
            return [nn.Conv1d(i, o, k, s, p), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
        self.net = nn.Sequential(*blk(1, 16, 64, 8, 28), *blk(16, 32, 3), *blk(32, 64, 3), *blk(64, 64, 3),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, n_cls))
    def forward(self, x):
        return self.net(x)

def zscore(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)

def cnn_fit_predict(Xtr, ytr, Xte_list, seed, epochs=25):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CNN1D(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xt = torch.tensor(zscore(Xtr))[:, None]; yt = torch.tensor(ytr)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 64):
            b = perm[i:i + 64]
            opt.zero_grad(); loss = nn.functional.cross_entropy(m(Xt[b]), yt[b]); loss.backward(); opt.step()
    m.eval(); out = []
    with torch.no_grad():
        for Xte in Xte_list:
            out.append(m(torch.tensor(zscore(Xte))[:, None]).argmax(1).numpy())
    return out

def macro_acc(yt, yp):
    return np.mean([(yp[yt == c] == c).mean() for c in range(len(CLASSES))])

def recall_per_class(yt, yp):
    return [(yp[yt == c] == c).mean() for c in range(len(CLASSES))]

# ---------------- 三种划分协议 ----------------
rs = np.random.default_rng(7)
idx = rs.permutation(len(y)); cut = int(0.75 * len(y))
P_random = (idx[:cut], idx[cut:])
test_rec = np.array([r for r in range(r) if r % N_REC == 3])        # 每个(类别,负载)留 1 条录音做测试
m_te = np.isin(rec_id, test_rec)
P_record = (np.where(~m_te)[0], np.where(m_te)[0])
P_load = (np.where(load_id != 3)[0], np.where(load_id == 3)[0])     # 0/1/2 hp 训练 -> 3 hp 测试
PROTOCOLS = [("随机窗口划分(泄漏)", P_random), ("按录音划分", P_record), ("跨负载 0-2hp→3hp", P_load)]

def add_noise(X, snr_db, seed=11):
    g = np.random.default_rng(seed)
    p = (X ** 2).mean(1, keepdims=True)
    return (X + g.normal(0, 1, X.shape) * np.sqrt(p / 10 ** (snr_db / 10))).astype(np.float32)

SEEDS = [0, 1, 2]
results = {}
for name, (tr, te) in PROTOCOLS:
    # 泄漏检查：测试窗口所属录音是否也出现在训练集
    shared = len(set(rec_id[tr]) & set(rec_id[te]))
    t1 = time.time()
    yp_rf = rf_fit_predict(FEAT[tr], y[tr], FEAT[te], seed=0)
    rf_acc = macro_acc(y[te], yp_rf); rf_rec = recall_per_class(y[te], yp_rf)
    t_rf = time.time() - t1
    extra = []
    Xte_list = [Xw[te]]
    if name == "按录音划分":
        Xn = add_noise(Xw[te], 0)
        Xte_list.append(Xn)
        yp_rfn = rf_fit_predict(FEAT[tr], y[tr], features(Xn, load_id[te]), seed=0)
        extra.append(("RF 测试加噪 SNR 0 dB", macro_acc(y[te], yp_rfn)))
    accs, recs, accn = [], [], []
    t1 = time.time()
    for s in SEEDS:
        outs = cnn_fit_predict(Xw[tr], y[tr], Xte_list, s)
        accs.append(macro_acc(y[te], outs[0])); recs.append(recall_per_class(y[te], outs[0]))
        if len(outs) > 1:
            accn.append(macro_acc(y[te], outs[1]))
    t_cnn = (time.time() - t1) / len(SEEDS)
    print(f"\n[{name}] 训练窗口 {len(tr)} / 测试窗口 {len(te)}，训练与测试共享录音 {shared} 条")
    print(f"  包络谱+RF  macro-acc {rf_acc:.3f}  各类召回 " +
          " ".join(f"{c}:{v:.2f}" for c, v in zip(CLASSES, rf_rec)) + f"  (用时 {t_rf:.1f}s)")
    rm = np.mean(recs, 0)
    print(f"  1D-CNN     macro-acc {np.mean(accs):.3f}±{np.std(accs):.3f}  (种子: " +
          ", ".join(f"{a:.3f}" for a in accs) + ")  各类召回均值 " +
          " ".join(f"{c}:{v:.2f}" for c, v in zip(CLASSES, rm)) + f"  (每种子 {t_cnn:.1f}s)")
    for k, v in extra:
        print(f"  {k}: macro-acc {v:.3f}")
    if accn:
        print(f"  1D-CNN 测试加噪 SNR 0 dB: macro-acc {np.mean(accn):.3f}±{np.std(accn):.3f}")

# ---------------- 追加实验：训练录音多样性 ----------------
# 同一组测试录音（按录音划分的 16 条），训练录音从每组合 3 条增加到 12 条（另用独立随机数合成 9 条/组合）
rng2 = np.random.default_rng(99)
Xa, ya, la = [], [], []
for ci, c in enumerate(CLASSES):
    for ld in LOADS:
        for k in range(9):
            w = windows(synth_recording(c, ld, rng2))
            Xa.append(w); ya += [ci] * len(w); la += [ld] * len(w)
Xa = np.concatenate(Xa).astype(np.float32); ya = np.array(ya); la = np.array(la)
tr, te = P_record
Xtr_big = np.concatenate([Xw[tr], Xa]); ytr_big = np.concatenate([y[tr], ya])
Ftr_big = np.concatenate([FEAT[tr], features(Xa, la)])
yp_rf = rf_fit_predict(Ftr_big, ytr_big, FEAT[te], seed=0)
accs = [macro_acc(y[te], cnn_fit_predict(Xtr_big, ytr_big, [Xw[te]], s)[0]) for s in SEEDS]
print(f"\n[按录音划分 + 训练录音 ×4（每组合 12 条，共 {len(ytr_big)} 个训练窗口）] 测试集同上")
print(f"  包络谱+RF  macro-acc {macro_acc(y[te], yp_rf):.3f}")
print(f"  1D-CNN     macro-acc {np.mean(accs):.3f}±{np.std(accs):.3f}  (种子: " + ", ".join(f"{a:.3f}" for a in accs) + ")")

n_params = sum(p.numel() for p in CNN1D().parameters())
print(f"\n1D-CNN 参数量 {n_params}；手工特征 RF 60 棵树、max_depth 10、mtry 3")
print(f"torch {torch.__version__}, 线程 {torch.get_num_threads()}, 总用时 {time.time()-T0:.0f}s")
