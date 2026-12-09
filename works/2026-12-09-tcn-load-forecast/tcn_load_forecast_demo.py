# -*- coding: utf-8 -*-
"""
教辅演示：短期负荷预测 —— TCN（因果膨胀卷积）与 LSTM 对比（CPU，合成数据）
用法:  python tcn_load_forecast_demo.py
依赖:  torch, numpy
数据:  全部由本脚本按"日周期 + 周周期 + 温度 + 噪声"合成，单位 MW，不下载任何数据集。
任务:  用过去 168 h（一周）的负荷与温度，直接预测未来 24 h 负荷（24 个输出）。
"""
import time, math, platform
import numpy as np
import torch
import torch.nn as nn

SEED = 2026
torch.manual_seed(SEED); np.random.seed(SEED)
torch.set_num_threads(4)

# ---------------- 1. 合成小时级负荷 ----------------
DAYS = 91                       # 13 周
H = DAYS * 24
t = np.arange(H)
hour = t % 24; dow = (t // 24) % 7
rng = np.random.default_rng(SEED)
# 温度：季节缓变 + 日变化 + 随机天气过程（AR(1)）
w = np.zeros(H)
for k in range(1, H):
    w[k] = 0.98 * w[k-1] + rng.normal(0, 0.35)
temp = 24 + 6 * np.sin(2*np.pi*t/(24*120)) + 4 * np.sin(2*np.pi*(hour-9)/24) + w
# 负荷：基荷 + 早晚双峰 + 工作日/周末 + 空调（温度超过 26℃ 的部分）+ 噪声
daily = 120*np.exp(-0.5*((hour-10)/2.5)**2) + 160*np.exp(-0.5*((hour-19)/2.0)**2)
weekend = np.isin(dow, [5, 6])
load = 600 + daily * np.where(weekend, 0.75, 1.0) - 80*weekend \
       + 18*np.clip(temp-26, 0, None)**1.3 + rng.normal(0, 12, H)
print(f"python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__} | threads {torch.get_num_threads()}")
print(f"合成数据: {DAYS} 天 x 24 h = {H} 点, 负荷范围 [{load.min():.1f}, {load.max():.1f}] MW, 均值 {load.mean():.1f} MW; 温度 [{temp.min():.1f}, {temp.max():.1f}] ℃")

# ---------------- 2. 构造样本 ----------------
LOOK, HOR = 168, 24
TEST_DAYS = 14
split = H - TEST_DAYS*24                     # 测试段起点
mu, sd = load[:split].mean(), load[:split].std()      # 只用训练段统计量做标准化
tm, ts = temp[:split].mean(), temp[:split].std()
X_all = np.stack([(load-mu)/sd, (temp-tm)/ts,
                  np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)], axis=1).astype(np.float32)

def make(starts):
    X = np.stack([X_all[s-LOOK:s] for s in starts])            # (N, 168, 4)
    Y = np.stack([(load[s:s+HOR]-mu)/sd for s in starts]).astype(np.float32)
    return torch.tensor(X), torch.tensor(Y)

train_starts = np.arange(LOOK, split-HOR+1, 1)                  # 训练：逐小时滑窗
test_starts = np.arange(split, H-HOR+1, 24)                      # 测试：每天 0 点做一次日前预测
Xtr, Ytr = make(train_starts); Xte, Yte = make(test_starts)
print(f"训练样本 {len(Xtr)} 个, 测试样本 {len(Xte)} 个（最后 {TEST_DAYS} 天, 每天 0 点预测次日 24 h）")

# ---------------- 3. 模型 ----------------
class CausalConv(nn.Module):
    def __init__(s, cin, cout, k, d):
        super().__init__(); s.pad = (k-1)*d
        s.conv = nn.utils.parametrizations.weight_norm(nn.Conv1d(cin, cout, k, dilation=d))
    def forward(s, x):                       # 只在左侧补零 -> 输出 t 只看 <= t 的输入
        return s.conv(nn.functional.pad(x, (s.pad, 0)))

class TBlock(nn.Module):
    def __init__(s, cin, cout, k, d, drop=0.1):
        super().__init__()
        s.net = nn.Sequential(CausalConv(cin, cout, k, d), nn.ReLU(), nn.Dropout(drop),
                              CausalConv(cout, cout, k, d), nn.ReLU(), nn.Dropout(drop))
        s.down = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x): return torch.relu(s.net(x) + s.down(x))   # 残差连接

class TCN(nn.Module):
    def __init__(s, cin, ch=32, k=3, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        layers, c = [], cin
        for d in dilations: layers.append(TBlock(c, ch, k, d)); c = ch
        s.tcn = nn.Sequential(*layers); s.head = nn.Linear(ch, HOR)
        s.rf = 1 + 2*(k-1)*sum(dilations)                         # 感受野（每块两层卷积）
    def forward(s, x):                       # x: (N, L, C)
        h = s.tcn(x.transpose(1, 2))         # (N, ch, L)
        return s.head(h[:, :, -1])           # 用最后时刻的特征一次输出 24 h

class LSTMNet(nn.Module):
    def __init__(s, cin, hid=64):
        super().__init__(); s.lstm = nn.LSTM(cin, hid, batch_first=True); s.head = nn.Linear(hid, HOR)
    def forward(s, x):
        o, _ = s.lstm(x); return s.head(o[:, -1])

def nparams(m): return sum(p.numel() for p in m.parameters())

def train(m, epochs=25, bs=64, lr=2e-3, seed=SEED):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr); lossf = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i+bs]; opt.zero_grad()
            loss = lossf(m(Xtr[idx]), Ytr[idx]); loss.backward(); opt.step()
    return time.perf_counter() - t0

def evaluate(pred_mw):
    true = Yte.numpy()*sd + mu
    e = pred_mw - true
    return math.sqrt((e**2).mean()), np.abs(e).mean(), (np.abs(e)/true).mean()*100

def infer(m):
    m.eval()
    with torch.no_grad():
        m(Xte)  # 预热
        t0 = time.perf_counter()
        for _ in range(20): p = m(Xte)
        dt = (time.perf_counter()-t0)/20/len(Xte)*1000
    return p.numpy()*sd + mu, dt

rows = []
# 基线：昨日同时刻 / 上周同日同时刻
naive_day = np.stack([load[s-24:s] for s in test_starts]); rows.append(("朴素-昨日同时刻", *evaluate(naive_day), 0, "-", "-", "-"))
naive_wk = np.stack([load[s-168:s-168+24] for s in test_starts]); rows.append(("朴素-上周同时刻", *evaluate(naive_wk), 0, "-", "-", "-"))

SEEDS = (2026, 7)
builders = {
    "LSTM(h=64)": lambda: LSTMNet(4),
    "TCN 膨胀1-32(感受野253h)": lambda: TCN(4),
    "TCN 膨胀1-4(感受野29h)": lambda: TCN(4, dilations=(1, 2, 4)),
}
preds, per_seed = {}, []
for name, build in builders.items():
    res = []
    for sd_ in SEEDS:
        torch.manual_seed(sd_); m = build()
        tt = train(m, seed=sd_); p, dt = infer(m)
        if sd_ == SEEDS[0]: preds[name] = p
        r = evaluate(p); res.append((*r, tt, dt)); per_seed.append((name, sd_, *r))
    a = np.array(res)
    rows.append((name, *a[:, :3].mean(0), nparams(m), f"{a[:,3].mean():.1f}", f"{a[:,4].mean():.3f}", getattr(m, "rf", "-")))

print("\n=== 实验 1：次日 24 h 预测（测试 14 天，单位 MW）===")
print("（神经网络为 2 个随机种子 %s 的平均）" % (SEEDS,))
print("模型 | RMSE | MAE | MAPE% | 参数量 | 训练时间s(25轮) | 推理ms/样本 | 感受野h")
for r in rows:
    print(f"{r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} | {r[4]} | {r[5]} | {r[6]} | {r[7]}")

print("\n逐种子 MAPE%:")
for name, sd_, r1, r2, r3 in per_seed:
    print(f"  {name} seed={sd_}: RMSE {r1:.2f} MW, MAPE {r3:.2f}%")

# ---------------- 4. 因果性检查：输出对"未来"输入的梯度应为 0 ----------------
print("\n=== 实验 2：因果性检查（梯度法）===")
for causal in (True, False):
    torch.manual_seed(SEED)
    conv = nn.Conv1d(1, 1, 3, dilation=2, bias=False)
    x = torch.randn(1, 1, 20, requires_grad=True)
    y = conv(nn.functional.pad(x, (4, 0))) if causal else conv(nn.functional.pad(x, (2, 2)))
    y[0, 0, 10].backward()
    nz = torch.nonzero(x.grad[0, 0]).flatten().tolist()
    print(f"{'因果(左补零)' if causal else '居中补零(same)'}: 输出 t=10 依赖的输入下标 = {nz} -> {'无未来信息' if max(nz) <= 10 else '用到了未来!'}")

# ---------------- 5. 感受野随膨胀层数增长 ----------------
print("\n=== 实验 3：感受野 = 1 + 2(k-1)·Σd（k=3，每块两层卷积）===")
for L in range(1, 8):
    ds = [2**i for i in range(L)]
    print(f"块数 {L}: 膨胀 {ds[0]}..{ds[-1]}, 感受野 {1 + 2*2*sum(ds)} h")

# ---------------- 6. 测试段逐日误差（看周末/高温日）----------------
print("\n=== 实验 4：测试段逐日 MAPE%（LSTM / TCN 253h，seed=2026）===")
true = Yte.numpy()*sd + mu
for i, s in enumerate(test_starts):
    d = int(s//24); wk = "周末" if (d % 7) in (5, 6) else "工作日"
    tmax = temp[s:s+24].max()
    a = (np.abs(preds['LSTM(h=64)'][i]-true[i])/true[i]).mean()*100
    b = (np.abs(preds['TCN 膨胀1-32(感受野253h)'][i]-true[i])/true[i]).mean()*100
    print(f"第{d:2d}天 {wk} 最高温 {tmax:4.1f}℃ | LSTM {a:5.2f} | TCN {b:5.2f}")
