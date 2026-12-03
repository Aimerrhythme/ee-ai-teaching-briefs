"""光伏出力日前概率预测演示：线性分位数回归 vs 梯度提升分位数回归 vs 基线。

全部数据在脚本内合成（不下载任何文件）。依赖：numpy、scikit-learn (>=1.1)。
运行：python pv_quantile_demo.py
"""
import time
import numpy as np
from sklearn.linear_model import QuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

RNG = np.random.default_rng(20261203)
CAP = 10.0                      # 电站装机 10 MW（交流侧限幅）
TAUS = np.round(np.arange(0.1, 0.91, 0.1), 2)
LAT = np.deg2rad(25.0)

# ---------------- 1. 合成数据（3 年逐时）----------------
n_days = 3 * 365
doy = np.arange(n_days) % 365 + 1
hours = np.arange(24) + 0.5
D, H = np.meshgrid(doy, hours, indexing="ij")            # (天, 时)
decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + D) / 365)
ha = np.deg2rad(15 * (H - 12))
sin_el = np.sin(LAT) * np.sin(decl) + np.cos(LAT) * np.cos(decl) * np.cos(ha)
sin_el = np.clip(sin_el, 0, None)
ghi_clear = 1000 * sin_el ** 1.15                         # 简化晴空辐照 W/m2

# 日尺度云量：AR(1)，夏季（雨季）偏多云
season = 0.45 + 0.15 * np.sin(2 * np.pi * (D[:, 0] - 100) / 365)
z = np.zeros(n_days)
for d in range(1, n_days):
    z[d] = 0.7 * z[d - 1] + RNG.normal(0, 0.7)
cloud_day = np.clip(season + 0.25 * z, 0, 1)
# 小时扰动（午后对流更强）
afternoon = 1 + 0.6 * np.exp(-((H - 15) / 2.5) ** 2)
cloud = np.clip(cloud_day[:, None] + afternoon * RNG.normal(0, 0.12, H.shape), 0, 1)
kt = 1 - 0.75 * cloud ** 1.6                              # 晴空指数
# 碎云造成的随机闪变：云量中等时最大（异方差的来源）
flicker = RNG.normal(0, 1, H.shape) * 0.35 * cloud * (1 - cloud)
kt = np.clip(kt + flicker, 0.05, 1.05)
ghi = ghi_clear * kt
temp_cell = 20 + 8 * np.sin(2 * np.pi * (D - 110) / 365) + 0.03 * ghi
eff = 1 - 0.004 * (temp_cell - 25)
power = np.clip(CAP * 1.15 * ghi / 1000 * eff, 0, CAP)    # DC/AC 比 1.15，逆变器限幅
csp = np.clip(CAP * 1.15 * ghi_clear / 1000, 0, CAP)      # "晴空出力"（物理上限参考）

# 日前 NWP 云量预报：真实云量 + 日级偏差 + 小时噪声（预报有误差）
cloud_fc = np.clip(cloud_day[:, None] + RNG.normal(0, 0.15, (n_days, 1))
                   + RNG.normal(0, 0.08, H.shape), 0, 1)

# ---------------- 2. 构造样本（日前：预测 d 日各小时，可用 d-1 日实测）----------------
day_idx = np.repeat(np.arange(1, n_days), 24)
hr = np.tile(np.arange(24), n_days - 1)
y = power[1:].ravel()
persist = power[:-1].ravel()                              # 昨日同时刻实测
X_all = {
    "csp": csp[1:].ravel(),
    "cloud_fc": cloud_fc[1:].ravel(),
    "persist": persist,
    "hour": hr.astype(float),
    "doy_s": np.sin(2 * np.pi * doy[1:].repeat(24) / 365),
    "doy_c": np.cos(2 * np.pi * doy[1:].repeat(24) / 365),
}
day_mask = X_all["csp"] > 0.05                            # 只评估白天（夜间出力恒为 0）
train = (day_idx < 730) & day_mask
test = (day_idx >= 730) & day_mask
month = ((doy[1:].repeat(24) - 1) // 31).clip(0, 11)
print(f"合成数据：{n_days} 天逐时，装机 {CAP:.0f} MW；训练 前 2 年 白天样本 {train.sum()} 个，测试 第 3 年 白天样本 {test.sum()} 个")
print(f"测试集白天平均出力 {y[test].mean():.2f} MW（容量因子 {y[test].mean()/CAP:.1%}），分位点 τ = {', '.join(map(str, TAUS))}\n")


def pinball(y_true, q, tau):
    d = y_true - q
    return np.mean(np.maximum(tau * d, (tau - 1) * d))


preds = {}
times = {}

# (a) 气候学：训练集按（月, 时）取经验分位数
t0 = time.time()
Q = np.zeros((test.sum(), len(TAUS)))
mt, ht = month[test], hr[test]
for i, (m, h) in enumerate(zip(mt, ht)):
    sel = train & (month == m) & (hr == h)
    if sel.sum() < 10:
        sel = train & (hr == h)
    Q[i] = np.quantile(y[sel], TAUS)
preds["气候学(月×时分位)"] = Q
times["气候学(月×时分位)"] = time.time() - t0

# (b) 持续性 + 经验误差分位：昨日同时刻 + 训练集该时刻残差分位
t0 = time.time()
res = y - persist
Q = np.zeros((test.sum(), len(TAUS)))
for h in np.unique(ht):
    qs = np.quantile(res[train & (hr == h)], TAUS)
    rows = ht == h
    Q[rows] = persist[test][rows, None] + qs[None, :]
preds["持续性 + 误差分位"] = np.clip(Q, 0, CAP)
times["持续性 + 误差分位"] = time.time() - t0

# (c) 线性分位数回归（特征含物理交互项）
def lin_feats(mask):
    c, f, p = X_all["csp"][mask], X_all["cloud_fc"][mask], X_all["persist"][mask]
    return np.column_stack([c, c * f, c * f ** 2, p])

t0 = time.time()
Xtr, Xte = lin_feats(train), lin_feats(test)
Q = np.column_stack([QuantileRegressor(quantile=t, alpha=0.0, solver="highs").fit(Xtr, y[train]).predict(Xte)
                     for t in TAUS])
preds["线性分位数回归"] = np.clip(Q, 0, CAP)
times["线性分位数回归"] = time.time() - t0

# (d) 梯度提升分位数回归（每个 τ 一个模型）
t0 = time.time()
cols = ["csp", "cloud_fc", "persist", "hour", "doy_s", "doy_c"]
Xtr = np.column_stack([X_all[c][train] for c in cols])
Xte = np.column_stack([X_all[c][test] for c in cols])
Q = np.column_stack([HistGradientBoostingRegressor(loss="quantile", quantile=t, max_iter=300,
                                                   learning_rate=0.05, max_leaf_nodes=15,
                                                   random_state=0).fit(Xtr, y[train]).predict(Xte)
                     for t in TAUS])
preds["梯度提升分位数回归"] = np.clip(Q, 0, CAP)
times["梯度提升分位数回归"] = time.time() - t0
# (e) 分位交叉的简单修正：对每个样本的 9 个分位预测排序（rearrangement）
preds["梯度提升+排序修正"] = np.sort(preds["梯度提升分位数回归"], axis=1)
times["梯度提升+排序修正"] = times["梯度提升分位数回归"]

# ---------------- 3. 评估 ----------------
yt = y[test]
i10, i50, i90 = 0, 4, 8
print("各分位 Pinball Loss（MW，越小越好）")
print("模型".ljust(22) + "".join(f"τ={t:<5}" for t in TAUS) + " 平均")
for name, Q in preds.items():
    pl = [pinball(yt, Q[:, k], t) for k, t in enumerate(TAUS)]
    print(name.ljust(22 - sum(1 for ch in name if ord(ch) > 127)) + "".join(f"{v:<7.3f}" for v in pl) + f" {np.mean(pl):.3f}")

print("\n汇总（测试集白天）")
print(f"{'模型':<16}平均pinball  相对气候学  中位数MAE  80%区间覆盖率  平均宽度(MW)  分位交叉率  用时(s)")
base = None
summary = {}
for name, Q in preds.items():
    mpl = np.mean([pinball(yt, Q[:, k], t) for k, t in enumerate(TAUS)])
    base = base or mpl
    cov = np.mean((yt >= Q[:, i10]) & (yt <= Q[:, i90]))
    width = np.mean(Q[:, i90] - Q[:, i10])
    mae = np.mean(np.abs(yt - Q[:, i50]))
    cross = np.mean(np.any(np.diff(Q, axis=1) < -1e-9, axis=1))
    summary[name] = (mpl, cov, width)
    print(f"{name:<16}{mpl:9.3f}  {1 - mpl / base:+9.1%}  {mae:9.3f}  {cov:12.1%}  {width:11.2f}  {cross:9.1%}  {times[name]:6.1f}")

print("\n可靠性（实测落在 τ 分位以下的比例，理想值 = τ）")
print("模型".ljust(22) + "".join(f"τ={t:<5}" for t in TAUS))
for name, Q in preds.items():
    print(name.ljust(22 - sum(1 for ch in name if ord(ch) > 127)) + "".join(f"{np.mean(yt <= Q[:, k]):<7.2f}" for k in range(len(TAUS))))

print("\n分天气条件的 80% 区间覆盖率 / 平均宽度（按日前云量预报分组）")
cf = X_all["cloud_fc"][test]
groups = {"预报晴 (云量<0.3)": cf < 0.3, "预报多云 (0.3–0.6)": (cf >= 0.3) & (cf < 0.6), "预报阴 (≥0.6)": cf >= 0.6}
print("模型".ljust(22) + "".join(f"{g}".ljust(24 - sum(1 for ch in g if ord(ch) > 127)) for g in groups))
for name, Q in preds.items():
    row = ""
    for g, m in groups.items():
        cov = np.mean((yt[m] >= Q[m, i10]) & (yt[m] <= Q[m, i90]))
        w = np.mean(Q[m, i90] - Q[m, i10])
        row += f"{cov:6.1%} / {w:5.2f} MW".ljust(24)
    print(name.ljust(22 - sum(1 for ch in name if ord(ch) > 127)) + row)
print("各组样本数：" + "，".join(f"{g} {m.sum()}" for g, m in groups.items()))
