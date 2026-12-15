# -*- coding: utf-8 -*-
"""
光伏功率高斯过程回归（GPR）与置信区间：教学演示（数据全部由脚本合成，不下载任何外部数据）
场景：100 kW 光伏电站，日前数值天气预报（NWP）给出辐照度、气温预测 → 预测次日逐时功率 + 95% 区间
依赖：numpy, pandas, scikit-learn, scipy, matplotlib
运行：python gpr_pv_demo.py      （约 1–3 分钟，输出两张 PNG）
"""
import time, platform, warnings
import numpy as np, pandas as pd, scipy, sklearn, matplotlib
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 2026
rng = np.random.default_rng(SEED)
print(f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__}")

# ---------------- 1. 合成数据：太阳位置 → 晴空辐照 → 天气类型 → 实际辐照 / NWP 预测 → 功率 ----------------
CAP, AC_LIMIT, LAT = 100.0, 95.0, np.deg2rad(30.0)          # 直流 100 kW，逆变器交流上限 95 kW，北纬 30°
idx = pd.date_range("2026-03-01", "2026-05-29 23:00", freq="h")   # 90 天，当地太阳时
n = len(idx); doy = idx.day_of_year.values; hr = idx.hour.values + 0.5
decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
cosz = np.sin(LAT) * np.sin(decl) + np.cos(LAT) * np.cos(decl) * np.cos(np.deg2rad(15 * (hr - 12)))
cosz = np.clip(cosz, 0, None)
ghi_cs = np.where(cosz > 0.01, 1098 * cosz * np.exp(-0.057 / np.maximum(cosz, 0.01)), 0.0)  # Haurwitz 晴空模型

ndays = n // 24
REG = {0: ("clear", 0.88, 0.03), 1: ("partly", 0.60, 0.20), 2: ("overcast", 0.28, 0.07)}  # 名称, kt 均值, 逐时波动
P_TR = np.array([[0.6, 0.3, 0.1], [0.35, 0.4, 0.25], [0.2, 0.4, 0.4]])                   # 天气类型马尔可夫转移
reg = np.zeros(ndays, int)
for d in range(1, ndays):
    reg[d] = rng.choice(3, p=P_TR[reg[d-1]])
reg_h = np.repeat(reg, 24)
kt = np.zeros(n); ar = 0.0
for t in range(n):
    ar = 0.6 * ar + rng.normal(0, 1) * np.sqrt(1 - 0.36)
    kt[t] = REG[reg_h[t]][1] + REG[reg_h[t]][2] * ar
kt = np.clip(kt, 0.05, 1.0)
ghi = ghi_cs * kt
# NWP 日前预测：抓住"当天大致什么天气"，抓不住云的逐时起伏
kt_day = pd.Series(kt).groupby(np.arange(n) // 24).transform("mean").values
kt_f = np.clip(kt_day + np.repeat(rng.normal(0, 0.07, ndays), 24) + rng.normal(0, 0.03, n), 0.05, 1.0)
ghi_f = ghi_cs * kt_f
temp = 12 + 10 * (doy - 60) / 90 + 5 * np.sin(2 * np.pi * (hr - 9) / 24) + 3 * (kt_day - 0.6) + rng.normal(0, 0.8, n)
temp_f = temp + rng.normal(0, 1.2, n)
tcell = temp + ghi * (45 - 20) / 800                              # NOCT = 45 °C
p_dc = CAP * ghi / 1000 * (1 - 0.004 * (tcell - 25))
power = np.clip(0.96 * p_dc + rng.normal(0, 0.4, n) * (ghi > 0), 0, AC_LIMIT)
power[ghi_cs == 0] = 0.0

df = pd.DataFrame(dict(ts=idx, day=np.arange(n) // 24, reg=[REG[r][0] for r in reg_h],
                       ghi_cs=ghi_cs, ghi_f=ghi_f, temp_f=temp_f, ghi=ghi, power=power))
day = df[df.ghi_cs > 20].reset_index(drop=True)                 # 白天样本（夜间功率恒为 0，不必学）
TRAIN_DAYS = 60
tr, te = day[day.day < TRAIN_DAYS].reset_index(drop=True), day[day.day >= TRAIN_DAYS].reset_index(drop=True)
F = ["ghi_f", "ghi_cs", "temp_f"]
print(f"共 {ndays} 天，天气类型天数 clear/partly/overcast = {np.bincount(reg, minlength=3).tolist()}")
print(f"白天样本：训练 {len(tr)} 条（前 {TRAIN_DAYS} 天），测试 {len(te)} 条（后 {ndays-TRAIN_DAYS} 天）；功率 0~{power.max():.1f} kW，触顶 {AC_LIMIT} kW 的小时 {int((power>=AC_LIMIT-1e-9).sum())} 个")
print(f"NWP 辐照度预测误差（白天）：RMSE {np.sqrt(np.mean((day.ghi_f-day.ghi)**2)):.1f} W/m²，"
      + "，".join(f"{r} {np.sqrt(np.mean((g.ghi_f-g.ghi)**2)):.1f}" for r, g in day.groupby('reg')))

sx = StandardScaler().fit(tr[F])
Xtr, Xte = sx.transform(tr[F]), sx.transform(te[F]); ytr, yte = tr.power.values, te.power.values

def metrics(y, mu, sd, z=1.96):
    lo, hi = mu - z * sd, mu + z * sd
    zz = (y - mu) / sd
    crps = sd * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi))
    return dict(rmse=np.sqrt(np.mean((y - mu) ** 2)), mae=np.mean(np.abs(y - mu)),
                picp=np.mean((y >= lo) & (y <= hi)) * 100, pinaw=np.mean(hi - lo) / CAP * 100, crps=np.mean(crps))

def show(name, m, extra=""):
    print(f"{name:<34s} RMSE {m['rmse']:5.2f} kW | MAE {m['mae']:5.2f} | 95%PICP {m['picp']:5.1f}% | PINAW {m['pinaw']:5.1f}% | CRPS {m['crps']:5.2f}{extra}")

def noise_of(k):
    return k.k2.noise_level if isinstance(k.k2, WhiteKernel) else 0.0

# ---------------- 2. 结果 1：基线 vs 三种核 ----------------
print("\n[结果 1] 基线 vs GPR 三种核（测试期 30 天白天，95% 区间）")
lr = LinearRegression().fit(Xtr, ytr); res = ytr - lr.predict(Xtr)
show("基线：线性回归 + 常数宽度区间", metrics(yte, lr.predict(Xte), np.full(len(yte), res.std())))
kernels = {
    "GPR RBF(ARD)+White":      C(1.0) * RBF(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(0.1, (1e-5, 1e1)),
    "GPR Matern2.5(ARD)+White": C(1.0) * Matern(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e3), nu=2.5) + WhiteKernel(0.1, (1e-5, 1e1)),
    "GPR RQ(各向同性)+White":   C(1.0) * RationalQuadratic(length_scale=1.0, alpha=1.0) + WhiteKernel(0.1, (1e-5, 1e1)),
}
fitted = {}
for name, k in kernels.items():
    t0 = time.time()
    g = GPR(kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=SEED).fit(Xtr, ytr)
    dt = time.time() - t0
    mu, sd = g.predict(Xte, return_std=True)
    fitted[name] = (g, mu, sd)
    show(name, metrics(yte, mu, sd), f" | 拟合 {dt:4.1f} s | 对数边际似然 {g.log_marginal_likelihood_value_:8.1f}")
    print(f"   学到的核：{g.kernel_}")
gbest, mu, sd = fitted["GPR Matern2.5(ARD)+White"]
ls = gbest.kernel_.k1.k2.length_scale
print(f"   Matern ARD 长度尺度（标准化输入）：ghi_f {ls[0]:.2f} | ghi_cs {ls[1]:.2f} | temp_f {ls[2]:.2f}  （越大 = 该输入越不重要/越平滑）")
noise_sd = np.sqrt(noise_of(gbest.kernel_)) * gbest._y_train_std
lat_sd = np.sqrt(np.maximum(sd ** 2 - noise_sd ** 2, 0))
print(f"   预测标准差拆分：噪声项（偶然不确定性）{noise_sd:.2f} kW；模型项（认知不确定性）中位数 {np.median(lat_sd):.2f} kW，最大 {lat_sd.max():.2f} kW")
print(f"   区间宽度 2×1.96σ：最小 {2*1.96*sd.min():.1f} kW，中位数 {2*1.96*np.median(sd):.1f} kW，最大 {2*1.96*sd.max():.1f} kW")

# ---------------- 3. 结果 2：按天气类型看覆盖率（同方差噪声的局限）+ 两阶段误差模型 ----------------
print("\n[结果 2] 分天气类型的覆盖率：GPR 同方差噪声 vs 两阶段（第二个 GP 学误差大小） vs 分位数 GBM")
oof = np.zeros(len(tr)); days_tr = tr.day.values; folds = np.array_split(np.unique(days_tr), 5)
for fd in folds:
    m_ = np.isin(days_tr, fd)
    g_ = GPR(kernel=gbest.kernel_, normalize_y=True, optimizer=None).fit(Xtr[~m_], ytr[~m_])
    oof[m_] = g_.predict(Xtr[m_])
r2 = np.log((ytr - oof) ** 2 + 1e-2)
gvar = GPR(kernel=C(1.0) * Matern(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e3), nu=2.5) + WhiteKernel(1.0),
           normalize_y=True, n_restarts_optimizer=2, random_state=SEED).fit(Xtr, r2)
sig2_ale = np.exp(gvar.predict(Xte) + 1.27)                       # E[log χ²₁] ≈ -1.27 的偏差修正
sd2 = np.sqrt(lat_sd ** 2 + sig2_ale)
q = {a: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=300, max_depth=3, learning_rate=0.05,
                                  random_state=SEED).fit(Xtr, ytr).predict(Xte) for a in (0.025, 0.5, 0.975)}
show("GPR 同方差（结果 1 的 Matern）", metrics(yte, mu, sd))
show("两阶段：GPR 均值 + GP 误差方差", metrics(yte, mu, sd2))
qcov = np.mean((yte >= q[0.025]) & (yte <= q[0.975])) * 100
print(f"{'分位数 GBM（2.5%/50%/97.5%）':<34s} RMSE {np.sqrt(np.mean((yte-q[0.5])**2)):5.2f} kW | 95%PICP {qcov:5.1f}% | PINAW {np.mean(q[0.975]-q[0.025])/CAP*100:5.1f}%")
for r in ["clear", "partly", "overcast"]:
    m_ = (te.reg == r).values
    c1 = np.mean(np.abs(yte[m_] - mu[m_]) <= 1.96 * sd[m_]) * 100
    c2 = np.mean(np.abs(yte[m_] - mu[m_]) <= 1.96 * sd2[m_]) * 100
    c3 = np.mean((yte[m_] >= q[0.025][m_]) & (yte[m_] <= q[0.975][m_])) * 100
    print(f"   {r:<8s}（{m_.sum():3d} 条）覆盖率 同方差 {c1:5.1f}% / 两阶段 {c2:5.1f}% / 分位数GBM {c3:5.1f}%"
          f" ；平均宽度 {np.mean(2*1.96*sd[m_]):5.1f} / {np.mean(2*1.96*sd2[m_]):5.1f} / {np.mean(q[0.975][m_]-q[0.025][m_]):5.1f} kW")
print("   名义置信水平 vs 实际覆盖率（可靠性）：")
for lvl in (0.5, 0.8, 0.9, 0.95):
    z = norm.ppf(0.5 + lvl / 2)
    print(f"     {int(lvl*100):3d}%：同方差 {np.mean(np.abs(yte-mu)<=z*sd)*100:5.1f}% | 两阶段 {np.mean(np.abs(yte-mu)<=z*sd2)*100:5.1f}%")

# ---------------- 4. 结果 3：训练样本量与认知不确定性 ----------------
print("\n[结果 3] 训练样本量：前 N 条白天样本（按时间顺序），固定核结构重新优化")
for N in (30, 100, 300, len(tr)):
    t0 = time.time()
    g = GPR(kernel=kernels["GPR Matern2.5(ARD)+White"], normalize_y=True, n_restarts_optimizer=2, random_state=SEED).fit(Xtr[:N], ytr[:N])
    dt = time.time() - t0
    m_, s_ = g.predict(Xte, return_std=True)
    nsd = np.sqrt(noise_of(g.kernel_)) * g._y_train_std
    lsd = np.sqrt(np.maximum(s_ ** 2 - nsd ** 2, 0))
    show(f"N = {N:4d}", metrics(yte, m_, s_), f" | 噪声σ {nsd:4.2f} | 模型σ中位数 {np.median(lsd):4.2f} kW | 拟合 {dt:4.1f} s")

# ---------------- 5. 结果 4：外推——训练集里没见过强辐照 ----------------
print("\n[结果 4] 外推：只用 ghi_f < 500 W/m² 的训练样本，测试分 ghi_f < 500 与 ≥ 500 两组")
m_low = tr.ghi_f.values < 500
gx = GPR(kernel=kernels["GPR Matern2.5(ARD)+White"], normalize_y=True, n_restarts_optimizer=2, random_state=SEED).fit(Xtr[m_low], ytr[m_low])
mx, sx_ = gx.predict(Xte, return_std=True)
nsd = np.sqrt(noise_of(gx.kernel_)) * gx._y_train_std; lsd = np.sqrt(np.maximum(sx_ ** 2 - nsd ** 2, 0))
lr_low = LinearRegression().fit(Xtr[m_low], ytr[m_low])
print(f"   训练样本 {m_low.sum()} 条")
for nm, mm in [("ghi_f < 500 （内插）", te.ghi_f.values < 500), ("ghi_f ≥ 500 （外推）", te.ghi_f.values >= 500)]:
    mt = metrics(yte[mm], mx[mm], sx_[mm])
    print(f"   {nm}（{mm.sum():3d} 条）RMSE {mt['rmse']:5.2f} kW | 95%PICP {mt['picp']:5.1f}% | 模型σ中位数 {np.median(lsd[mm]):5.2f} kW | 线性回归 RMSE {np.sqrt(np.mean((yte[mm]-lr_low.predict(Xte[mm]))**2)):5.2f} kW")
hi_m = te.ghi_f.values >= 800
print(f"   ghi_f ≥ 800 的 {hi_m.sum()} 条：实测均值 {yte[hi_m].mean():.1f} kW，GPR 预测均值 {mx[hi_m].mean():.1f} kW，95% 上界均值 {(mx+1.96*sx_)[hi_m].mean():.1f} kW")

# ---------------- 6. 结果 5：物理边界——夜间与 0、逆变器上限 ----------------
print("\n[结果 5] 物理边界：高斯分布不知道功率 ∈ [0, 95] kW")
lo, hi = mu - 1.96 * sd2, mu + 1.96 * sd2
low_sun = te.ghi_cs.values < 200
print(f"   两阶段区间：下界 < 0 的比例 {np.mean(lo<0)*100:.1f}%（低太阳高度 ghi_cs<200 的时段内 {np.mean(lo[low_sun]<0)*100:.1f}%）；上界 > {AC_LIMIT} kW 的比例 {np.mean(hi>AC_LIMIT)*100:.1f}%")
lo_c, hi_c = np.clip(lo, 0, AC_LIMIT), np.clip(hi, 0, AC_LIMIT)
print(f"   截断到 [0, {AC_LIMIT}] 后：覆盖率 {np.mean((yte>=lo_c)&(yte<=hi_c))*100:.1f}%（截断前 {np.mean((yte>=lo)&(yte<=hi))*100:.1f}%），PINAW {np.mean(hi_c-lo_c)/CAP*100:.1f}%（截断前 {np.mean(hi-lo)/CAP*100:.1f}%）")
allh = df[df.day < TRAIN_DAYS].iloc[::2].reset_index(drop=True)   # 含夜间（隔点取样控制规模）
alle = df[df.day >= TRAIN_DAYS].reset_index(drop=True)
sa = StandardScaler().fit(allh[F])
ga = GPR(kernel=kernels["GPR Matern2.5(ARD)+White"], normalize_y=True, n_restarts_optimizer=1, random_state=SEED).fit(sa.transform(allh[F]), allh.power)
ma, sa_ = ga.predict(sa.transform(alle[F]), return_std=True)
night = (alle.ghi_cs == 0).values
print(f"   若把夜间也丢给 GPR（训练 {len(allh)} 条，含夜间 {int((allh.ghi_cs==0).sum())} 条）：夜间预测均值 {ma[night].mean():+.2f} kW，"
      f"夜间 95% 区间 [{(ma-1.96*sa_)[night].mean():.1f}, {(ma+1.96*sa_)[night].mean():.1f}] kW；"
      f"白天 RMSE {np.sqrt(np.mean((alle.power[~night]-ma[~night])**2)):.2f} kW")

# ---------------- 7. 图 ----------------
d0 = TRAIN_DAYS + 3; sel = (te.day >= d0) & (te.day < d0 + 6)
x = np.arange(sel.sum())
fig, ax = plt.subplots(figsize=(11, 4))
ax.fill_between(x, np.clip((mu - 1.96 * sd)[sel], 0, None), (mu + 1.96 * sd)[sel], color="tab:blue", alpha=0.25, label="GPR 95% (homoscedastic)")
ax.plot(x, (mu + 1.96 * sd2)[sel], "--", color="tab:red", lw=1, label="two-stage 95% bounds")
ax.plot(x, np.clip(mu - 1.96 * sd2, 0, None)[sel], "--", color="tab:red", lw=1)
ax.plot(x, mu[sel], color="tab:blue", lw=1.5, label="GPR mean")
ax.plot(x, yte[sel], "k.", ms=4, label="actual")
for d in range(d0, d0 + 6):
    ii = np.where((te.day[sel] == d).values)[0]
    ax.text(ii.mean(), 102, te.reg[te.day == d].iloc[0], ha="center", fontsize=9)
ax.set_ylim(0, 122); ax.set_xlabel("daytime hours (6 test days, night removed)"); ax.set_ylabel("PV power (kW)")
ax.legend(loc="upper center", fontsize=8, ncol=4, frameon=False); fig.tight_layout(); fig.savefig("fig_gpr_band.png", dpi=130)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
o = np.argsort(te.ghi_f.values)
ax.scatter(te.ghi_f, yte, s=6, c="k", alpha=0.5, label="actual (test)")
ax.plot(te.ghi_f.values[o], mx[o], color="tab:green", lw=1, alpha=0.8, label="GPR mean (trained on ghi_f<500)")
ax.fill_between(te.ghi_f.values[o], (mx - 1.96 * sx_)[o], (mx + 1.96 * sx_)[o], color="tab:green", alpha=0.2, label="95% interval")
ax.axvline(500, color="gray", ls=":"); ax.set_xlabel("NWP forecast GHI (W/m²)"); ax.set_ylabel("PV power (kW)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("fig_extrapolation.png", dpi=130)
print("\n图已保存：fig_gpr_band.png, fig_extrapolation.png")
