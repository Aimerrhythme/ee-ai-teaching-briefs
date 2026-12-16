# -*- coding: utf-8 -*-
"""
物理模型 + 机器学习的光伏出力混合预测：教学演示（数据全部由脚本合成，不下载任何外部数据）
场景：100 kWp 固定倾角光伏电站，用日前 NWP 的辐照/气温预测 → 预测次日逐时交流功率
对比：物理基线（pvlib）/ 物理+线性校准 / 纯数据 GBM / GBM+物理特征 / 物理+残差学习
小样本：训练窗口 7 / 30 / 180 天，6 个滚动起点，各测试其后 30 天
依赖：pvlib, numpy, pandas, scikit-learn, matplotlib（pvlib 自带 Linke 浊度表，需 h5py）
运行：python pvlib_hybrid_demo.py      （约 10–30 s，输出两张 PNG）
"""
import time, platform, warnings
import numpy as np, pandas as pd, sklearn, matplotlib, pvlib
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import LinearRegression
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
T0 = time.time()
SEED = 2026
rng = np.random.default_rng(SEED)
print(f"Python {platform.python_version()} | pvlib {pvlib.__version__} | numpy {np.__version__} | "
      f"pandas {pd.__version__} | sklearn {sklearn.__version__}")

# ---------------- 1. 太阳位置与晴空辐照（pvlib） ----------------
loc = pvlib.location.Location(31.8, 117.3, tz="Asia/Shanghai", altitude=30)   # 华东某地（示意）
idx = pd.date_range("2025-07-01 00:30", "2026-12-15 23:30", freq="h", tz="Asia/Shanghai")  # 时段中点
sp = loc.get_solarposition(idx)
cs = loc.get_clearsky(idx, model="ineichen", solar_position=sp)              # Linke 浊度按月查表
zen, azi = sp["apparent_zenith"].values, sp["azimuth"].values
ghi_cs = cs["ghi"].values
n = len(idx); ndays = n // 24
dni_extra = pvlib.irradiance.get_extra_radiation(idx).values
am = pvlib.atmosphere.get_relative_airmass(zen)

# ---------------- 2. 天气：按天马尔可夫链 → 实际晴空指数 kt / NWP 预测 ----------------
REG = {0: ("clear", 0.92, 0.03), 1: ("partly", 0.62, 0.18), 2: ("overcast", 0.25, 0.07)}
P_TR = np.array([[0.6, 0.3, 0.1], [0.35, 0.4, 0.25], [0.2, 0.4, 0.4]])
reg = np.zeros(ndays, int)
for d in range(1, ndays):
    reg[d] = rng.choice(3, p=P_TR[reg[d - 1]])
reg_h = np.repeat(reg, 24)
mu_k = np.array([REG[r][1] for r in reg_h]); sd_k = np.array([REG[r][2] for r in reg_h])
ar = np.zeros(n)
for t in range(1, n):
    ar[t] = 0.7 * ar[t - 1] + rng.normal() * np.sqrt(1 - 0.49)
kt = np.clip(mu_k + sd_k * ar, 0.05, 1.05)
ghi = ghi_cs * kt                                                        # 实际 GHI
# NWP：知道"今天大概什么天"（日均 kt + 误差），抓不住逐时云；且有系统偏差：晴天略高估、多云天高估更多
kt_day = kt.reshape(ndays, 24)[:, 8:17].mean(1)
nwp_bias = np.array([0.02, 0.08, 0.05])[reg]
kt_f_day = np.clip(kt_day + nwp_bias + rng.normal(0, 0.06, ndays), 0.05, 1.0)
ghi_f = ghi_cs * np.repeat(kt_f_day, 24)
# 气温：季节 + 日变化 + 天气；NWP 气温带 1.5 °C 误差
doy = idx.dayofyear.values; hr = idx.hour.values + 0.5
temp = (16 - 11 * np.cos(2 * np.pi * (doy - 15) / 365) + 4 * np.sin(2 * np.pi * (hr - 9) / 24)
        + 3 * (kt - 0.6) + rng.normal(0, 0.8, n))
temp_f = temp + np.repeat(rng.normal(0, 1.5, ndays), 24)
wind = np.clip(2 + rng.normal(0, 0.8, n), 0.3, None)

# ---------------- 3. "真实电站"：pvlib 物理链 + 名义模型不知道的现场因素 ----------------
CAP, AC_NOM, AC_TRUE = 120.0, 100.0, 95.0   # 直流 120 kWp、逆变器名义 100 kW（容配比 1.2），实际降额到 95 kW
TILT, AZ = 25, 180                 # 设计值（物理基线使用）
TILT_TRUE, AZ_TRUE = 22, 195       # 实际安装偏差（施工/图纸不符）
def pv_chain(g, t_air, ws, tilt, az, gamma, ac_lim, temp_model, soil=0.0, shade=None):
    """GHI → Erbs 分解 → Hay-Davies POA → 组件温度 → PVWatts DC → 简化逆变器（kW）"""
    dec = pvlib.irradiance.erbs(g, zen, idx)
    dni, dhi = dec["dni"].values, dec["dhi"].values
    if shade is not None:
        dni = np.where(shade, 0.0, dni)                                 # 遮挡：直射被挡，只剩散射
    poa = pvlib.irradiance.get_total_irradiance(tilt, az, zen, azi, dni, g, dhi,
                                                dni_extra=dni_extra, model="haydavies")
    aoi = pvlib.irradiance.aoi(tilt, az, zen, azi)
    iam = pvlib.iam.physical(aoi)
    eff = (poa["poa_direct"] * iam + poa["poa_diffuse"]) * (1 - soil)
    eff = np.nan_to_num(np.asarray(eff, float))
    if temp_model == "sapm":
        p = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_polymer"]
        tc = pvlib.temperature.sapm_cell(np.asarray(poa["poa_global"]), t_air, ws, **p)
    else:
        tc = pvlib.temperature.faiman(np.asarray(poa["poa_global"]), t_air, ws, u0=22.0, u1=5.0)
    pdc = pvlib.pvsystem.pvwatts_dc(eff, np.nan_to_num(tc), CAP * 1000, gamma) / 1000
    pac = np.clip(pdc * 0.965, 0, ac_lim)                              # 固定效率 + 削峰
    return np.where(zen < 90, pac, 0.0)

# 现场因素：积灰损失随时间缓增、遇大雨（阴天）清零；东侧建筑在低太阳高度角时挡住直射
soil = np.zeros(ndays); s = 0.0
for d in range(ndays):
    s = 0.0 if (reg[d] == 2 and rng.random() < 0.5) else min(s + 0.0015, 0.08)
    soil[d] = s
soil_h = np.repeat(soil, 24)
shade = (azi < 130) & (90 - zen < 25)
P_true = pv_chain(ghi, temp, wind, TILT_TRUE, AZ_TRUE, -0.0042, AC_TRUE, "faiman", soil_h, shade)  
y = np.clip(P_true + rng.normal(0, 0.4, n) * (P_true > 0), 0, None)            # 量测噪声
# 物理基线：设计参数 + NWP 预测输入，不知道积灰/遮挡/偏角/降额
P_phys = pv_chain(ghi_f, temp_f, np.full(n, 2.0), TILT, AZ, -0.0037, AC_NOM, "sapm")
print(f"\n合成数据：{idx[0].date()} ~ {idx[-1].date()}，{ndays} 天逐时；天气 clear {np.sum(reg==0)} / "
      f"partly {np.sum(reg==1)} / overcast {np.sum(reg==2)} 天；积灰损失均值 {soil.mean()*100:.1f}%（最大 {soil.max()*100:.1f}%）")
day = zen < 85
print(f"白天样本（天顶角<85°）{day.sum()} 条；实测峰值 {y.max():.1f} kW；物理基线峰值 {P_phys.max():.1f} kW")

# 同一份"实际辐照"喂物理链（即事后诊断，不用 NWP）：看物理模型本身的系统偏差
P_phys_actual = pv_chain(ghi, temp, wind, TILT, AZ, -0.0037, AC_NOM, "sapm")
e_act = (y - P_phys_actual)[day]
print(f"诊断：用实测气象驱动名义物理模型，残差均值 {e_act.mean():+.2f} kW，RMSE {np.sqrt((e_act**2).mean()):.2f} kW"
      f"（遮挡时段均值 {(y - P_phys_actual)[day & shade].mean():+.2f} kW；削峰时段 P_phys>95 均值 "
      f"{(y - P_phys_actual)[day & (P_phys_actual > 95)].mean():+.2f} kW）")

# ---------------- 4. 特征 ----------------
dsin, dcos = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
F_data = np.c_[hr, dsin, dcos, ghi_f, temp_f]                              # 纯数据：时间 + NWP
F_phys = np.c_[F_data, P_phys, zen, azi]                                    # 纯数据特征 + 物理量
kt_f = np.where(ghi_cs > 1, ghi_f / np.maximum(ghi_cs, 1), 0)
F_res = np.c_[P_phys, zen, azi, kt_f, temp_f]                               # 残差模型：只用物理/无量纲量，不用日历

def hgb():
    return HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
               l2_regularization=1.0, random_state=0)

def fit_predict(tr, te):
    out = {}
    out["A 物理基线（pvlib，设计参数）"] = P_phys[te]
    lr = LinearRegression(fit_intercept=False).fit(P_phys[tr, None], y[tr])
    out["B 物理 + 线性校准（1 个系数）"] = np.clip(lr.coef_[0] * P_phys[te], 0, AC_NOM)
    m = hgb().fit(F_data[tr], y[tr]); out["C 纯数据 GBM"] = m.predict(F_data[te])
    m = hgb().fit(F_phys[tr], y[tr]); out["D GBM + 物理特征"] = m.predict(F_phys[te])
    m = hgb().fit(F_phys[tr], (y - P_phys)[tr])
    out["E0 残差学习（朴素：含日历特征）"] = np.clip(P_phys[te] + m.predict(F_phys[te]), 0, AC_NOM)
    m = hgb().fit(F_res[tr], (y - P_phys)[tr])
    out["E 物理 + 残差学习"] = np.clip(P_phys[te] + m.predict(F_res[te]), 0, AC_NOM)
    return out, lr.coef_[0]

def metrics(p, t):
    e = p - t
    return np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e)), np.mean(e)

# ---------------- 5. 滚动起点 × 训练窗口 ----------------
day_idx = np.arange(n) // 24
date0 = idx[0].normalize()
ORIGINS = ["2026-01-15", "2026-03-15", "2026-05-15", "2026-07-15", "2026-09-15", "2026-11-15"]
TRAIN_DAYS = [7, 30, 180]; TEST_DAYS = 30
rows = []; coefs = {}
for o in ORIGINS:
    od = (pd.Timestamp(o, tz="Asia/Shanghai") - date0).days
    te = day & (day_idx >= od) & (day_idx < od + TEST_DAYS)
    for N in TRAIN_DAYS:
        tr = day & (day_idx >= od - N) & (day_idx < od)
        preds, c = fit_predict(tr, te); coefs[(o, N)] = c
        for k, p in preds.items():
            r, a, b = metrics(p, y[te])
            rows.append(dict(origin=o, N=N, model=k, rmse=r, mae=a, bias=b, n_tr=tr.sum(), n_te=te.sum(),
                             over_max=np.mean(p > y[tr].max() + 1e-9)))
R = pd.DataFrame(rows)
pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True)
print(f"\n6 个起点 × 训练窗口 {TRAIN_DAYS} 天；每个起点测试其后 {TEST_DAYS} 天白天样本（约 {int(R.n_te.mean())} 条）")
print("训练样本数（白天）：", {N: int(R[R.N == N].n_tr.mean()) for N in TRAIN_DAYS})
tab = R.pivot_table(index="model", columns="N", values="rmse", aggfunc="mean").round(2)
print("\n[表1] 测试 RMSE（kW，6 起点平均；除以 120 kWp 即 nRMSE）\n", tab)
print("\n[表2] 测试 MAE（kW）\n", R.pivot_table(index="model", columns="N", values="mae", aggfunc="mean").round(2))
print("\n[表3] 测试平均偏差 预测−实测（kW）\n", R.pivot_table(index="model", columns="N", values="bias", aggfunc="mean").round(2))
print("\n[表4] RMSE 起点间标准差（kW）\n", R.pivot_table(index="model", columns="N", values="rmse", aggfunc="std").round(2))
wins = R.pivot_table(index=["origin", "N"], columns="model", values="rmse")
KA, KB, KC, KE = "A 物理基线（pvlib，设计参数）", "B 物理 + 线性校准（1 个系数）", "C 纯数据 GBM", "E 物理 + 残差学习"
print()
for N in TRAIN_DAYS:
    w = wins.xs(N, level="N")
    print(f"N={N:>3} 天：E 优于 C 纯数据 的起点数 {int((w[KE] < w[KC]).sum())}/6；优于 A 物理基线 "
          f"{int((w[KE] < w[KA]).sum())}/6；优于 B 线性校准 {int((w[KE] < w[KB]).sum())}/6")
print("线性校准系数（各起点，N=30）：", [round(float(coefs[(o, 30)]), 3) for o in ORIGINS])

# 季节外推：冬季起点（训练 1 月前 30 天）→ 测试夏季高功率
print("\n[外推] 用 2025-12-16~2026-01-14 共 30 天训练，直接测试 2026-06-01~06-30：")
od_tr = (pd.Timestamp("2025-12-16", tz="Asia/Shanghai") - date0).days
od_te = (pd.Timestamp("2026-06-01", tz="Asia/Shanghai") - date0).days
tr = day & (day_idx >= od_tr) & (day_idx < od_tr + 30)
te = day & (day_idx >= od_te) & (day_idx < od_te + 30)
preds, _ = fit_predict(tr, te)
print(f"  训练集实测最大 {y[tr].max():.1f} kW；测试集实测最大 {y[te].max():.1f} kW")
for k, p in preds.items():
    r, a, b = metrics(p, y[te])
    print(f"  {k:<22s} RMSE {r:6.2f}  MAE {a:6.2f}  偏差 {b:+6.2f}  预测最大 {p.max():5.1f} kW")
ext = preds
print(f"  训练集白天时段 {hr[tr].min():.1f}~{hr[tr].max():.1f} 时、天顶角 ≥{zen[tr].min():.0f}°；测试集 {hr[te].min():.1f}~{hr[te].max():.1f} 时、天顶角 ≥{zen[te].min():.0f}°")
print(f"  训练集 POA/GHI 比（物理基线算得，GHI>200）中位数 {np.median((P_phys/np.maximum(ghi_f,1))[tr & (ghi_f>200)])*1000/CAP:.2f}；"
      f"测试集 {np.median((P_phys/np.maximum(ghi_f,1))[te & (ghi_f>200)])*1000/CAP:.2f}（kW per kWp per kW/m²，反映倾角增益随季节变化）")
for k, p in preds.items():
    e = p - y[te]; h = hr[te]
    print(f"  {k:<22s} 分时段平均偏差(5-8/8-11/11-14/14-17/17-20 时)：", [round(float(e[(h >= a) & (h < a + 3)].mean()), 1) for a in range(5, 20, 3)])

# ---------------- 6. 图 ----------------
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7, 4.2))
mk = dict(zip(tab.index, ["s", "D", "o", "^", "v", "x"]))
for k in tab.index:
    ax.plot(TRAIN_DAYS, tab.loc[k].values, marker=mk.get(k, "x"), label=k)
ax.set_xscale("log"); ax.set_xticks(TRAIN_DAYS); ax.set_xticklabels([str(d) for d in TRAIN_DAYS])
ax.set_xlabel("训练天数"); ax.set_ylabel("测试 RMSE (kW)"); ax.grid(alpha=0.3)
ax.set_title("小样本下的光伏日前预测误差（6 个滚动起点平均）"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig_rmse_vs_days.png", dpi=130)

# 例图：外推实验中的 4 天
sel = np.where(te)[0]; d_first = day_idx[sel[0]]
show = (day_idx >= d_first + 3) & (day_idx < d_first + 7)
xs = np.arange(show.sum())
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(xs, y[show], "k-", lw=2, label="实测")
for k, st in [("A 物理基线（pvlib，设计参数）", "--"), ("C 纯数据 GBM", "-"), ("E 物理 + 残差学习", "-")]:
    full = np.zeros(n); full[np.where(te)[0]] = ext[k]
    ax.plot(xs, full[show], st, label=k)
ax.set_xlabel("小时（2026-06-04 起 4 天）"); ax.set_ylabel("交流功率 (kW)"); ax.grid(alpha=0.3)
ax.set_title("季节外推：冬季 30 天训练 → 夏季测试"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig_extrapolation_days.png", dpi=130)
print(f"\n已保存 fig_rmse_vs_days.png, fig_extrapolation_days.png；总用时 {time.time()-T0:.1f} s")
