# -*- coding: utf-8 -*-
"""
负荷预测可解释性教学演示：XGBoost + SHAP（数据全部由脚本合成，不下载任何数据集）
依赖：numpy, pandas, xgboost, shap, scikit-learn, matplotlib
运行：python shap_xgb_load_demo.py      （约 1 分钟，输出两张 PNG）
"""
import time, platform
import numpy as np, pandas as pd
import xgboost as xgb, shap, sklearn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

SEED = 2026
rng = np.random.default_rng(SEED)
print(f"Python {platform.python_version()} | numpy {np.__version__} | xgboost {xgb.__version__} | shap {shap.__version__} | sklearn {sklearn.__version__}")

# ---------------- 1. 合成两年小时级负荷（单位 MW） ----------------
idx = pd.date_range("2025-01-01", "2026-12-31 23:00", freq="h")
n = len(idx)
doy = idx.day_of_year.values; hour = idx.hour.values; dow = idx.day_of_week.values
# 气温：年周期 + 日周期 + 持续数日的天气扰动（AR(1)）
weather = np.zeros(n)
for t in range(1, n):
    weather[t] = 0.995 * weather[t-1] + rng.normal(0, 0.35)
temp = 17 - 11*np.cos(2*np.pi*(doy-15)/365) + 4*np.sin(2*np.pi*(hour-9)/24) + weather
holidays = set(pd.to_datetime(["2025-01-01","2025-01-28","2025-01-29","2025-01-30","2025-01-31","2025-04-04","2025-05-01","2025-05-02","2025-05-05","2025-05-31","2025-10-01","2025-10-02","2025-10-03","2025-10-06","2025-10-07",
                               "2026-01-01","2026-02-16","2026-02-17","2026-02-18","2026-02-19","2026-02-20","2026-04-06","2026-05-01","2026-05-04","2026-05-05","2026-06-19","2026-10-01","2026-10-02","2026-10-05","2026-10-06","2026-10-07"]).date)
is_hol = np.array([d in holidays for d in idx.date]).astype(int)
workday = ((dow < 5) & (is_hol == 0)).astype(int)
# 日内形状：工作日双峰，休息日平缓
peak_w = 60*np.exp(-((hour-10)/2.5)**2) + 70*np.exp(-((hour-19)/2.5)**2) + 40*((hour>=8)&(hour<=17))
peak_r = 35*np.exp(-((hour-11)/3.5)**2) + 55*np.exp(-((hour-20)/2.5)**2)
shape_ = np.where(workday==1, peak_w, peak_r)
# 真实温度效应（空调制冷 + 采暖），后面拿来和 SHAP 对照
cool = 4.0*np.maximum(temp-24, 0)**1.5
heat = 6.0*np.maximum(13-temp, 0)
trend = 0.03*np.arange(n)/24          # 缓慢增长：每天 +0.03 MW
load = 420 + shape_ + cool + heat + trend + rng.normal(0, 12, n)
df = pd.DataFrame(dict(load=load, temp=temp, hour=hour, dow=dow, workday=workday, holiday=is_hol, month=idx.month.values), index=idx)
df["temp_max_24h"] = df["temp"].rolling(24, min_periods=1).max()
df["lag_24"]  = df["load"].shift(24)
df["lag_168"] = df["load"].shift(168)
df["noise_feat"] = rng.normal(0, 1, n)   # 与负荷无关的"干扰特征"，检验 SHAP 会不会给它分功劳
df = df.dropna()
true_temp_effect = (cool + heat)[-len(df):]

train = df[:"2026-05-31"]; test = df["2026-06-01":]
F_FULL = ["temp","temp_max_24h","hour","dow","workday","holiday","month","lag_24","lag_168","noise_feat"]
F_NOLAG = [f for f in F_FULL if not f.startswith("lag_")]
print(f"样本：训练 {len(train)} h（2025-01-08~2026-05-31），测试 {len(test)} h（2026-06-01~2026-12-31）")

def metrics(y, p):
    e = y - p
    return np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), 100*np.mean(np.abs(e)/y)

def fit_xgb(cols):
    m = xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, random_state=SEED, n_jobs=4)
    t0 = time.time(); m.fit(train[cols], train["load"]); return m, time.time()-t0

# ---------------- 2. 预测精度 ----------------
print("\n[结果1] 测试集精度（2026-06~12，逐时）")
print(f"{'模型':<28}{'RMSE':>8}{'MAE':>8}{'MAPE%':>8}")
rows = [("朴素：上周同时刻", test["lag_168"].values),
        ("朴素：昨日同时刻", test["lag_24"].values)]
lr = LinearRegression().fit(train[F_FULL], train["load"]); rows.append(("线性回归（同特征）", lr.predict(test[F_FULL])))
m_full, t_full = fit_xgb(F_FULL); rows.append(("XGBoost 全特征", m_full.predict(test[F_FULL])))
m_nolag, t_nolag = fit_xgb(F_NOLAG); rows.append(("XGBoost 无滞后负荷", m_nolag.predict(test[F_NOLAG])))
for name, p in rows:
    r, a, mp = metrics(test["load"].values, p); print(f"{name:<28}{r:8.2f}{a:8.2f}{mp:8.2f}")
print(f"训练耗时：全特征 {t_full:.1f}s，无滞后 {t_nolag:.1f}s")

# ---------------- 3. SHAP 全局重要性 vs XGBoost 自带 gain ----------------
Xs = test[F_FULL]
t0 = time.time(); expl = shap.TreeExplainer(m_full); sv = expl(Xs); t_shap = time.time()-t0
base = float(np.ravel(expl.expected_value)[0])
add_err = np.max(np.abs(base + sv.values.sum(1) - m_full.predict(Xs)))
print(f"\n[结果2] TreeSHAP 计算 {len(Xs)}×{len(F_FULL)} 用时 {t_shap:.2f}s；基准值 E[f(x)]={base:.1f} MW；可加性最大误差 {add_err:.2e} MW")
gain = m_full.get_booster().get_score(importance_type="gain"); gsum = sum(gain.values())
imp = pd.DataFrame({"mean|SHAP| (MW)": np.abs(sv.values).mean(0), "gain占比%": [100*gain.get(f,0)/gsum for f in F_FULL]}, index=F_FULL)
imp = imp.sort_values("mean|SHAP| (MW)", ascending=False)
print(imp.round(2).to_string())

sv2 = shap.TreeExplainer(m_nolag)(test[F_NOLAG])
imp2 = pd.Series(np.abs(sv2.values).mean(0), index=F_NOLAG).sort_values(ascending=False)
print("\n[结果3] 去掉 lag_24/lag_168 后的 mean|SHAP| (MW)：")
print(imp2.round(2).to_string())

# ---------------- 4. 温度的 SHAP 依赖关系 vs 真实温度效应 ----------------
te = true_temp_effect[-len(test):]
phi_temp = sv2.values[:, F_NOLAG.index("temp")] + sv2.values[:, F_NOLAG.index("temp_max_24h")]
r_c = np.corrcoef(phi_temp, te - te.mean())[0,1]
print(f"\n[结果4] 无滞后模型：SHAP(temp+temp_max_24h) 与真实温度效应(去均值)相关系数 r={r_c:.3f}")
bins = [-5,5,10,15,20,24,27,30,33,40]
tb = pd.cut(test["temp"].values, bins)
tab = pd.DataFrame({"SHAP温度合计": phi_temp, "真实效应-均值": te - te.mean()}).groupby(tb, observed=True).mean()
tab["样本数"] = pd.Series(tb).value_counts().reindex(tab.index).values
print(tab.round(1).to_string())
phi_t_full = sv.values[:, F_FULL.index("temp")] + sv.values[:, F_FULL.index("temp_max_24h")]
te_tr = true_temp_effect[:len(train)]
print(f"说明：真实温度效应均值 训练段 {te_tr.mean():.1f} MW / 测试段 {te.mean():.1f} MW；SHAP 以训练分布为基准，故两列整体相差约 {te.mean()-te_tr.mean():.1f} MW，形状一致")
print(f"对照：全特征模型同一相关系数 r={np.corrcoef(phi_t_full, te-te.mean())[0,1]:.3f}（部分温度信息被 lag_24 吸走）")

# ---------------- 5. 单点解释：测试段最热工作日 15:00 ----------------
cand = test[(test["workday"]==1) & (test["hour"]==15)]
ts = cand["temp"].idxmax(); i = test.index.get_loc(ts)
print(f"\n测试段平均：实际 {test['load'].mean():.1f} MW，XGB 无滞后预测 {m_nolag.predict(test[F_NOLAG]).mean():.1f} MW（缓慢增长趋势没有对应特征，树模型无法外推）")
print(f"\n[结果5] 单点解释：{ts:%Y-%m-%d %H:%M}（工作日，气温 {test.loc[ts,'temp']:.1f}℃，实际负荷 {test.loc[ts,'load']:.1f} MW）")
print(f"  无滞后模型：基准 {float(np.ravel(sv2.base_values)[i]):.1f} MW → 预测 {m_nolag.predict(test[F_NOLAG].iloc[[i]])[0]:.1f} MW")
contrib = pd.Series(sv2.values[i], index=F_NOLAG).sort_values(key=np.abs, ascending=False)
for f, v in contrib.items():
    print(f"   {f:<14} = {test.loc[ts, f]:>8.2f}   SHAP {v:+7.1f} MW")

# ---------------- 6. 交互：温度 × 工作日 ----------------
hot = test["temp"] > 30
for nm, mask in [("工作日", (test["workday"]==1)&hot), ("休息日", (test["workday"]==0)&hot)]:
    print(f"\n[结果6] 气温>30℃ 的{nm}：样本 {mask.sum()} h，SHAP(temp+temp_max_24h) 平均 {phi_temp[mask.values].mean():.1f} MW")
iv = shap.TreeExplainer(m_nolag).shap_interaction_values(test[F_NOLAG].iloc[:500])
ia = np.abs(iv).mean(0); np.fill_diagonal(ia, 0)
k = np.dstack(np.unravel_index(np.argsort(-ia.ravel()), ia.shape))[0]
seen = set(); out = []
for a, b in k:
    if (b, a) in seen: continue
    seen.add((a, b)); out.append(f"{F_NOLAG[a]}×{F_NOLAG[b]} {2*ia[a,b]:.2f}")
    if len(out) == 3: break
print("交互强度前三（前 500 个测试小时，mean|φ_ij|×2，MW）：" + "；".join(out))

# ---------------- 7. 图 ----------------
plt.rcParams["axes.unicode_minus"] = False
shap.plots.beeswarm(sv2, max_display=8, show=False); plt.gcf().set_size_inches(7, 4.5); plt.tight_layout()
plt.savefig("fig_beeswarm.png", dpi=110); plt.close("all")
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(test["temp"], phi_temp, s=3, alpha=0.3, label="SHAP(temp + temp_max_24h)")
o = np.argsort(test["temp"].values); ax.plot(test["temp"].values[o], (te - te.mean())[o], "r-", lw=1.5, label="true temperature effect (demeaned)")
ax.set_xlabel("temperature (C)"); ax.set_ylabel("MW"); ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig("fig_temp_dependence.png", dpi=110)
print("\n已保存 fig_beeswarm.png、fig_temp_dependence.png")
