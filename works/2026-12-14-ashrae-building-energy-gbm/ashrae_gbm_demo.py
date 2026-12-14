# -*- coding: utf-8 -*-
"""
建筑电表能耗预测教学演示：仿 ASHRAE GEPIII 数据结构 + LightGBM（数据全部由脚本合成，不下载任何 Kaggle 数据）
数据结构仿照竞赛三张表：电表读数(building_id, timestamp, meter_reading) / 建筑元数据(site_id, primary_use, square_feet, year_built)
/ 气象(site_id, timestamp[UTC], air_temperature, dew_temperature, cloud_coverage)
依赖：numpy, pandas, lightgbm, scikit-learn, matplotlib
运行：python ashrae_gbm_demo.py      （约 1–2 分钟，输出两张 PNG）
"""
import time, platform
import numpy as np, pandas as pd
import lightgbm as lgb, sklearn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 2026
rng = np.random.default_rng(SEED)
print(f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | lightgbm {lgb.__version__} | sklearn {sklearn.__version__}")

# ---------------- 1. 站点与气象（气象表时间戳为 UTC，电表为当地时间：竞赛里真实存在的坑） ----------------
SITES = {0: dict(name="热带湿润", tmean=25.0, tamp=4.0,  damp=4.0, utc=+8),
         1: dict(name="温带",     tmean=14.0, tamp=10.0, damp=5.0, utc=0),
         2: dict(name="寒冷",     tmean=6.0,  tamp=13.0, damp=6.0, utc=-5)}
local_idx = pd.date_range("2025-01-01", "2026-12-31 23:00", freq="h")     # 当地时间
n = len(local_idx)
hour = local_idx.hour.values; dow = local_idx.day_of_week.values; doy = local_idx.day_of_year.values
weather_local = {}
for s, c in SITES.items():
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.996 * ar[t-1] + rng.normal(0, 0.30)
    temp = c["tmean"] - c["tamp"]*np.cos(2*np.pi*(doy-20)/365) + c["damp"]*np.sin(2*np.pi*(hour-9)/24) + ar
    dew = temp - np.clip(6 + 3*np.sin(2*np.pi*(hour-9)/24) + rng.normal(0, 1.5, n), 0.5, None)
    cloud = np.clip(np.round(4 + 0.8*np.cumsum(rng.normal(0, 0.3, n)) % 9), 0, 9)
    weather_local[s] = pd.DataFrame(dict(air_temperature=temp, dew_temperature=dew, cloud_coverage=cloud), index=local_idx)
# 发布成 UTC 时间戳的气象表
weather_utc = []
for s, w in weather_local.items():
    ww = w.copy(); ww.index = ww.index - pd.Timedelta(hours=SITES[s]["utc"]); ww["site_id"] = s
    weather_utc.append(ww.rename_axis("timestamp").reset_index())
weather_utc = pd.concat(weather_utc, ignore_index=True)

# ---------------- 2. 建筑元数据 ----------------
USES = ["Education", "Office", "Lodging", "Healthcare"]
n_per_site = 20
bld = []
for s in SITES:
    for k in range(n_per_site):
        use = rng.choice(USES, p=[0.4, 0.3, 0.2, 0.1])
        sqft = float(np.exp(rng.normal(11.3, 0.9)))            # 约 2 万 ~ 50 万平方英尺
        bld.append(dict(building_id=len(bld), site_id=s, primary_use=use, square_feet=round(sqft),
                        year_built=int(rng.integers(1960, 2020))))
bld = pd.DataFrame(bld)

holidays = set(pd.to_datetime(["2025-01-01","2025-05-26","2025-07-04","2025-09-01","2025-11-27","2025-12-25",
                               "2026-01-01","2026-05-25","2026-07-03","2026-09-07","2026-11-26","2026-12-25"]).date)
is_hol = np.array([d in holidays for d in local_idx.date]).astype(int)
workday = ((dow < 5) & (is_hol == 0))
month = local_idx.month.values; dom = local_idx.day.values
school_break = ((month == 7) | ((month == 8) & (dom < 20)) | ((month == 12) & (dom > 20)) | ((month == 1) & (dom < 8)))

def occupancy(use):
    h = hour
    if use == "Office":
        occ = np.where(workday, np.clip((h >= 8) & (h <= 18), 0, 1)*1.0, 0.05)
    elif use == "Education":
        occ = np.where(workday, ((h >= 8) & (h <= 21))*1.0, 0.15)
        occ = np.where(school_break, occ*0.35, occ)
    elif use == "Lodging":
        occ = 0.6 + 0.4*np.exp(-((h-20)/3)**2) + 0.3*np.exp(-((h-7)/2)**2)
    else:  # Healthcare
        occ = 0.75 + 0.25*((h >= 8) & (h <= 18))
    return occ

# ---------------- 3. 电表读数（kWh，当地时间） ----------------
rows = []
true_base = {}
for b in bld.itertuples():
    T = weather_local[b.site_id]["air_temperature"].ewm(halflife=3).mean().values   # 建筑热惯性：对气温的响应有滞后
    eui = {"Office": 1.1, "Education": 0.9, "Lodging": 0.8, "Healthcare": 1.6}[b.primary_use] * np.exp(rng.normal(0, 0.15))
    base_frac = {"Office": 0.35, "Education": 0.30, "Lodging": 0.5, "Healthcare": 0.6}[b.primary_use]
    tbal = rng.uniform(16, 20); kc = rng.uniform(0.03, 0.06); kh = rng.uniform(0.0, 0.015)   # 制冷/电采暖强度
    occ = occupancy(b.primary_use)
    kwh = b.square_feet/1000*eui*(base_frac + (1-base_frac)*occ) * (1 + kc*np.maximum(T-tbal, 0) + kh*np.maximum(10-T, 0))
    kwh = kwh * np.exp(rng.normal(0, 0.06, n))
    true_base[b.building_id] = kwh.copy()
    rows.append(pd.DataFrame(dict(building_id=b.building_id, timestamp=local_idx, meter_reading=kwh)))
meter = pd.concat(rows, ignore_index=True)

# 训练年注入数据质量问题：部分电表长时间读数为 0（停采/通信中断，竞赛 site 0 前几个月即为此类）
is_train_year = meter["timestamp"].dt.year == 2025
bad = rng.choice(bld.building_id, 10, replace=False)
for b in bad:
    start = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 200)))
    end = start + pd.Timedelta(days=int(rng.integers(45, 120)))
    m = (meter.building_id == b) & (meter.timestamp >= start) & (meter.timestamp < end)
    meter.loc[m, "meter_reading"] = 0.0
# 测试年：6 栋楼 2026-07-01 起做了节能改造，真实节电 15%（M&V 场景，用于第 6 部分）
retro = rng.choice(np.setdiff1d(bld.building_id, bad), 6, replace=False)
m_retro = meter.building_id.isin(retro) & (meter.timestamp >= "2026-07-01")
meter.loc[m_retro, "meter_reading"] *= 0.85

print(f"建筑 {len(bld)} 栋（3 个站点 × {n_per_site}），用途分布 { {str(k): int(v) for k, v in bld.primary_use.value_counts().items()} }")
print(f"面积 square_feet：中位数 {bld.square_feet.median():.0f}，最小 {bld.square_feet.min()}，最大 {bld.square_feet.max()}")
print(f"电表记录 {len(meter)} 条（训练 2025 年 {is_train_year.sum()} 条，测试 2026 年 {(~is_train_year).sum()} 条）")
print(f"训练年注入 0 读数：{len(bad)} 栋，共 {(is_train_year & (meter.meter_reading == 0)).sum()} 条；测试年改造楼 {len(retro)} 栋（2026-07-01 起真实 -15%）")

# ---------------- 4. 特征工程：三表合并 ----------------
def build_features(align_tz=True):
    df = meter.merge(bld, on="building_id", how="left")
    if align_tz:   # 正确做法：把电表当地时间换成 UTC 再去对气象
        df["ts_key"] = df["timestamp"] - pd.to_timedelta(df["site_id"].map({s: c["utc"] for s, c in SITES.items()}), unit="h")
    else:          # 常见错误：直接按时间戳字面值合并
        df["ts_key"] = df["timestamp"]
    w = weather_utc.rename(columns={"timestamp": "ts_key"}).sort_values(["site_id", "ts_key"]).copy()
    g = w.groupby("site_id")["air_temperature"]
    w["temp_roll24"] = g.transform(lambda x: x.rolling(24, min_periods=1).mean())
    w["temp_lag3"] = g.shift(3)
    df = df.merge(w, on=["site_id", "ts_key"], how="left")
    df["hour"] = df.timestamp.dt.hour; df["dow"] = df.timestamp.dt.day_of_week
    df["month"] = df.timestamp.dt.month; df["is_holiday"] = df.timestamp.dt.date.map(lambda d: d in holidays).astype(int)
    df["log_sqft"] = np.log(df.square_feet)
    m_, d_ = df.timestamp.dt.month, df.timestamp.dt.day
    df["school_break"] = ((m_ == 7) | ((m_ == 8) & (d_ < 20)) | ((m_ == 12) & (d_ > 20)) | ((m_ == 1) & (d_ < 8))).astype(int)   # 公开校历可得
    df["primary_use"] = df.primary_use.astype("category")
    df["building_id_c"] = df.building_id.astype("category")
    return df

F_TIME = ["hour", "dow", "month", "is_holiday"]
F_META = ["building_id_c", "site_id", "primary_use", "log_sqft", "year_built"]
F_WX = ["air_temperature", "dew_temperature", "cloud_coverage", "temp_roll24", "temp_lag3"]
F_ALL = F_META + F_TIME + F_WX
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=SEED, num_threads=4, verbose=-1)
N_ROUNDS = 800

def rmsle(y, p):
    return np.sqrt(np.mean((np.log1p(np.maximum(p, 0)) - np.log1p(y))**2))

def per_building(df, p):
    t = df.assign(p=p).groupby("building_id").apply(
        lambda g: pd.Series(dict(cv=100*np.sqrt(np.mean((g.meter_reading-g.p)**2))/g.meter_reading.mean(),
                                 nmbe=100*(g.meter_reading-g.p).sum()/g.meter_reading.sum())), include_groups=False)
    return t

def fit(train, cols, log_target=True, label=""):
    y = np.log1p(train.meter_reading) if log_target else train.meter_reading
    t0 = time.time()
    m = lgb.train(PARAMS, lgb.Dataset(train[cols], y, categorical_feature=[c for c in ["building_id_c", "primary_use"] if c in cols]),
                  num_boost_round=N_ROUNDS)
    dt = time.time() - t0
    return m, dt

def predict(m, df, cols, log_target=True):
    p = m.predict(df[cols])
    return np.expm1(p) if log_target else p

def report(label, test, p, dt=None):
    pb = per_building(test, p)
    s = (f"{label:<34s} RMSLE {rmsle(test.meter_reading.values, p):.4f} | 楼级 CV(RMSE) 中位数 {pb.cv.median():5.1f}% "
         f"| 楼级 |NMBE| 中位数 {pb.nmbe.abs().median():4.1f}%")
    if dt is not None: s += f" | 训练 {dt:.1f} s"
    print(s); return pb

t0 = time.time()
D = build_features(align_tz=True)
D_bad = build_features(align_tz=False)
print(f"\n特征表构建 {time.time()-t0:.1f} s；特征 {len(F_ALL)} 个：{F_ALL}")
tr_mask = D.timestamp.dt.year == 2025
# 测试集只评估"未改造"的楼-时段（改造楼 7 月后单独做 M&V）
te_mask = (D.timestamp.dt.year == 2026) & ~m_retro.values
clean_mask = tr_mask & (D.meter_reading > 0)
train_raw, train = D[tr_mask], D[clean_mask]
test = D[te_mask]
print(f"训练：原始 {len(train_raw)} 条 → 清洗（剔除 0 读数）后 {len(train)} 条；测试 {len(test)} 条（不含改造楼 7 月后）")

# ---------------- 5. 实验 ----------------
print("\n[结果 1] 基线 vs LightGBM（log1p 目标、已清洗、时区已对齐）")
prof = train.groupby(["building_id", "dow", "hour"]).meter_reading.mean().rename("p").reset_index()
p_prof = test[["building_id", "dow", "hour"]].merge(prof, how="left").p.values
report("基线：楼×星期×小时 平均曲线", test, p_prof)
m_main, dt = fit(train, F_ALL)
p_main = predict(m_main, test, F_ALL)
pb_main = report("LightGBM 全特征", test, p_main, dt)
m_now, dt = fit(train, F_META + F_TIME)
report("LightGBM 去掉气象特征", test, predict(m_now, test, F_META + F_TIME), dt)

pbu = pb_main.join(bld.set_index("building_id"))
print("   全特征模型 楼级 CV(RMSE) 中位数（按用途）：" + "，".join(f"{k} {v:.1f}%" for k, v in pbu.groupby("primary_use").cv.median().items()))
m_cal, dt = fit(train, F_ALL + ["school_break"])
pb_cal = report("LightGBM 全特征 + 校历假期标记", test, predict(m_cal, test, F_ALL + ["school_break"]), dt)
edu = bld.building_id[bld.primary_use == "Education"].values
print(f"   Education 楼 CV(RMSE) 中位数：无校历 {pb_main.loc[pb_main.index.isin(edu), 'cv'].median():.1f}% → 有校历 {pb_cal.loc[pb_cal.index.isin(edu), 'cv'].median():.1f}%")

print("\n[结果 2] 目标变换：原始 kWh + L2 vs log1p（竞赛指标 RMSLE）")
m_rawy, dt = fit(train, F_ALL, log_target=False)
p_rawy = predict(m_rawy, test, F_ALL, log_target=False)
pb_rawy = report("LightGBM 原始 kWh 目标", test, p_rawy, dt)
small = bld.building_id[bld.square_feet < bld.square_feet.quantile(0.25)].values
large = bld.building_id[bld.square_feet > bld.square_feet.quantile(0.75)].values
for nm, pb in [("log1p 目标", pb_main), ("原始目标", pb_rawy)]:
    print(f"   {nm:<10s} 最小 1/4 楼 CV(RMSE) 中位数 {pb.loc[pb.index.isin(small), 'cv'].median():5.1f}% | 最大 1/4 楼 {pb.loc[pb.index.isin(large), 'cv'].median():5.1f}%")
print(f"   （最小 1/4 的 {len(small)} 栋楼中 Education 占 {int((bld.set_index('building_id').loc[small, 'primary_use'] == 'Education').sum())} 栋）")
print(f"   最大楼 / 最小楼 平均读数之比 ≈ {train.groupby('building_id').meter_reading.mean().max()/train.groupby('building_id').meter_reading.mean().min():.0f} 倍")

print("\n[结果 3] 数据清洗：训练集里的 0 读数段")
m_dirty, dt = fit(train_raw, F_ALL)
p_dirty = predict(m_dirty, test, F_ALL)
pb_dirty = report("LightGBM 不清洗（保留 0 读数）", test, p_dirty, dt)
badset = set(bad)
for nm, pb in [("清洗", pb_main), ("不清洗", pb_dirty)]:
    print(f"   {nm:<4s} 有 0 读数的 {len(bad)} 栋楼：NMBE 中位数 {pb.loc[pb.index.isin(bad), 'nmbe'].median():+5.1f}%（正 = 预测偏低）；其余楼 {pb.loc[~pb.index.isin(bad), 'nmbe'].median():+5.1f}%")

print("\n[结果 4] 时区：气象 UTC 与电表当地时间直接按字面合并")
tr_b = D_bad[clean_mask.values]; te_b = D_bad[te_mask.values]
m_tz, dt = fit(tr_b, F_ALL)
p_tz = predict(m_tz, te_b, F_ALL)
pb_tz = report("LightGBM 时区未对齐", te_b, p_tz, dt)
for s in SITES:
    ids = bld.building_id[bld.site_id == s].values
    print(f"   site {s}（UTC{SITES[s]['utc']:+d}，{SITES[s]['name']}）CV(RMSE) 中位数：对齐 {pb_main.loc[pb_main.index.isin(ids), 'cv'].median():5.1f}% vs 未对齐 {pb_tz.loc[pb_tz.index.isin(ids), 'cv'].median():5.1f}%")
# 各站点"气温-电量"相关峰值出现的滞后
for s in SITES:
    ids = bld.building_id[bld.site_id == s].values
    sub = D_bad[tr_mask.values & D_bad.building_id.isin(ids).values & (D_bad.meter_reading > 0).values].groupby("timestamp")[["meter_reading"]].sum()
    t_local = weather_local[s]["air_temperature"]
    t_lit = weather_utc[weather_utc.site_id == s].set_index("timestamp")["air_temperature"]
    def best_lag(tser):
        x = sub.meter_reading.reindex(tser.index).dropna(); tt = tser.reindex(x.index)
        xd = x - x.rolling(24*7, center=True, min_periods=1).mean(); td = tt - tt.rolling(24*7, center=True, min_periods=1).mean()
        return max(range(-12, 13), key=lambda L: xd.corr(td.shift(L)))
    print(f"   site {s}：电量与'字面合并的气温'互相关峰值滞后 {best_lag(t_lit):+d} h；与当地气温 {best_lag(t_local):+d} h")

print("\n[结果 5] LightGBM 全特征模型 gain 重要性（占比）")
imp = pd.Series(m_main.feature_importance("gain"), index=F_ALL); imp = 100*imp/imp.sum()
for k, v in imp.sort_values(ascending=False).items():
    print(f"   {k:<16s} {v:5.1f}%")

print("\n[结果 6] M&V：用改造前模型当'反事实基线'，估算 6 栋楼 2026-07-01 起的节电率（真实 15%）")
post = D[D.building_id.isin(retro) & (D.timestamp >= "2026-07-01")]
p_post = predict(m_main, post, F_ALL)
est = []
for b in retro:
    g = post.building_id.values == b
    sav = 100*(p_post[g].sum() - post.meter_reading.values[g].sum())/p_post[g].sum()
    true_sav = 100*(true_base[b][-g.sum():].sum() - post.meter_reading.values[g].sum())/true_base[b][-g.sum():].sum()
    est.append(sav)
    print(f"   楼 {b:>2d}（{bld.primary_use[b]:<10s} site {bld.site_id[b]}）估算节电 {sav:5.1f}%  （按脚本保存的「未改造读数」核算 {true_sav:5.1f}%）")
tot = 100*(p_post.sum() - post.meter_reading.sum())/p_post.sum()
print(f"   6 栋合计估算节电 {tot:.1f}%；单楼估算范围 {min(est):.1f}% ~ {max(est):.1f}%")
pre = D[D.building_id.isin(retro) & (D.timestamp.dt.year == 2026) & (D.timestamp < "2026-07-01")]
p_pre = predict(m_main, pre, F_ALL)
print(f"   对照：同 6 栋 2026 上半年（未改造）'预测-实测'偏差 {100*(p_pre.sum()-pre.meter_reading.sum())/p_pre.sum():+.1f}%  ← 模型自身偏差，估算节电时要扣掉/报告不确定度")

# ---------------- 6. 图 ----------------
b0 = int(bld[(bld.primary_use == "Office") & (bld.site_id == 0) & ~bld.building_id.isin(retro)].building_id.iloc[0])
wk = (test.building_id == b0) & (test.timestamp >= "2026-08-03") & (test.timestamp < "2026-08-10")
wk_tz = (te_b.building_id == b0) & (te_b.timestamp >= "2026-08-03") & (te_b.timestamp < "2026-08-10")
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(test.timestamp[wk], test.meter_reading[wk], "k-", lw=1.5, label="measured")
ax.plot(test.timestamp[wk], p_main[wk.values], "C0-", lw=1.2, label="LightGBM (tz aligned)")
ax.plot(te_b.timestamp[wk_tz], p_tz[wk_tz.values], "C3--", lw=1.0, label="LightGBM (weather tz NOT aligned)")
ax.plot(test.timestamp[wk], p_prof[wk.values], "C2:", lw=1.2, label="profile baseline")
ax.set_ylabel("kWh"); ax.set_title(f"Building {b0} (Office, site 0, UTC+8), week of 2026-08-03 (synthetic)")
ax.legend(fontsize=8, ncol=2); fig.tight_layout(); fig.savefig("fig_week_profile.png", dpi=120)

fig, ax = plt.subplots(figsize=(10, 3.6))
dd = post.assign(p=p_post).groupby(post.timestamp.dt.date)[["meter_reading", "p"]].sum()
pp = pre.assign(p=p_pre).groupby(pre.timestamp.dt.date)[["meter_reading", "p"]].sum()
allp = pd.concat([pp, dd]); allp.index = pd.to_datetime(allp.index)
ax.plot(allp.index, allp.p/1000, "C0-", lw=1, label="counterfactual baseline (model trained on 2025)")
ax.plot(allp.index, allp.meter_reading/1000, "k-", lw=0.8, alpha=0.8, label="measured")
ax.axvline(pd.Timestamp("2026-07-01"), color="C3", ls="--"); ax.text(pd.Timestamp("2026-07-04"), ax.get_ylim()[1]*0.95, "retrofit", color="C3")
ax.set_ylabel("MWh / day (6 buildings)"); ax.set_title("M&V with a gradient-boosting baseline (synthetic, true saving 15%)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("fig_mv_savings.png", dpi=120)
print(f"\n图已保存：fig_week_profile.png, fig_mv_savings.png；总用时 {time.time()-t0:.1f} s")
