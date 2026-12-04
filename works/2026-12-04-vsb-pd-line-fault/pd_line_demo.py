"""架空线局部放电（PD）检测教学演示：合成 "VSB 风格" 三相高频电压信号。

全部数据由本脚本按简化模型合成，不下载、不使用 VSB/Kaggle 原始数据。
依赖：numpy、scipy、scikit-learn。运行：python pd_line_demo.py
"""
import time
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.stats import kurtosis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_predict, train_test_split
from sklearn.metrics import matthews_corrcoef, accuracy_score, precision_score, recall_score, f1_score

SEED = 20261204
rng = np.random.default_rng(SEED)
N_MEAS = 1500          # 测量次数（每次三相）
L = 20000              # 每条信号点数 = 一个 50 Hz 工频周期（20 ms → 等效 1 MHz 采样；VSB 原始为 40 MHz、80 万点）
P_FAULT = 0.06         # 线路"有损伤"的测量比例
t = np.arange(L) / L   # 0..1 个周期
SOS = butter(4, 0.01, btype="highpass", output="sos")  # 截止 ≈ 5 kHz，等效滤掉工频及低次谐波


def pulse(width, osc, polarity):
    n = int(6 * width) + 4
    k = np.arange(n)
    return polarity * np.exp(-k / width) * np.cos(2 * np.pi * k / osc)


def synth_measurement(faulty):
    """返回 (3, L) 信号、每相标签。线路级共享：噪声水平、窄带射频干扰、对称脉冲对干扰强度。"""
    sigma = rng.uniform(1.0, 3.0)
    rfi_f, rfi_a = rng.uniform(800, 3000), rng.uniform(0, 1.5) * sigma
    lam_pair = rng.uniform(0, 25)
    if faulty:
        k = rng.choice([1, 2, 3], p=[0.25, 0.25, 0.5])   # 损伤线路：1~3 相有 PD
        pd_phases = set(rng.choice(3, size=k, replace=False))
        lam_pd = rng.uniform(4, 40)
        pd_amp = rng.uniform(4, 12) * sigma
    labels, sigs = [], []
    for ph in range(3):
        phi = -2 * np.pi * ph / 3
        x = 20 * sigma * np.sin(2 * np.pi * t + phi) + rng.normal(0, 3 * sigma)  # 工频 + 直流偏置
        x += rng.normal(0, sigma, L) + rfi_a * np.sin(2 * np.pi * rfi_f * t + rng.uniform(0, 6.3))
        # 干扰 1：对称脉冲对（正负极性成对出现，相位上均匀分布）
        for _ in range(rng.poisson(lam_pair)):
            p0 = rng.integers(0, L - 100); a = rng.lognormal(np.log(6 * sigma), 0.4)
            s = pulse(rng.uniform(2, 4), rng.uniform(6, 10), 1.0) * a
            x[p0:p0 + len(s)] += s
            p1 = p0 + rng.integers(5, 25)
            x[p1:p1 + len(s)] -= s * rng.uniform(0.8, 1.1)
        # 干扰 2：零星单个随机脉冲
        for _ in range(rng.poisson(2)):
            p0 = rng.integers(0, L - 60); s = pulse(3, 8, rng.choice([-1, 1])) * rng.lognormal(np.log(6 * sigma), 0.5)
            x[p0:p0 + len(s)] += s
        y = int(faulty and ph in pd_phases)
        if y:
            # PD：集中在本相电压上升的两个象限（0~90°、180~270°），同一象限内极性一致
            for _ in range(max(1, rng.poisson(lam_pd))):
                q = rng.choice([0, 2]); ang = rng.uniform(0.0, 0.25) + 0.25 * q
                pos = int(((ang - phi / (2 * np.pi)) % 1.0) * L) % (L - 60)
                pol = 1.0 if q == 0 else -1.0
                s = pulse(rng.uniform(2, 5), rng.uniform(6, 12), pol) * rng.lognormal(np.log(pd_amp), 0.5)
                x[pos:pos + len(s)] += s
        sigs.append(x); labels.append(y)
    return np.array(sigs), labels


def features(x, ph):
    hp = sosfiltfilt(SOS, x)
    noise = np.median(np.abs(hp)) / 0.6745
    z = hp / noise
    pk, prop = find_peaks(np.abs(z), height=5, distance=10)
    h = prop["peak_heights"]; sgn = np.sign(z[pk])
    # 对称脉冲对剔除：30 点内出现异号、幅值相近的峰，则两者都视为干扰
    keep = np.ones(len(pk), bool)
    for i in range(len(pk) - 1):
        j = i + 1
        if pk[j] - pk[i] < 30 and sgn[i] != sgn[j] and 0.6 < h[j] / h[i] < 1.6:
            keep[i] = keep[j] = False
    pk2, h2, s2 = pk[keep], h[keep], sgn[keep]
    phi = -ph / 3.0
    ang = ((pk2 / L) + phi) % 1.0                       # 相对本相电压的相位（周期分数）
    rising = ((ang < 0.25) | ((ang >= 0.5) & (ang < 0.75)))
    n_r, n_f = rising.sum(), (~rising).sum()
    q1 = (ang < 0.25); q3 = (ang >= 0.5) & (ang < 0.75)
    pol_cons = (np.abs(s2[q1].sum()) + np.abs(s2[q3].sum())) / max(1, q1.sum() + q3.sum())
    return [
        np.log1p(len(pk)), np.log1p(len(pk2)), np.log1p(n_r), np.log1p(n_f),
        (n_r + 1) / (n_f + 1), pol_cons,
        h.max() if len(h) else 0.0, np.median(h2) if len(h2) else 0.0,
        np.log1p((h2[rising] ** 2).sum()) if len(h2) else 0.0,
        kurtosis(hp), np.log(noise),
    ]


FEAT_NAMES = ["n_peaks", "n_peaks_after_pair_rm", "n_rising_quadrant", "n_falling_quadrant",
              "rising_falling_ratio", "polarity_consistency", "max_peak_z", "median_peak_z_kept",
              "energy_rising", "kurtosis", "log_noise"]


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    m = [matthews_corrcoef(y, p >= g) for g in grid]
    return grid[int(np.argmax(m))], max(m)


def report(name, y, yhat):
    print(f"{name:<38s} MCC={matthews_corrcoef(y, yhat):.3f}  Acc={accuracy_score(y, yhat):.3f}  "
          f"P={precision_score(y, yhat, zero_division=0):.3f}  R={recall_score(y, yhat):.3f}  F1={f1_score(y, yhat):.3f}")


def main():
    t0 = time.time()
    meas_fault = rng.random(N_MEAS) < P_FAULT
    X, Y, G, PH = [], [], [], []
    for m in range(N_MEAS):
        s, lab = synth_measurement(meas_fault[m])
        for ph in range(3):
            X.append(features(s[ph], ph)); Y.append(lab[ph]); G.append(m); PH.append(ph)
    X, Y, G, PH = map(np.array, (X, Y, G, PH))
    print(f"合成完成：{N_MEAS} 次测量 × 3 相 = {len(Y)} 条信号，每条 {L} 点；PD 信号 {Y.sum()} 条（{Y.mean():.2%}），"
          f"损伤测量 {meas_fault.sum()} 次；用时 {time.time() - t0:.1f}s")

    # —— 按测量 ID 分组划分（同一次测量的三相不能一半在训练、一半在测试）——
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(X, Y, G))
    print(f"训练 {len(tr)} 条（PD {Y[tr].sum()}），测试 {len(te)} 条（PD {Y[te].sum()}）\n")
    yte = Y[te]

    print("== 信号级（每相单独判断），测试集 ==")
    report("全判无 PD（多数类）", yte, np.zeros_like(yte))
    # 单阈值基线：高通后最大峰值 z 分数，阈值在训练集上按 MCC 选
    mx = X[:, FEAT_NAMES.index("max_peak_z")]
    grid = np.quantile(mx[tr], np.linspace(0.5, 0.995, 200))
    thr = grid[int(np.argmax([matthews_corrcoef(Y[tr], mx[tr] >= g) for g in grid]))]
    report(f"单阈值：最大峰 z ≥ {thr:.1f}", yte, (mx[te] >= thr).astype(int))

    models = {
        "逻辑回归（11 特征，class_weight=balanced）": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "梯度提升树（11 特征）": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0),
    }
    probs = {}
    for name, mdl in models.items():
        # 阈值：训练集内 5 折分组交叉验证的袋外概率上选 MCC 最优阈值
        oof = cross_val_predict(mdl, X[tr], Y[tr], groups=G[tr], cv=GroupKFold(5), method="predict_proba")[:, 1]
        th, _ = best_threshold(Y[tr], oof)
        mdl.fit(X[tr], Y[tr]); p = mdl.predict_proba(X[te])[:, 1]; probs[name] = p
        report(f"{name} @0.5", yte, (p >= 0.5).astype(int))
        report(f"{name} @CV阈值{th:.2f}", yte, (p >= th).astype(int))

    gb = models["梯度提升树（11 特征）"]
    # 消融：去掉"对称脉冲对剔除"与"相位象限"相关特征，只留原始峰值统计
    raw_idx = [FEAT_NAMES.index(n) for n in ["n_peaks", "max_peak_z", "kurtosis", "log_noise"]]
    gb_raw = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    oof = cross_val_predict(gb_raw, X[tr][:, raw_idx], Y[tr], groups=G[tr], cv=GroupKFold(5), method="predict_proba")[:, 1]
    th_raw, _ = best_threshold(Y[tr], oof)
    gb_raw.fit(X[tr][:, raw_idx], Y[tr])
    report(f"消融：梯度提升仅 4 个原始统计 @CV阈值{th_raw:.2f}", yte, (gb_raw.predict_proba(X[te][:, raw_idx])[:, 1] >= th_raw).astype(int))

    print("\n== 测量级（线路是否损伤 = 任一相判 PD），测试集 ==")
    p = probs["梯度提升树（11 特征）"]
    gte = G[te]; ug = np.unique(gte)
    ym = np.array([Y[te][gte == g].max() for g in ug])
    oof = cross_val_predict(gb, X[tr], Y[tr], groups=G[tr], cv=GroupKFold(5), method="predict_proba")[:, 1]
    gtr = G[tr]; ugtr = np.unique(gtr)
    ym_tr = np.array([Y[tr][gtr == g].max() for g in ugtr])
    for agg_name, agg in [("max(三相概率)", np.max), ("mean(三相概率)", np.mean)]:
        s_tr = np.array([agg(oof[gtr == g]) for g in ugtr])
        th, _ = best_threshold(ym_tr, s_tr)
        s_te = np.array([agg(p[gte == g]) for g in ug])
        report(f"梯度提升 {agg_name} @CV阈值{th:.2f}", ym, (s_te >= th).astype(int))
    print(f"（测试集测量 {len(ug)} 次，其中损伤 {ym.sum()} 次）")

    print("\n== 划分方式对照：随机按信号划分 vs 按测量分组划分（梯度提升 @0.5，各 5 次重复）==")
    for split_name in ["随机按信号划分", "按测量分组划分"]:
        ms = []
        for r in range(5):
            if split_name.startswith("随机"):
                a, b = train_test_split(np.arange(len(Y)), test_size=0.3, random_state=r, stratify=Y)
            else:
                a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=r).split(X, Y, G))
            m_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[a], Y[a])
            ms.append(matthews_corrcoef(Y[b], m_.predict(X[b])))
        print(f"{split_name:<12s} MCC 均值 {np.mean(ms):.3f} ± {np.std(ms):.3f}  ({', '.join(f'{v:.3f}' for v in ms)})")

    print("\n== 逻辑回归标准化系数（看哪些物理特征在起作用）==")
    lr = models["逻辑回归（11 特征，class_weight=balanced）"][-1]
    for n, c in sorted(zip(FEAT_NAMES, lr.coef_[0]), key=lambda z: -abs(z[1])):
        print(f"  {n:<24s} {c:+.2f}")
    print(f"\n总用时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
