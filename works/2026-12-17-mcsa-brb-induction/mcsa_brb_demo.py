# -*- coding: utf-8 -*-
"""
感应电机断条故障 MCSA（定子电流特征分析）：教学演示（数据全部由脚本合成，不下载任何外部数据）
场景：仿 LIAS MCSA-DC 试验台的 400 V / 50 Hz / 1.1 kW / 4 极（额定 1425 rpm）感应电机，
      健康 / 1 根断条 / 2 根断条，负载 10%~100%，每个工况 10 次重复，每次 12 s 定子电流
内容：① 频谱上的 (1±2s)f 边频；② 加窗与记录长度对轻载可分性的影响；
      ③ 按"记录"切分的三种场景（同工况 / 负载内插 / 负载外推）下阈值规则与浅层分类器的对比；
      ④ 负载转矩振荡造成的"假边频"误报
依赖：numpy, scipy, scikit-learn, matplotlib
运行：python mcsa_brb_demo.py      （约 10–30 s，输出两张 PNG）
"""
import time, platform, warnings
import numpy as np, scipy, sklearn, matplotlib
from scipy.signal import butter, lfilter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
T0 = time.time()
SEED = 2026
rng = np.random.default_rng(SEED)
print(f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
      f"sklearn {sklearn.__version__} | matplotlib {matplotlib.__version__}")

# ---------------- 1. 电机与信号模型（全部为教学设定） ----------------
FS, DUR = 1000.0, 12.0                   # 采样 1 kHz，每条记录 12 s（取后 10 s 稳态分析）
F0, P_PAIRS, S_RATED = 50.0, 2, 0.05     # 50 Hz，4 极（同步 1500 rpm），额定转差 0.05（1425 rpm）
IM, IR = 1.4, 2.2                        # 励磁电流、额定负载下转子折算电流（A，峰值意义下的示意量）
K_BAR = 0.0075                           # 每根断条引起的 (1-2s)f 边频幅值 / 转子电流（设定）
LOADS = np.array([0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00])
BARS = [0, 1, 2]
REPS = 10
t = np.arange(int(FS * DUR)) / FS
b_lp, a_lp = butter(2, 3.0 / (FS / 2))   # 电源电压慢波动（闪变）用的低通

def synth(n_bar, load, osc=None):
    """返回 (定子电流 a 相, 测得转速 rpm, 真实转差)。osc=(频率 Hz, 调制深度) 表示负载转矩振荡。"""
    f = F0 + rng.normal(0, 0.03)                         # 电网频率小漂移
    s = S_RATED * load * (1 + rng.normal(0, 0.03))       # 转差 ≈ 正比于负载
    i1 = np.hypot(IM, IR * load)                         # 基波幅值
    ir = IR * load                                       # 转子电流（边频幅值正比于它）
    # 健康电机也有固有不对称（铸造、偏心等），每条记录不同
    a_h = ir * np.exp(rng.normal(np.log(0.0012), 0.35)) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    lsb = abs(a_h + ir * K_BAR * n_bar)
    usb = lsb * rng.uniform(0.45, 0.75)                  # 上边频受转速波动影响，通常小于下边频
    ph = rng.uniform(0, 2 * np.pi, 8)
    am = lfilter(b_lp, a_lp, rng.normal(0, 0.03, t.size)) # 基波幅值慢波动 → 基波两侧"裙边"
    x = i1 * (1 + am) * np.cos(2 * np.pi * f * t + ph[0])
    x += lsb * np.cos(2 * np.pi * (1 - 2 * s) * f * t + ph[1])
    x += usb * np.cos(2 * np.pi * (1 + 2 * s) * f * t + ph[2])
    x += 0.25 * lsb * np.cos(2 * np.pi * (1 - 4 * s) * f * t + ph[3])   # 高阶边频
    x += i1 * (0.03 * np.cos(2 * np.pi * 5 * f * t + ph[4]) + 0.018 * np.cos(2 * np.pi * 7 * f * t + ph[5]))
    if osc is not None:                                  # 负载转矩振荡：f ± f_osc 对称边频（与转差无关）
        fo, m = osc
        x += m * i1 * (np.cos(2 * np.pi * (f - fo) * t + ph[6]) + np.cos(2 * np.pi * (f + fo) * t + ph[7]))
    x += rng.normal(0, 0.004, t.size)                    # 量测噪声
    rpm = 60 * f / P_PAIRS * (1 - s) + rng.normal(0, 1.0)   # 转速计 ±1 rpm 量级误差
    return x, rpm, s

def spectrum(x, T, win="hann"):
    seg = x[-int(T * FS):]
    w = np.hanning(seg.size) if win == "hann" else np.ones(seg.size)
    nfft = 1 << int(np.ceil(np.log2(seg.size * 8)))      # 补零到 8 倍，只为画图/找峰更平滑（分辨率仍由 T 决定）
    X = np.abs(np.fft.rfft(seg * w, nfft)) * 2 / w.sum()
    fr = np.fft.rfftfreq(nfft, 1 / FS)
    return fr, X

def features(x, rpm, T=10.0, win="hann"):
    fr, X = spectrum(x, T, win)
    band = (fr > 45) & (fr < 55)
    k = np.argmax(np.where(band, X, 0)); f_est, a1 = fr[k], X[k]
    s_meas = 1 - rpm / (60 * f_est / P_PAIRS)            # 转差来自转速计
    s_meas = max(s_meas, 1e-4)
    def peak_db(fc, tol=0.08):
        m = (fr > fc - tol) & (fr < fc + tol)
        return 20 * np.log10(X[m].max() / a1)
    lsb = peak_db((1 - 2 * s_meas) * f_est); usb = peak_db((1 + 2 * s_meas) * f_est)
    fixed = [20 * np.log10(np.interp(f_est + d, fr, X) / a1) for d in np.r_[-6:-0.4:0.5, 0.5:6.1:0.5]]
    return dict(lsb=lsb, usb=usb, s_meas=s_meas, f=f_est, fixed=np.array(fixed))

# ---------------- 2. 生成数据集 ----------------
recs = []
for nb in BARS:
    for L in LOADS:
        for r in range(REPS):
            x, rpm, s = synth(nb, L)
            recs.append(dict(nb=nb, load=L, rep=r, x=x, rpm=rpm, s=s))
print(f"记录数 {len(recs)} = {len(BARS)} 类 × {len(LOADS)} 个负载 × {REPS} 次重复；每条 {DUR:.0f} s @ {FS:.0f} Hz")
print("负载率与真实转差、2sf：" + "；".join(
    f"{L:.0%}: s={S_RATED*L:.4f}, 2sf={2*S_RATED*L*F0:.2f} Hz" for L in LOADS))
for rc in recs:
    rc.update(features(rc["x"], rc["rpm"]))
nb_arr = np.array([rc["nb"] for rc in recs]); ld_arr = np.array([rc["load"] for rc in recs])
rep_arr = np.array([rc["rep"] for rc in recs])
LSB = np.array([rc["lsb"] for rc in recs]); USB = np.array([rc["usb"] for rc in recs])
SM = np.array([rc["s_meas"] for rc in recs]); S_TRUE = np.array([rc["s"] for rc in recs]); FIX = np.vstack([rc["fixed"] for rc in recs])

# ---------------- 3. 结果 1：各负载下 (1-2s)f 下边频幅值（dB，相对基波），T=10 s Hann ----------------
print("\n[表1] (1-2s)f 下边频幅值，dB rel. 基波（T=10 s，Hann 窗；10 次重复的均值 ± 标准差）")
print("负载    健康              1 根断条          2 根断条          2根-健康差")
for L in LOADS:
    row = []
    for nb in BARS:
        v = LSB[(nb_arr == nb) & (ld_arr == L)]
        row.append(f"{v.mean():6.1f} ± {v.std():4.1f}   ")
    d = LSB[(nb_arr == 2) & (ld_arr == L)].mean() - LSB[(nb_arr == 0) & (ld_arr == L)].mean()
    print(f"{L:4.0%}  " + "".join(row) + f"{d:5.1f} dB")
print(f"转差估计误差（转速计 + 频谱估计电网频率）：均值 {np.mean(SM - S_TRUE)*1e4:+.2f}e-4，"
      f"标准差 {np.std(SM - S_TRUE)*1e4:.2f}e-4（对应 2sf 误差标准差 {np.std(2*(SM-S_TRUE)*F0):.3f} Hz）")

# ---------------- 4. 结果 2：记录长度与窗函数 → 不同负载下健康 vs 2 根断条的对比度 ----------------
print("\n[表2] 2 根断条与健康的下边频均值差（dB），不同分析长度 T 与窗函数")
cfgs = [(1.0, "hann"), (2.0, "hann"), (4.0, "hann"), (10.0, "hann"), (10.0, "rect")]
contrast = {}
for T, win in cfgs:
    vals = []
    for L in LOADS:
        lh = [features(rc["x"], rc["rpm"], T, win)["lsb"] for rc in recs if rc["load"] == L and rc["nb"] == 0]
        l2 = [features(rc["x"], rc["rpm"], T, win)["lsb"] for rc in recs if rc["load"] == L and rc["nb"] == 2]
        vals.append(np.mean(l2) - np.mean(lh))
    contrast[(T, win)] = vals
print("T/窗        " + "  ".join(f"{L:>5.0%}" for L in LOADS))
for (T, win), v in contrast.items():
    print(f"{T:4.0f} s {win:5s} " + "  ".join(f"{x:5.1f}" for x in v))
print("频率分辨率 1/T：" + "、".join(f"T={T:.0f} s → {1/T:.2f} Hz" for T in [1, 2, 4, 10]))

# ---------------- 5. 结果 3：按记录切分的三种场景 × 四种方法（3 类：0/1/2 根断条） ----------------
def thr_rule(tr, te):
    """经典规则：只看下边频 dB，两个阈值（在训练集上网格搜索使准确率最高）"""
    grid = np.linspace(-80, -20, 241); best = (-1, 0, 0)
    for i, a in enumerate(grid):
        for b in grid[i + 1:]:
            acc = np.mean(np.digitize(LSB[tr], [a, b]) == nb_arr[tr])
            if acc > best[0]: best = (acc, a, b)
    return np.digitize(LSB[te], [best[1], best[2]]), best[1:]

def norm_lsb():
    """物理归一化：边频/基波 ≈ K·n·IR·L / hypot(IM, IR·L)，用转差代替负载率把负载影响除掉"""
    Lh = SM / S_RATED
    return LSB - 20 * np.log10(IR * Lh / np.hypot(IM, IR * Lh))

LSBN = norm_lsb()
methods = {
    "R  阈值规则（下边频 dB）": None,
    "L  逻辑回归[下/上边频 dB, 转差]": lambda: np.c_[LSB, USB, SM],
    "N  逻辑回归[归一化下边频, 转差]": lambda: np.c_[LSBN, SM],
    "F  随机森林[固定频点频谱 24 维]": lambda: FIX,
    "S  随机森林[下/上边频, 转差]": lambda: np.c_[LSB, USB, SM],
}
scen = {
    "同工况（重复 1–7 训练，8–10 测试）": (rep_arr < 7, rep_arr >= 7),
    "负载内插（训练 10/40/70/100%，测试 25/55/85%）": (np.isin(ld_arr, [0.10, 0.40, 0.70, 1.00]), np.isin(ld_arr, [0.25, 0.55, 0.85])),
    "负载外推·高→低（训练 ≥55%，测试 ≤40%）": (ld_arr >= 0.55, ld_arr <= 0.40),
    "负载外推·低→高（训练 ≤40%，测试 ≥55%）": (ld_arr <= 0.40, ld_arr >= 0.55),
}
print("\n[表3] 记录级 3 分类准确率（0/1/2 根断条；每条记录整体只属于一个集合）")
res = {}
for sn, (tr, te) in scen.items():
    tr, te = np.where(tr)[0], np.where(te)[0]
    print(f"-- {sn}：训练 {len(tr)} 条，测试 {len(te)} 条")
    for mn, fx in methods.items():
        if fx is None:
            pred, th = thr_rule(tr, te); extra = f"   阈值 {th[0]:.2f} / {th[1]:.2f} dB"
        else:
            X = fx()
            mdl = (make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=2000)) if mn[0] in "LN"
                   else RandomForestClassifier(300, random_state=SEED, min_samples_leaf=2))
            mdl.fit(X[tr], nb_arr[tr]); pred = mdl.predict(X[te]); extra = ""
        acc = np.mean(pred == nb_arr[te])
        det = np.mean((pred[nb_arr[te] > 0] > 0)); fa = np.mean(pred[nb_arr[te] == 0] > 0)
        res[(sn, mn)] = acc
        if sn.startswith("同工况") and mn[0] in "RS":
            print("      按负载：" + " ".join(f"{L:.0%}:{np.mean(pred[ld_arr[te]==L]==nb_arr[te][ld_arr[te]==L]):.2f}" for L in LOADS))
            h = nb_arr[te] == 0
            print("      健康误报按负载（每个负载 3 条健康记录）：" + " ".join(f"{L:.0%}:{int(np.sum(pred[h & (ld_arr[te]==L)] > 0))}" for L in LOADS))
        print(f"   {mn:30s} 准确率 {acc:.3f} | 有故障检出率 {det:.3f} | 健康误报率 {fa:.3f}{extra}")
# 外推高→低时按负载拆开
tr, te = np.where(ld_arr >= 0.55)[0], np.where(ld_arr <= 0.40)[0]
pr, _ = thr_rule(tr, te)
mdl = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=2000)).fit(np.c_[LSBN, SM][tr], nb_arr[tr])
pn = mdl.predict(np.c_[LSBN, SM][te])
print("   外推高→低按负载拆分（R 阈值规则 / N 归一化逻辑回归）：" + "；".join(
    f"{L:.0%}: {np.mean(pr[ld_arr[te]==L]==nb_arr[te][ld_arr[te]==L]):.2f} / {np.mean(pn[ld_arr[te]==L]==nb_arr[te][ld_arr[te]==L]):.2f}"
    for L in [0.10, 0.25, 0.40]))

# ---------------- 6. 结果 4：负载转矩振荡造成的"假边频" ----------------
print("\n[表4] 健康电机 + 负载转矩振荡（调制深度 0.6%），满载；用同工况场景训练的阈值规则判断")
tr = np.where(rep_arr < 7)[0]
_, (ta, tb) = thr_rule(tr, tr)
s_full = S_RATED * 1.0
print(f"   满载 2sf ≈ {2*s_full*F0:.2f} Hz；阈值规则：下边频 > {ta:.2f} dB 判为故障")
for fo in [1.0, 3.0, 4.5, 5.0, 5.5, 8.0]:
    alarms = []; lsbs = []
    for _ in range(20):
        x, rpm, s = synth(0, 1.0, osc=(fo, 0.006))
        ft = features(x, rpm); lsbs.append(ft["lsb"]); alarms.append(ft["lsb"] > ta)
    print(f"   f_osc = {fo:3.1f} Hz：下边频均值 {np.mean(lsbs):6.1f} dB，误报 {np.sum(alarms):2d}/20")
# 区分方法：换一个负载点再测，断条边频随转差移动，振荡边频频率不变
print("   区分：同一台机在 100% 与 70% 负载各测一次，看 f - 峰值频率：")
for name, nb, osc in [("2 根断条", 2, None), ("健康+5 Hz 振荡", 0, (5.0, 0.006))]:
    offs = []
    for L in [1.0, 0.7]:
        x, rpm, s = synth(nb, L, osc=osc)
        fr, X = spectrum(x, 10.0)
        k1 = np.argmax(np.where((fr > 45) & (fr < 55), X, 0))
        m = (fr > fr[k1] - 7) & (fr < fr[k1] - 1.5)
        offs.append(fr[k1] - fr[m][np.argmax(X[m])])
    print(f"   {name:14s}：100% 负载 {offs[0]:.2f} Hz，70% 负载 {offs[1]:.2f} Hz")

# ---------------- 7. 画图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, L in zip(axes, [1.0, 0.25]):
    for nb, c in zip(BARS, ["tab:green", "tab:orange", "tab:red"]):
        rc = next(r for r in recs if r["nb"] == nb and r["load"] == L and r["rep"] == 0)
        fr, X = spectrum(rc["x"], 10.0)
        a1 = X[(fr > 45) & (fr < 55)].max()
        ax.plot(fr, 20 * np.log10(X / a1 + 1e-12), color=c, lw=0.9, label=f"{nb} broken bar(s)")
    ax.axvline(F0 * (1 - 2 * S_RATED * L), color="k", ls=":", lw=0.8)
    ax.axvline(F0 * (1 + 2 * S_RATED * L), color="k", ls=":", lw=0.8)
    ax.set_xlim(40, 60); ax.set_ylim(-100, 5)
    ax.set_title(f"Load {L:.0%}: (1±2s)f = {F0*(1-2*S_RATED*L):.2f} / {F0*(1+2*S_RATED*L):.2f} Hz (T=10 s, Hann)")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("dB rel. fundamental"); ax.legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.savefig("fig_spectrum.png", dpi=130); plt.close()

plt.figure(figsize=(6.4, 4.2))
for (T, win), v in contrast.items():
    plt.plot(LOADS * 100, v, marker="o", label=f"T={T:.0f} s, {win}")
plt.axhline(0, color="k", lw=0.6)
plt.xlabel("Load (%)"); plt.ylabel("LSB contrast: 2 bars - healthy (dB)")
plt.title("Sideband contrast vs load and window length"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("fig_contrast_vs_load.png", dpi=130); plt.close()
print(f"\n已保存 fig_spectrum.png、fig_contrast_vs_load.png；总耗时 {time.time()-T0:.1f} s")
