#!/usr/bin/env python3
"""低压串联电弧故障检测：IAED 公开电流波形 + 时频统计特征 + 浅层分类器（2026-12-21 教辅演示）

数据：Intever Public Database for Arcing Event Detection (IAED)，IEEE DataPort DOI 10.21227/j9eg-mz75，
      GitHub https://github.com/inteverdata/IAED （CC BY）。使用高分辨率子集
      10000_recorder/single-load（10 kHz，16 bit 记录仪），6 种单一家用电器。
      脚本不向仓库写入任何原始数据；若本地没有数据，会下载并缓存在脚本目录下的 iaed_cache/。

依赖：numpy, scipy, scikit-learn, matplotlib
运行：python arc_fault_demo.py   （可用环境变量 IAED_DIR 指向已解压的 InteverArcingDataSet-release1.0）
"""
import glob
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
from scipy.stats import kurtosis

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["axes.unicode_minus"] = False
for font in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]:
    if font in matplotlib.font_manager.get_font_names() or font == "DejaVu Sans":
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        break

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
FS = 10000          # 10000_recorder 子集采样率 10 kHz
SPC = FS // 50      # 每工频周期 200 点
W = 5 * SPC         # 分析窗口 5 个周期 = 0.1 s = 1000 点
GUARD = 0.5         # 标注事件时刻前后各剔除 0.5 s（避免过渡窗口标签含糊）
SEED = 0

CN = {
    "electricoven_m1": "电烤箱",
    "inductioncooker_m1": "电磁炉",
    "kettle01_m1": "电水壶",
    "microwaveoven_m1": "微波炉",
    "refrigerator_m1": "冰箱",
    "ricecooker_m1": "电饭煲",
}
FEATS = ["shoulder", "flat_diff", "hf_ratio", "interharm", "kurt_diff",
         "crest", "peak_cv", "rms_cv", "zc_slope", "centroid"]
FEAT_CN = {
    "shoulder": "平肩占比", "flat_diff": "差分平坦占比", "hf_ratio": "高频能量比",
    "interharm": "间谐波占比", "kurt_diff": "差分峭度", "crest": "波峰因数",
    "peak_cv": "半周峰值变异", "rms_cv": "逐周RMS变异", "zc_slope": "过零点斜率",
    "centroid": "谱重心",
}


# ----------------------------------------------------------------------------- 数据
def find_data():
    cands = [os.environ.get("IAED_DIR"),
             os.path.join(HERE, "iaed_cache", "InteverArcingDataSet-release1.0"),
             os.path.join(HERE, "InteverArcingDataSet-release1.0")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "10000_recorder", "single-load")):
            return c
    cache = os.path.join(HERE, "iaed_cache")
    os.makedirs(cache, exist_ok=True)
    parts = []
    base = "https://github.com/inteverdata/IAED/raw/master/InteverArcingDataSet-release1.0.zip."
    for k in range(1, 40):
        p = os.path.join(cache, "part.%03d" % k)
        if not os.path.exists(p):
            print("下载 IAED 分卷 %03d/039 ..." % k, file=sys.stderr)
            urllib.request.urlretrieve(base + "%03d" % k, p)
        parts.append(p)
    zpath = os.path.join(cache, "iaed.zip")
    with open(zpath, "wb") as out:
        for p in parts:
            with open(p, "rb") as fh:
                out.write(fh.read())
    with zipfile.ZipFile(zpath) as zf:
        members = [m for m in zf.namelist() if "/10000_recorder/single-load/" in m]
        zf.extractall(cache, members=members)
    return os.path.join(cache, "InteverArcingDataSet-release1.0")


def load_ui(path):
    rows, bad = [], 0
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 2:
                bad += 1
                continue
            try:
                rows.append((float(p[0]), float(p[1])))
            except ValueError:
                bad += 1
    return np.asarray(rows), bad


# ----------------------------------------------------------------------------- 特征
def features(X):
    """X: (n, W) 电流窗口。形状特征先按窗口 RMS 归一化，削弱负载功率大小的影响。"""
    n = X.shape[0]
    rms = np.sqrt((X ** 2).mean(1)) + 1e-12
    Z = X / rms[:, None]
    peak = np.percentile(np.abs(Z), 99.5, axis=1)
    # 平肩：归一化电流接近 0 的采样点占比（串联电弧在电流过零后熄灭，要等电压重新升高才重燃）
    shoulder = np.mean(np.abs(Z) < 0.10 * peak[:, None], axis=1)
    d = np.diff(Z, axis=1)
    ad = np.abs(d)
    flat = np.mean(ad < 0.05 * np.median(ad, axis=1)[:, None], axis=1)
    F = np.abs(np.fft.rfft(Z * np.hanning(W)[None, :], axis=1)) ** 2
    fr = np.fft.rfftfreq(W, 1 / FS)
    tot = F[:, fr >= 20].sum(1) + 1e-12
    hf = F[:, fr >= 1000].sum(1) / tot
    harm = np.zeros(len(fr), bool)
    for h in range(1, 20):
        harm |= np.abs(fr - 50 * h) <= 10
    low = (fr >= 20) & (fr < 1000)
    inter = F[:, low & ~harm].sum(1) / (F[:, low].sum(1) + 1e-12)
    kd = kurtosis(d, axis=1)
    crest = np.max(np.abs(Z), axis=1)
    pk = np.abs(X).reshape(n, 2 * W // SPC, SPC // 2).max(2)   # 每半周峰值
    peak_cv = pk.std(1) / (pk.mean(1) + 1e-12)
    cyc = np.sqrt((X.reshape(n, W // SPC, SPC) ** 2).mean(2))  # 每周期 RMS
    rms_cv = cyc.std(1) / (cyc.mean(1) + 1e-12)
    sgn = np.sign(Z[:, :-1] * Z[:, 1:]) < 0
    zcs = np.array([np.median(ad[k][sgn[k]]) if sgn[k].any() else 0.0 for k in range(n)])
    cen = (F * fr[None, :]).sum(1) / (F.sum(1) + 1e-12)
    return np.column_stack([shoulder, flat, hf, inter, kd, crest, peak_cv, rms_cv, zcs, cen]), rms


def align_zc(u, s):
    """把起点移到电压由负到正的过零点，便于对比正常与燃弧波形的相位。"""
    for k in range(s, s + 2 * SPC):
        if u[k] < 0 <= u[k + 1]:
            return k
    return s


def build_dataset(root):
    recs = {}
    rows = []
    pat = os.path.join(root, "10000_recorder", "single-load", "*") + os.sep
    for d in sorted(glob.glob(pat)):
        name = os.path.basename(d.rstrip(os.sep))
        T = np.loadtxt(glob.glob(os.path.join(d, "time_format*.txt"))[0])
        a, bad = load_ui(os.path.join(d, "001UI.txt"))
        i = a[:, 1]
        n = len(i) // W
        X = i[: n * W].reshape(n, W)
        tc = (np.arange(n) + 0.5) * W / FS
        lab = np.zeros(n, int)
        for s, e in [(T[2], T[3]), (T[4], T[5])]:
            lab[(tc >= s) & (tc < e)] = 1
        guard = np.zeros(n, bool)
        for ev in T[1:7]:
            guard |= np.abs(tc - ev) < GUARD
        F, rms = features(X)
        ref = np.percentile(rms, 90)
        on = rms > 0.3 * ref
        keep = (~guard) & on
        recs[name] = dict(t=np.arange(len(i)) / FS, u=a[:, 0], i=i, ann=T, bad=bad,
                          n_win=n, rms=rms, tc=tc, lab=lab, keep=keep)
        for k in np.where(keep)[0]:
            rows.append((name, tc[k], lab[k], F[k]))
    names = np.array([r[0] for r in rows])
    tc = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    Xf = np.array([r[3] for r in rows])
    return recs, names, tc, y, Xf


# ----------------------------------------------------------------------------- 评价
def metrics(yt, yp):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if tp + fn else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return dict(acc=(tp + tn) / len(yt), rec=rec, fpr=fpr, fn=int(fn), fp=int(fp),
                tn=int(tn), tp=int(tp), f1=f1)


def fmt(m):
    return ("Acc=%.3f | 电弧召回=%.3f (漏报FN=%d) | 误报率FPR=%.3f (FP=%d) | F1=%.3f"
            % (m["acc"], m["rec"], m["fn"], m["fpr"], m["fp"], m["f1"]))


def make_model(kind):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    if kind == "dt":
        return DecisionTreeClassifier(max_depth=3, random_state=SEED)
    raise ValueError(kind)


def k_consecutive(t, flag, K, gap=0.15):
    """连续 K 个（时间上相邻的）窗口都判为电弧才报警：模拟 AFDD 的持续确认逻辑。"""
    cnt = 0
    al = np.zeros(len(flag), bool)
    for k in range(len(flag)):
        contig = k > 0 and (t[k] - t[k - 1]) < gap
        cnt = (cnt + 1 if contig else 1) if flag[k] else 0
        al[k] = cnt >= K
    return al


def best_threshold(x, yy):
    best = None
    for t in np.unique(np.percentile(x, np.linspace(0, 100, 501))):
        m = metrics(yy, (x >= t).astype(int))
        b = (m["rec"] + 1 - m["fpr"]) / 2
        if best is None or b > best[0]:
            best = (b, t)
    return best[1]


def bal(m):
    return (m["rec"] + 1 - m["fpr"]) / 2


def main():
    root = find_data()
    recs, names, tc, y, Xf = build_dataset(root)
    apps_all = sorted(recs)
    apps = [a for a in apps_all if a != "refrigerator_m1"]

    print("=== 1. IAED 高分辨率子集（10000_recorder/single-load，10 kHz）读取与窗口切分 ===")
    print("窗口 = 5 个工频周期 = 0.1 s = %d 点；标注事件时刻前后 %.1f s 内的窗口剔除；"
          "窗口 RMS < 30%% 该记录 RMS 90 分位的'未带载'窗口剔除" % (W, GUARD))
    for a in apps_all:
        r = recs[a]
        m = names == a
        n0 = int(((y == 0) & m).sum()); n1 = int(((y == 1) & m).sum())
        ann = ", ".join("%g" % v for v in r["ann"])
        print("%-20s 时长 %6.1f s, 跳过坏行 %d, 标注 [%s] -> 保留窗口: 正常 %4d, 燃弧 %4d"
              % (a, r["t"][-1], r["bad"], ann, n0, n1))
    print("注：标注列为 [start, load, arc1, extinction1, arc2, extinction2, load_off, end]（秒）。")
    print("冰箱 refrigerator_m1：压缩机只在标注燃弧时段运行，带载的正常窗口为 0，"
          "正常/燃弧与待机/运行混杂，故不参与分类，仅作数据质量讨论。")
    pool = np.isin(names, apps)
    print("分类样本池（5 种电器）: n=%d, 燃弧=%d (%.1f%%), 正常=%d (%.1f%%)"
          % (pool.sum(), y[pool].sum(), 100 * y[pool].mean(), (y[pool] == 0).sum(), 100 * (1 - y[pool].mean())))

    # ---------------- 特征
    print("\n=== 2. 时频统计特征：各电器 正常 vs 燃弧 的中位数 ===")
    show = ["shoulder", "hf_ratio", "interharm", "kurt_diff", "crest", "peak_cv", "rms_cv"]
    print("%-20s" % "电器" + "".join("%22s" % FEAT_CN[f] for f in show))
    for a in apps:
        m = names == a
        cells = []
        for f in show:
            j = FEATS.index(f)
            cells.append("%9.4g /%9.4g" % (np.median(Xf[m & (y == 0), j]), np.median(Xf[m & (y == 1), j])))
        print("%-20s" % a + "".join("%22s" % c for c in cells))
    print("  （每格：正常中位数 / 燃弧中位数）")
    print("单特征在各电器内部的 ROC-AUC（同一电器内区分正常/燃弧的能力）：")
    for a in apps:
        m = names == a
        print("  %-20s" % a + " ".join("%s=%.2f" % (FEAT_CN[f], roc_auc_score(y[m], Xf[m, j]))
                                      for j, f in enumerate(FEATS)))

    # ---------------- 随机切分
    idx = np.where(pool)[0]
    tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y[idx])
    print("\n=== 3. 分层随机 80/20 切分（5 种电器的窗口混在一起随机划分） ===")
    print("训练集 n=%d, 测试集 n=%d（燃弧 %d, 正常 %d）"
          % (len(tr), len(te), (y[te] == 1).sum(), (y[te] == 0).sum()))
    dummy = DummyClassifier(strategy="most_frequent").fit(Xf[tr], y[tr])
    print("  %-28s| %s" % ("Dummy (全判正常)", fmt(metrics(y[te], dummy.predict(Xf[te])))))
    j_sh = FEATS.index("shoulder")
    thr_rule = best_threshold(Xf[tr, j_sh], y[tr])
    rule_pred = (Xf[:, j_sh] >= thr_rule).astype(int)
    print("  %-28s| 训练选阈值=%.4f | %s" % ("平肩占比单阈值规则", thr_rule, fmt(metrics(y[te], rule_pred[te]))))
    models = {}
    probs_rand = {}
    for kind, label in [("dt", "DecisionTree (depth=3)"), ("lr", "LogisticRegression (L2)"),
                        ("rf", "RandomForest (默认 0.5)")]:
        clf = make_model(kind).fit(Xf[tr], y[tr])
        models[kind] = clf
        p = clf.predict_proba(Xf[te])[:, 1]
        probs_rand[kind] = p
        m = metrics(y[te], (p >= 0.5).astype(int))
        print("  %-28s| %s | AUC=%.3f | PR-AUC=%.3f"
              % (label, fmt(m), roc_auc_score(y[te], p), average_precision_score(y[te], p)))
    print("  -- 随机森林阈值扫描（测试集）：降低阈值 = 少漏报、多误报 --")
    sweep = [0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    rf_sweep = []
    for t in sweep:
        m = metrics(y[te], (probs_rand["rf"] >= t).astype(int))
        rf_sweep.append(m)
        print("  RF (thr=%.2f)                 | %s" % (t, fmt(m)))
    imp = sorted(zip(FEATS, models["rf"].feature_importances_), key=lambda x: -x[1])
    print("  RF 特征重要性: " + ", ".join("%s=%.3f" % (FEAT_CN[f], v) for f, v in imp))

    # ---------------- 跨电器
    print("\n=== 4. 跨电器泛化：留一电器法（4 种电器训练 -> 第 5 种没见过的电器测试） ===")
    loao = {}
    for a in apps:
        trm = np.isin(names, [b for b in apps if b != a])
        tem = names == a
        res = {"n": int(tem.sum()), "narc": int(y[tem].sum()), "arc_share": float(y[tem].mean())}
        res["rule"] = metrics(y[tem], rule_pred[tem])
        for kind in ["lr", "rf"]:
            clf = make_model(kind).fit(Xf[trm], y[trm])
            p = clf.predict_proba(Xf[tem])[:, 1]
            best = max((bal(metrics(y[tem], (p >= t).astype(int))), t) for t in np.linspace(0, 1, 101))
            o = np.argsort(tc[tem])
            res[kind] = {"p": p, "auc": roc_auc_score(y[tem], p),
                         "m05": metrics(y[tem], (p >= 0.5).astype(int)),
                         "m03": metrics(y[tem], (p >= 0.3).astype(int)),
                         "oracle_thr": best[1],
                         "oracle": metrics(y[tem], (p >= best[1]).astype(int)),
                         "t": tc[tem][o], "y": y[tem][o], "p_sorted": p[o]}
        loao[a] = res
        print("[%s / %s] 测试窗口 n=%d, 燃弧=%d (%.1f%%), 全判正常的 Acc=%.3f"
              % (a, CN[a], res["n"], res["narc"], 100 * res["arc_share"], 1 - res["arc_share"]))
        print("    平肩阈值规则 (thr=%.4f)    | %s" % (thr_rule, fmt(res["rule"])))
        for kind, label in [("lr", "LogReg"), ("rf", "RF    ")]:
            r = res[kind]
            print("    %s thr=0.50             | %s | AUC=%.3f" % (label, fmt(r["m05"]), r["auc"]))
            print("    %s thr=0.30             | %s" % (label, fmt(r["m03"])))
            print("    %s 事后最优阈值=%.2f       | %s" % (label, r["oracle_thr"], fmt(r["oracle"])))

    # ---------------- 连续确认
    print("\n=== 5. 连续确认：连续 K 个 0.1 s 窗口都判为电弧才报警（RF，thr=0.50，留一电器） ===")
    for a in apps:
        r = loao[a]["rf"]
        line = []
        for K in [1, 3, 5]:
            al = k_consecutive(r["t"], r["p_sorted"] >= 0.5, K)
            m = metrics(r["y"], al.astype(int))
            line.append("K=%d: 召回=%.3f FPR=%.3f" % (K, m["rec"], m["fpr"]))
        print("  %-20s" % a + " | ".join(line))

    # ---------------- 图 1：波形与特征
    fig, axs = plt.subplots(3, 2, figsize=(14, 11))
    picks = {}
    for a in apps_all:
        r = recs[a]
        T = r["ann"]
        t_norm = (T[1] + T[2]) / 2 if T[1] > 0 else T[2] / 2
        picks[a] = (t_norm, T[2] + 3.0)
    panels = ["kettle01_m1", "ricecooker_m1", "microwaveoven_m1", "inductioncooker_m1"]
    for ax, a in zip(axs.ravel()[:4], panels):
        r = recs[a]
        tn, ta = picks[a]
        for t0, c, lab in [(tn, "tab:blue", "正常"), (ta, "tab:red", "燃弧")]:
            s = align_zc(r["u"], int(t0 * FS))
            tt = np.arange(5 * SPC) / FS * 1000
            ax.plot(tt, r["i"][s: s + 5 * SPC], color=c, lw=0.9, label="%s（t≈%.1f s 起 5 周期）" % (lab, t0))
        ax.set_title("%s %s：电流波形" % (CN[a], a))
        ax.set_xlabel("时间 (ms)"); ax.set_ylabel("电流 (A)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    ax = axs[2, 0]
    for a, c in [("kettle01_m1", "tab:blue"), ("microwaveoven_m1", "tab:green")]:
        r = recs[a]
        for t0, ls, lab in [(picks[a][0], "-", "正常"), (picks[a][1], "--", "燃弧")]:
            s = int(t0 * FS)
            seg = r["i"][s: s + W]
            seg = seg / (np.sqrt(np.mean(seg ** 2)) + 1e-12)
            sp = np.abs(np.fft.rfft(seg * np.hanning(W)))
            fr = np.fft.rfftfreq(W, 1 / FS)
            ax.semilogy(fr, sp / sp.max() + 1e-7, ls=ls, color=c, lw=0.9, label="%s %s" % (CN[a], lab))
    ax.set_xlim(0, 3000); ax.set_ylim(1e-6, 2)
    ax.set_title("归一化电流幅值谱（0.1 s 窗口）")
    ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("相对幅值（对数）")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axs[2, 1]
    pos = 0
    ticks, labels = [], []
    for a in apps:
        m = names == a
        for c, col in [(0, "tab:blue"), (1, "tab:red")]:
            v = Xf[m & (y == c), j_sh]
            bp = ax.boxplot([v], positions=[pos], widths=0.7, patch_artist=True, showfliers=False)
            bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(0.6)
            pos += 1
        ticks.append(pos - 1.5); labels.append(CN[a])
        pos += 0.8
    ax.axhline(thr_rule, color="k", ls=":", label="单阈值规则 thr=%.3f" % thr_rule)
    ax.set_xticks(ticks); ax.set_xticklabels(labels)
    ax.set_ylabel("平肩占比")
    ax.set_title("平肩占比分布：蓝=正常，红=燃弧（注意电磁炉正常值整体偏高）")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("IAED 实测电流：正常 vs 串联燃弧 的波形、频谱与平肩特征", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(HERE, "fig_waveforms_features.png"), dpi=110)
    plt.close(fig)

    # ---------------- 图 2：评价
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    ax = axs[0]
    for kind, lab, c in [("lr", "逻辑回归", "tab:orange"), ("rf", "随机森林", "tab:green")]:
        fpr, tpr, thr = roc_curve(y[te], probs_rand[kind])
        ax.plot(fpr, tpr, color=c, label="%s（随机切分）AUC=%.3f" % (lab, roc_auc_score(y[te], probs_rand[kind])))
    for t, m in zip(sweep, rf_sweep):
        if t in (0.5, 0.2, 0.1, 0.05):
            ax.scatter([m["fpr"]], [m["rec"]], color="k", zorder=5, s=18)
            ax.annotate("RF thr=%s" % t, (m["fpr"], m["rec"]), xytext=(6, -10),
                        textcoords="offset points", fontsize=8)
    ax.plot([0, 1], [0, 1], "k--", lw=0.6)
    ax.set_xlabel("误报率 FPR（正常被判为电弧 -> 误跳闸）"); ax.set_ylabel("电弧召回率（1 - 漏报率）")
    ax.set_title("随机切分 ROC：阈值在漏报与误报之间权衡")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)

    ax = axs[1]
    xs = np.arange(len(apps))
    wbar = 0.27
    rec_rand = metrics(y[te], (probs_rand["rf"] >= 0.5).astype(int))["rec"]
    ax.bar(xs - wbar, [loao[a]["rf"]["m05"]["rec"] for a in apps], wbar, label="RF 电弧召回 (thr=0.5)", color="tab:red")
    ax.bar(xs, [loao[a]["rf"]["m05"]["fpr"] for a in apps], wbar, label="RF 误报率 FPR (thr=0.5)", color="tab:blue")
    ax.bar(xs + wbar, [loao[a]["rf"]["auc"] for a in apps], wbar, label="RF ROC-AUC", color="tab:gray")
    ax.axhline(rec_rand, color="tab:red", ls="--", lw=1, label="随机切分 RF 召回=%.3f" % rec_rand)
    ax.set_xticks(xs); ax.set_xticklabels([CN[a] for a in apps])
    ax.set_ylim(0, 1.05)
    ax.set_title("留一电器测试：没见过的电器上召回/误报")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axs[2]
    for a in apps:
        r = loao[a]["rf"]
        ax.hist(r["p"][y[names == a] == 0], bins=40, range=(0, 1), histtype="step", density=True,
                label="%s 正常" % CN[a], lw=1.2)
    ax.axvline(0.5, color="k", ls=":", label="默认阈值 0.5")
    ax.set_xlabel("RF 输出的'电弧'概率（留一电器测试，仅正常窗口）")
    ax.set_ylabel("密度")
    ax.set_title("未见电器的正常窗口得分分布：阈值 0.5 对不同电器含义不同")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_eval_generalization.png"), dpi=110)
    plt.close(fig)

    print("\n完成，用时 %.2f s。图已保存：fig_waveforms_features.png, fig_eval_generalization.png" % (time.time() - T0))


if __name__ == "__main__":
    main()
