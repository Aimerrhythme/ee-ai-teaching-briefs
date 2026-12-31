#!/usr/bin/env python3
"""电力电子磁芯损耗建模：Steinmetz、iGSE 与小型神经网络代理。

数据：Princeton MagNet，https://github.com/PrincetonUniversity/magnet （MIT）
用法：python core_loss_demo.py --data /path/to/N87_database.h5 --outdir .
省略 --data 时，自动下载固定版本的 N87 数据到 core_loss_cache/。
依赖：numpy、h5py、scikit-learn、matplotlib
"""
import argparse
import copy
import hashlib
import os
import urllib.request

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
COMMIT = "8a6892e91ac622e42f8b9182a6dfe9094ceea97a"
URL = ("https://raw.githubusercontent.com/PrincetonUniversity/magnet/"
       + COMMIT + "/src/magnet/data/N87_database.h5")
COLS = ["Frequency", "Flux_Density", "DC_Bias", "Duty_P", "Duty_N",
        "Temperature", "Power_Loss"]
WAVES = ["正弦波", "三角波", "梯形波"]
MAX_EPOCHS = 80
PATIENCE = 8


def log(*args):
    print(*args, flush=True)


def setup_font():
    for f in sorted(font_manager.findSystemFonts()):
        if "NotoSansCJK-Regular" in f:
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


def find_data(path):
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    cache = os.path.join(HERE, "core_loss_cache")
    os.makedirs(cache, exist_ok=True)
    dest = os.path.join(cache, "N87_database.h5")
    if not os.path.isfile(dest):
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(dest + ".part", "wb") as f:
            while True:
                block = r.read(1024 * 1024)
                if not block:
                    break
                f.write(block)
        os.replace(dest + ".part", dest)
    return dest


def load(path):
    with open(path, "rb") as f:
        log("数据 SHA256:", hashlib.sha256(f.read()).hexdigest())
    with h5py.File(path, "r") as f:
        g = f["dataframe"]
        cols = [c.decode() if isinstance(c, bytes) else str(c) for c in g["block0_items"][()]]
        if cols != COLS:
            raise ValueError(f"意外的数据列: {cols}")
        return g["block0_values"][()]


def design(d):
    return np.column_stack([np.ones(len(d)), np.log(d[:, 0] / 1e5),
                            np.log(d[:, 1] / 0.05)])


def fit_steinmetz(d):
    beta = np.linalg.lstsq(design(d), np.log(d[:, 6]), rcond=None)[0]
    return beta


def features(d, wave, full=True):
    base = [np.log10(d[:, 0] / 1e5), np.log10(d[:, 1] / 0.05),
            d[:, 2] / 60.0, d[:, 5] / 100.0]
    if full:
        sine = wave == 0
        dp = np.where(sine, 0.5, d[:, 3])
        dn = np.where(sine, 0.5, d[:, 4])
        base += [(wave == 0).astype(float), (wave == 1).astype(float),
                 (wave == 2).astype(float), dp, dn,
                 np.where(sine, 0.0, 1.0 - d[:, 3] - d[:, 4])]
    return np.column_stack(base)


def metrics(y, p):
    rel = np.abs(p - y) / y
    return {
        "MAPE": 100 * np.mean(rel),
        "P95": 100 * np.percentile(rel, 95),
        "RMSE": np.sqrt(np.mean((p - y) ** 2)) / 1000.0,  # kW/m^3
        "R2": 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2),
    }


def report(name, y, p):
    m = metrics(y, p)
    log(f"{name}: n={len(y)}, MAPE={m['MAPE']:.2f}%, P95={m['P95']:.2f}%, "
        f"RMSE={m['RMSE']:.2f} kW/m^3, R2={m['R2']:.4f}")
    return m


def train_mlp(name, X, ylog, tr, va):
    xs = StandardScaler().fit(X[tr])
    ym, ys = ylog[tr].mean(), ylog[tr].std()
    a, b = xs.transform(X[tr]), xs.transform(X[va])
    yt = (ylog[tr] - ym) / ys
    yv = (ylog[va] - ym) / ys
    net = MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu",
                       solver="adam", alpha=1e-4, batch_size=256,
                       learning_rate_init=0.003, random_state=SEED,
                       shuffle=True)
    best, best_net, best_epoch, wait = np.inf, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        net.partial_fit(a, yt)
        loss = float(np.mean((net.predict(b) - yv) ** 2))
        if loss < best - 1e-7:
            best, best_net, best_epoch, wait = loss, copy.deepcopy(net), ep, 0
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    params = sum(w.size for w in best_net.coefs_) + sum(w.size for w in best_net.intercepts_)
    log(f"{name}: 输入 {X.shape[1]} 维, 参数 {params}, 训练 {len(tr)}, 验证 {len(va)}, "
        f"最佳轮次 {best_epoch}/{ep}, 最佳验证标准化 MSE={best:.5f}")

    def predict(idx):
        return 10 ** (best_net.predict(xs.transform(X[idx])) * ys + ym)
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    setup_font()
    log(f"版本: numpy {np.__version__}, h5py {h5py.__version__}, "
        f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}")
    raw = load(find_data(args.data))
    valid = np.isfinite(raw).all(axis=1) & (raw[:, 0] > 0) & (raw[:, 1] > 0) & (raw[:, 6] > 0)
    d = raw[valid]
    dp, dn = d[:, 3], d[:, 4]
    wave = np.full(len(d), -1)
    wave[(dp == -1) & (dn == -1)] = 0
    non = (dp > 0) & (dn > 0)
    wave[non & np.isclose(dp + dn, 1.0)] = 1
    wave[non & (dp + dn < 0.999)] = 2
    if np.any(wave < 0):
        raise ValueError("存在无法识别的波形编码")
    log(f"原始样本 {len(raw)}, 有效样本 {len(d)}")
    for k, name in enumerate(WAVES):
        log(f"{name}: {np.sum(wave == k)} ({100*np.mean(wave == k):.2f}%)")
    for j in [0, 1, 2, 5, 6]:
        log(f"{COLS[j]} 范围: {d[:, j].min():.5g} ~ {d[:, j].max():.5g}")
    log("温度取值及样本数:", {float(t): int(np.sum(d[:, 5] == t)) for t in np.unique(d[:, 5])})
    log(f"零直流偏置 {np.sum(d[:, 2] == 0)}, 非零直流偏置 {np.sum(d[:, 2] != 0)}, "
        f"记录偏置为 -1 A/m: {np.sum(d[:, 2] == -1)}")

    # 相同的六个输入放在同一集合，避免重复测量跨集合。
    rng = np.random.default_rng(SEED)
    _, first, inv = np.unique(d[:, :6], axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    group_split = np.full(len(first), -1)
    for k in range(3):
        gs = rng.permutation(np.flatnonzero(wave[first] == k))
        n1, n2 = int(0.70 * len(gs)), int(0.85 * len(gs))
        group_split[gs[:n1]] = 0
        group_split[gs[n1:n2]] = 1
        group_split[gs[n2:]] = 2
    split = group_split[inv]
    train_all = np.flatnonzero(split == 0)
    va = np.flatnonzero(split == 1)
    te = np.flatnonzero(split == 2)
    log(f"唯一输入组合 {len(first)}; 划分: 训练 {len(train_all)}, 验证 {len(va)}, 测试 {len(te)}")
    tr = train_all
    for name, idx in [("训练", tr), ("验证", va), ("测试", te)]:
        log(name + " 各波形: " + ", ".join(f"{WAVES[k]} {np.sum(wave[idx] == k)}" for k in range(3)))

    y = d[:, 6]
    ylog = np.log10(y)
    ref = tr[(wave[tr] == 0) & (d[tr, 2] == 0) & (d[tr, 5] == 25)]
    preds = {}
    coefs = {}
    for name, idx in [("Steinmetz-正弦参考", ref), ("Steinmetz-全工况", tr)]:
        c = fit_steinmetz(d[idx])
        coefs[name] = c
        preds[name] = np.exp(design(d[te]) @ c)
        k_si = np.exp(c[0]) / (1e5 ** c[1] * 0.05 ** c[2])
        log(f"{name}: 拟合样本 {len(idx)}, 参考损耗 {np.exp(c[0]):.2f} W/m^3 "
            f"(100 kHz, 50 mT), alpha={c[1]:.4f}, beta={c[2]:.4f}, "
            f"SI 单位 k={k_si:.6g}")

    # iGSE 仅用于正弦波和三角波；参数取自正弦参考数据。
    c = coefs["Steinmetz-正弦参考"]
    alpha, beta = c[1], c[2]
    theta = (np.arange(20000) + 0.5) * 2 * np.pi / 20000
    integ = np.mean(np.abs(np.cos(theta)) ** alpha) * 2 * np.pi
    sine_factor = (2 * np.pi) ** (alpha - 1) * integ * 2 ** (beta - alpha)
    mask_st = wave[te] != 2
    ratio = np.ones(len(te))
    tri = wave[te] == 1
    D = d[te[tri], 3]
    ratio[tri] = (2 ** beta * (D ** (1 - alpha) + (1 - D) ** (1 - alpha))) / sine_factor
    igse = preds["Steinmetz-正弦参考"] * ratio

    X0 = features(d, wave, full=False)
    X1 = features(d, wave, full=True)
    with threadpool_limits(limits=2):
        m0 = train_mlp("MLP-无波形", X0, ylog, tr, va)
        m1 = train_mlp("MLP-含波形", X1, ylog, tr, va)
        preds["MLP-无波形"] = m0(te)
        preds["MLP-含波形"] = m1(te)

        log("\n== 测试集总体 ==")
        for name, p in preds.items():
            report(name, y[te], p)

        groups = [(WAVES[k], wave[te] == k) for k in range(3)]
        groups += [("零直流偏置", d[te, 2] == 0), ("非零直流偏置", d[te, 2] != 0)]
        groups += [(f"温度 {int(t)} °C", d[te, 5] == t) for t in np.unique(d[:, 5])]
        for gname, m in groups:
            log(f"\n== {gname} ==")
            for name, p in preds.items():
                report(name, y[te][m], p[m])

        log("\n== iGSE 对照：仅正弦波和三角波 ==")
        for gname, m in [("正弦与三角", mask_st), ("正弦波", wave[te] == 0),
                         ("三角波", wave[te] == 1),
                         ("零偏置 25 °C 三角波", (wave[te] == 1) & (d[te, 2] == 0) & (d[te, 5] == 25))]:
            log(f"-- {gname} --")
            report("iGSE", y[te][m], igse[m])
            for name in ["Steinmetz-正弦参考", "MLP-含波形"]:
                report(name, y[te][m], preds[name][m])

        log("\n== 三角波示例：100 kHz, 50 mT, 同一频率和幅值 ==")
        for duty in [0.5, 0.3, 0.1]:
            r = 2 ** beta * (duty ** (1 - alpha) + (1 - duty) ** (1 - alpha)) / sine_factor
            log(f"D={duty:.1f}: iGSE/正弦 Steinmetz={r:.4f}, "
                f"iGSE={np.exp(c[0])*r/1000:.2f} kW/m^3, "
                f"正弦 Steinmetz={np.exp(c[0])/1000:.2f} kW/m^3")

        log("\n== 高温外推对照：训练和验证中都移除 90 °C ==")
        tr2 = tr[d[tr, 5] != 90]
        va2 = va[d[va, 5] != 90]
        m2 = train_mlp("MLP-未见90℃", X1, ylog, tr2, va2)
        hot_te = te[d[te, 5] == 90]
        p2 = m2(hot_te)
        report("MLP-未见90℃", d[hot_te, 6], p2)
        report("MLP-含波形（训练包含90℃）", d[hot_te, 6], preds["MLP-含波形"][d[te, 5] == 90])

        rng_sub = np.random.default_rng(SEED)
        supplement = np.sort(rng_sub.choice(tr[d[tr, 5] == 90], size=300, replace=False))
        # 补充少量 90 °C 样本，同时补充少量 90 °C 验证样本用于早停。
        val_sup = np.sort(rng_sub.choice(va[d[va, 5] == 90], size=100, replace=False))
        m3 = train_mlp("MLP-补充90℃", X1, ylog,
                       np.sort(np.r_[tr2, supplement]), np.sort(np.r_[va2, val_sup]))
        p3 = m3(hot_te)
        report("MLP-补充90℃", d[hot_te, 6], p3)

        # 用磁芯有效体积把损耗密度换算为总磁芯损耗，选取测试集第一条记录。
        volume = 6.778e-6  # m^3，来自 N87 文件元数据
        log("\n== 总磁芯损耗示例：测试集第一条记录 ==")
        log("输入:", dict(zip(COLS[:6], [float(v) for v in d[te[0], :6]])))
        log(f"实测总磁芯损耗={y[te[0]]*volume:.4f} W, "
            f"Steinmetz-全工况={preds['Steinmetz-全工况'][0]*volume:.4f} W, "
            f"MLP-含波形={preds['MLP-含波形'][0]*volume:.4f} W")

    labels = {
        "Steinmetz-正弦参考": "Steinmetz（正弦参考）",
        "Steinmetz-全工况": "Steinmetz（全工况拟合）",
        "MLP-无波形": "MLP（无波形特征）",
        "MLP-含波形": "MLP（含波形特征）",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    lo = min(y[te].min(), *(p.min() for p in preds.values())) / 1000
    hi = max(y[te].max(), *(p.max() for p in preds.values())) / 1000
    for ax, name in zip(axes, ["Steinmetz-全工况", "MLP-含波形"]):
        for k in [2, 1, 0]:
            idx = np.flatnonzero(wave[te] == k)
            idx = rng.choice(idx, size=min(1500, len(idx)), replace=False)
            ax.scatter(y[te][idx] / 1000, preds[name][idx] / 1000, s=6, alpha=0.35,
                       label=WAVES[k], color=["#d62728", "#1f77b4", "#2ca02c"][k])
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="理想预测")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("实测磁芯损耗密度（kW/m³）")
        ax.set_ylabel("预测磁芯损耗密度（kW/m³）")
        ax.set_title(labels[name] + f"\nMAPE = {metrics(y[te], preds[name])['MAPE']:.2f}%")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_core_loss_parity.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    width = 0.19
    x = np.arange(3)
    for i, (name, p) in enumerate(preds.items()):
        vals = [metrics(y[te][wave[te] == k], p[wave[te] == k])["MAPE"] for k in range(3)]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=labels[name])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(x, WAVES)
    ax.set_ylabel("平均绝对百分比误差 MAPE（%）")
    ax.set_title("不同波形下的测试误差")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1]
    transfer = [p2, p3, preds["MLP-含波形"][d[te, 5] == 90]]
    vals = [metrics(y[hot_te], p)["MAPE"] for p in transfer]
    vals95 = [metrics(y[hot_te], p)["P95"] for p in transfer]
    xx = np.arange(3)
    b1 = ax.bar(xx - 0.18, vals, 0.36, label="MAPE")
    b2 = ax.bar(xx + 0.18, vals95, 0.36, label="P95")
    ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(xx, ["未见 90 °C", "补充少量\n90 °C", "训练包含\n90 °C"])
    ax.set_ylabel("相对误差（%）")
    ax.set_title("同一 90 °C 测试子集")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig_core_loss_errors.png"), dpi=160)
    plt.close(fig)
    log("图像已保存。")


if __name__ == "__main__":
    main()
