#!/usr/bin/env python3
"""永磁同步电机永磁体与定子绕组温度软测量：帕德博恩大学公开台架数据。

数据：https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature （CC BY-SA 4.0）
用法：python pmsm_temp_demo.py --data /path/to/kaggle.zip --outdir .
--data 可为 Kaggle 下载的 zip 或解压后的 measures_v2.csv；省略时自动下载。
依赖：numpy、pandas、scipy、scikit-learn、matplotlib
原始数据不提交到本仓库。
"""
import argparse
import copy
import hashlib
import io
import os
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import scipy
import sklearn
from scipy.signal import lfilter
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
URL = "https://www.kaggle.com/api/v1/datasets/download/wkirgsn/electric-motor-temperature"
RAW = ["i_d", "i_q", "u_d", "u_q", "motor_speed", "coolant", "ambient"]
BASE = RAW + ["i_sq", "speed_sq"]
TARGETS = ["pm", "stator_winding"]
TZH = ["永磁体", "定子绕组"]
TAUS = [120, 600, 1800, 3600]  # 秒
STEP = 20  # 原始 2 Hz，每 20 点取 1 点，即每 10 s 一个样本
START = 1200  # 教学分析：记录开始后的前 20 min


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
    cache = os.path.join(HERE, "pmsm_cache")
    os.makedirs(cache, exist_ok=True)
    dest = os.path.join(cache, "electric-motor-temperature.zip")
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
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            raw = z.read("measures_v2.csv")
    else:
        with open(path, "rb") as f:
            raw = f.read()
    log("measures_v2.csv SHA256:", hashlib.sha256(raw).hexdigest())
    d = pd.read_csv(io.BytesIO(raw))
    missing = [c for c in RAW + TARGETS + ["profile_id"] if c not in d.columns]
    if missing:
        raise ValueError(f"缺少列: {missing}")
    if d[RAW + TARGETS + ["profile_id"]].isna().any().any():
        raise ValueError("存在缺失值")
    log(f"原始记录: {len(d)} 行, {d.profile_id.nunique()} 次测量, {len(d)/2/3600:.2f} h; 采样 2 Hz")
    log(f"永磁体温度范围: {d.pm.min():.2f} ~ {d.pm.max():.2f} °C; "
        f"定子绕组温度范围: {d.stator_winding.min():.2f} ~ {d.stator_winding.max():.2f} °C")
    return d


def ewma(x, tau, dt=0.5):
    a = np.exp(-dt / tau)
    out, _ = lfilter([1 - a], [1, -a], x, axis=0, zi=(a * x[:1]))
    return out


def make_features(d):
    """每个 profile_id 独立滤波；先在原始采样率上计算，再抽取样本。"""
    xs, ys, ps, ts = [], [], [], []
    seg = (d.profile_id != d.profile_id.shift()).cumsum().to_numpy()
    for _, g in d.groupby(seg, sort=False):
        pid = int(g.profile_id.iloc[0])
        x = g[RAW].to_numpy(dtype=np.float64)
        idx = {c: i for i, c in enumerate(RAW)}
        isq = (x[:, idx["i_d"]] ** 2 + x[:, idx["i_q"]] ** 2) / 1000.0
        ssq = (x[:, idx["motor_speed"]] / 1000.0) ** 2
        base = np.column_stack([x, isq, ssq])
        parts = [base[::STEP]] + [ewma(base, tau)[::STEP] for tau in TAUS]
        xs.append(np.concatenate(parts, axis=1))
        ys.append(g[TARGETS].to_numpy(dtype=np.float64)[::STEP])
        n = len(ys[-1])
        ps.append(np.full(n, pid))
        ts.append(np.arange(n) * STEP / 2.0)
    return np.vstack(xs), np.vstack(ys), np.concatenate(ps), np.concatenate(ts)


class Model:
    def __init__(self, kind, param=None, fixed_epochs=None):
        self.kind = kind
        self.param = param
        self.fixed_epochs = fixed_epochs

    def fit(self, X, Y, Xv=None, Yv=None):
        self.sx = StandardScaler().fit(X)
        self.sy = StandardScaler().fit(Y)
        Z = self.sx.transform(X)
        T = self.sy.transform(Y)
        if self.kind == "ridge":
            self.m = Ridge(alpha=self.param).fit(Z, T)
            return self
        net = MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu", solver="adam",
                           alpha=0.01, batch_size=256, learning_rate_init=0.001,
                           max_iter=1, shuffle=True, random_state=SEED)
        best, best_score, wait = None, np.inf, 0
        self.history = []
        Zv = self.sx.transform(Xv) if Xv is not None else None
        Tv = self.sy.transform(Yv) if Yv is not None else None
        for ep in range(1, 41):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", sklearn.exceptions.ConvergenceWarning)
                net.partial_fit(Z, T)
            if self.fixed_epochs is not None:
                if ep == self.fixed_epochs:
                    best = net
                    self.best_epoch = ep
                    break
                continue
            score = float(np.mean((net.predict(Zv) - Tv) ** 2))
            self.history.append(score)
            if score < best_score - 1e-4:
                best_score = score
                best = copy.deepcopy(net)
                self.best_epoch = ep
                wait = 0
            else:
                wait += 1
            if wait >= 6:
                break
        self.m = best
        self.epochs = ep
        return self

    def predict(self, X):
        return self.sy.inverse_transform(self.m.predict(self.sx.transform(X)))


def metrics(y, p):
    e = p - y
    return np.sqrt(np.mean(e ** 2, axis=0)), np.mean(np.abs(e), axis=0), np.max(np.abs(e), axis=0)


def table(title, y, preds):
    log("\n== " + title + " ==")
    log("模型 | 永磁体 RMSE | 永磁体 MAE | 永磁体最大绝对误差 | 绕组 RMSE | 绕组 MAE | 绕组最大绝对误差   (单位 K)")
    for name, p in preds.items():
        r, a, m = metrics(y, p)
        log(f"{name} | {r[0]:.2f} | {a[0]:.2f} | {m[0]:.2f} | {r[1]:.2f} | {a[1]:.2f} | {m[1]:.2f}")


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def tune(kind, X, Y, tr, va):
    if kind == "mlp":
        m = Model("mlp").fit(X[tr], Y[tr], X[va], Y[va])
        log(f"  MLP: 输入维数 {X.shape[1]}, 最佳轮次 {m.best_epoch}, 实际训练轮次 {m.epochs}")
        return m
    best, score, chosen = None, np.inf, None
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        m = Model("ridge", alpha).fit(X[tr], Y[tr])
        v = float(np.mean(metrics(Y[va], m.predict(X[va]))[0]))
        log(f"  Ridge alpha={alpha:g}: 验证集两目标平均 RMSE {v:.3f} K")
        if v < score:
            best, score, chosen = m, v, alpha
    log(f"  选定 Ridge alpha={chosen:g}; 输入维数 {X.shape[1]}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    log(f"版本: numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, "
        f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}")
    d = load(find_data(args.data))
    X, Y, P, t = make_features(d)
    del d
    log(f"降采样后: {len(X)} 行, 每 {STEP/2:g} s 一点; 输入特征: {', '.join(BASE)}")
    log("时间常数 (min): " + ", ".join(str(v // 60) for v in TAUS))
    Xi = X[:, :len(BASE)]

    profiles = np.unique(P)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(profiles)
    ntest = int(round(0.2 * len(profiles)))
    nval = int(round(0.15 * len(profiles)))
    splits = {
        "测试": sorted(int(v) for v in shuffled[:ntest]),
        "验证": sorted(int(v) for v in shuffled[ntest:ntest + nval]),
        "训练": sorted(int(v) for v in shuffled[ntest + nval:]),
    }
    te, va, tr = [np.isin(P, splits[k]) for k in ["测试", "验证", "训练"]]
    assert not (set(P[tr]) & set(P[te]) or set(P[tr]) & set(P[va]) or set(P[va]) & set(P[te]))
    for k, mask in [("训练", tr), ("验证", va), ("测试", te)]:
        log(f"{k}集: {len(splits[k])} 次测量, {int(mask.sum())} 点; profile_id={splits[k]}")

    models = {}
    for name, kind, F in [
        ("瞬时 Ridge", "ridge", Xi),
        ("EWMA Ridge", "ridge", X),
        ("瞬时 MLP", "mlp", Xi),
        ("EWMA MLP", "mlp", X),
    ]:
        log(f"\n训练 {name}")
        models[name] = (tune(kind, F, Y, tr, va), F)

    preds = {"训练集均值": np.tile(Y[tr].mean(axis=0), (int(te.sum()), 1))}
    for name, (m, F) in models.items():
        preds[name] = m.predict(F[te])
    yt, pt, tt = Y[te], P[te], t[te]
    table("按完整测量记录划分的测试集", yt, preds)

    log("\n== 测试集 R² ==")
    for name, p in preds.items():
        r2 = 1 - np.sum((yt - p) ** 2, axis=0) / np.sum((yt - yt.mean(axis=0)) ** 2, axis=0)
        log(f"{name} | 永磁体 {r2[0]:.3f} | 定子绕组 {r2[1]:.3f}")

    log("\n== 分段误差 RMSE (K) ==")
    early = tt < START
    hot = yt[:, 0] >= 80
    log(f"前 20 min: {int(early.sum())} 点; 20 min 及以后: {int((~early).sum())} 点; "
        f"永磁体实测 >= 80 °C: {int(hot.sum())} 点")
    log("模型 | 前20min 永磁体 | 之后 永磁体 | 前20min 绕组 | 之后 绕组 | 永磁体>=80°C RMSE | 该高温段平均偏差(估计-实测)")
    for name, p in preds.items():
        if name == "训练集均值":
            continue
        log(f"{name} | {rmse(yt[early,0],p[early,0]):.2f} | {rmse(yt[~early,0],p[~early,0]):.2f} | "
            f"{rmse(yt[early,1],p[early,1]):.2f} | {rmse(yt[~early,1],p[~early,1]):.2f} | "
            f"{rmse(yt[hot,0],p[hot,0]):.2f} | {float(np.mean(p[hot,0]-yt[hot,0])):.2f}")

    log("\n== 逐次测试记录 RMSE (K) ==")
    test_ids = splits["测试"]
    per = np.zeros((len(test_ids), 2))
    for j, pid in enumerate(test_ids):
        m = pt == pid
        a, b = preds["瞬时 MLP"], preds["EWMA MLP"]
        per[j] = [rmse(yt[m, 0], a[m, 0]), rmse(yt[m, 0], b[m, 0])]
        log(f"profile {pid} | {int(m.sum())} 点 | 首点永磁体 {yt[m,0][0]:.2f} °C | "
            f"瞬时 MLP 永磁体 {per[j,0]:.2f} | EWMA MLP 永磁体 {per[j,1]:.2f} | "
            f"瞬时 MLP 绕组 {rmse(yt[m,1],a[m,1]):.2f} | EWMA MLP 绕组 {rmse(yt[m,1],b[m,1]):.2f}")
    log(f"EWMA MLP 永磁体 RMSE 低于瞬时 MLP 的测试记录: {int(np.sum(per[:,1] < per[:,0]))}/{len(test_ids)}")

    # 对照实验：在同一批保留测试点上，比较干净训练与混入少量测试记录样本的训练。
    rng2 = np.random.default_rng(SEED + 1)
    leak = np.zeros(len(X), dtype=bool)
    for pid in test_ids:
        ix = np.flatnonzero(P == pid)
        chosen = rng2.choice(ix, size=int(round(0.1 * len(ix))), replace=False)
        leak[chosen] = True
    evalmask = te & ~leak
    log(f"\n== 信息泄露对照 ==\n混入测试记录样本: {int(leak.sum())} 点; 两种模型共同评价: {int(evalmask.sum())} 点")
    assert not np.any(leak & evalmask)
    # 单独重新训练两个模型，固定相同的 10 轮，排除训练轮次不同的影响。
    log("  两个对照模型均从头训练，固定训练 10 轮")
    clean_control = Model("mlp", fixed_epochs=10).fit(X[tr], Y[tr])
    contaminated = Model("mlp", fixed_epochs=10).fit(X[tr | leak], Y[tr | leak])
    clean_pred = clean_control.predict(X[evalmask])
    leak_pred = contaminated.predict(X[evalmask])
    table("同一批评价点上的泄露对照", Y[evalmask],
          {"EWMA MLP（干净）": clean_pred, "EWMA MLP（混入10%）": leak_pred})

    setup_font()
    # 预先固定：展示测试集中编号最小的两次测量，避免按效果挑图。
    shown = test_ids[:2]
    fig, axes = plt.subplots(len(shown), 2, figsize=(12, 7), constrained_layout=True)
    colors = {"瞬时 MLP": "#e08a1e", "EWMA Ridge": "#2a9d8f", "EWMA MLP": "#c0392b"}
    for i, pid in enumerate(shown):
        m = pt == pid
        for j in range(2):
            ax = axes[i, j]
            ax.plot(tt[m] / 3600, yt[m, j], color="black", lw=2, label="实测")
            for name, c in colors.items():
                ax.plot(tt[m] / 3600, preds[name][m, j], color=c, lw=1.3,
                        alpha=0.9, label=name)
            ax.axvspan(0, START / 3600, color="gray", alpha=0.12)
            ax.set_title(f"测试记录 {pid}：{TZH[j]}温度")
            ax.set_xlabel("记录开始后的时间 (h)")
            ax.set_ylabel("温度 (°C)")
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("帕德博恩公开台架数据：未见过的测试记录（灰色区域为前 20 min）")
    fig.savefig(os.path.join(args.outdir, "fig_pmsm_curves.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    names = list(models.keys())
    ax = axes[0]
    pos = np.arange(len(names))
    for j, c in enumerate(["#3465a4", "#e08a1e"]):
        vals = [rmse(yt[:, j], preds[n][:, j]) for n in names]
        bars = ax.bar(pos + (j - 0.5) * 0.36, vals, width=0.36, color=c, label=TZH[j])
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    ax.set_xticks(pos, names)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.set_ylabel("测试集 RMSE (K)")
    ax.set_title("瞬时输入与多时间尺度历史特征")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax = axes[1]
    pos = np.arange(len(test_ids))
    ax.bar(pos - 0.18, per[:, 0], width=0.36, color="#e08a1e", label="瞬时 MLP")
    ax.bar(pos + 0.18, per[:, 1], width=0.36, color="#c0392b", label="EWMA MLP")
    ax.set_xticks(pos, [str(v) for v in test_ids], rotation=45)
    ax.set_xlabel("测试记录 profile_id")
    ax.set_ylabel("永磁体温度 RMSE (K)")
    ax.set_title("不同测试记录之间的误差差异")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(os.path.join(args.outdir, "fig_pmsm_errors.png"), dpi=150)
    plt.close(fig)
    log("\n已保存 fig_pmsm_curves.png 和 fig_pmsm_errors.png")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
