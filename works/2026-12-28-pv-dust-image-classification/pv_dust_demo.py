#!/usr/bin/env python3
"""光伏组件表面积灰图像分类与清洗决策：Kaggle 公开清洁/积灰组件图像（842 张）。

课堂演示：
  1. 数据审计：类别数量、完全重复、同一拍摄的副本（文件名含 11zon）、EXIF 与 JPEG 压缩痕迹
  2. 不看图像内容的"元数据捷径"：只看文件是否保留 EXIF / 是否经图片编辑软件另存
  3. 可解释手工特征（饱和度、对比度、清晰度、颜色）+ 逻辑回归 / 随机森林
  4. 随机切分 vs 按"同一次拍摄"分组切分；随机切分中测试图的副本落在训练集的比例
  5. 跨处理方式迁移：手机原图 <-> 经在线工具重新导出的图像
  6. 判别阈值与清洗决策：阈值—召回/误报权衡，以及按积灰概率划分 不清洗 / 轻度清洗 / 全面清洗

数据：https://www.kaggle.com/datasets/safwanshamsir99/solar-photovoltaics-panell-for-dust-dectection
脚本依次查找：环境变量 PV_DUST_DIR 指向的 dataset 目录（含 clean/ 与 dirty/）、脚本目录下的 data/dataset、
脚本目录下的 dust_cache/dataset；都没有时从 Kaggle 公开下载接口取 zip（约 2.1 GB）解压到 dust_cache/。
原始图像不提交到仓库。

依赖：numpy、scikit-learn、Pillow、matplotlib
"""
import collections
import hashlib
import io
import os
import re
import sys
import urllib.request
import zipfile

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
KAGGLE_ZIP = ("https://www.kaggle.com/api/v1/datasets/download/"
              "safwanshamsir99/solar-photovoltaics-panell-for-dust-dectection")
WPE = "Windows Photo Editor 10.0.10011.16384"
SIZE = 256
SEEDS = range(10)


def setup_font():
    for f in font_manager.findSystemFonts():
        if "NotoSansCJK" in f or "NotoSansCJKsc" in f or "Noto Sans CJK" in f:
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK HK"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


def find_data():
    cands = [os.environ.get("PV_DUST_DIR"), os.path.join(HERE, "data", "dataset"),
             os.path.join(HERE, "dust_cache", "dataset")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "clean")) and os.path.isdir(os.path.join(c, "dirty")):
            return c
    cache = os.path.join(HERE, "dust_cache")
    os.makedirs(cache, exist_ok=True)
    print("下载 Kaggle 数据集（约 2.1 GB）...")
    raw = urllib.request.urlopen(KAGGLE_ZIP, timeout=600).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extractall(cache)
    return os.path.join(cache, "dataset")


def features(im):
    """把图像缩到最长边 256 像素后提取可解释特征。"""
    im = im.convert("RGB")
    im.thumbnail((SIZE, SIZE), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    g = a.mean(axis=2)
    gx, gy = np.diff(g, axis=1), np.diff(g, axis=0)
    grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    h, w = g.shape
    bs = 16
    blocks = g[: h // bs * bs, : w // bs * bs].reshape(h // bs, bs, w // bs, bs)
    lstd = blocks.transpose(0, 2, 1, 3).reshape(-1, bs * bs).std(axis=1)
    return {
        "gray_mean": g.mean(), "gray_std": g.std(),
        "p10": np.percentile(g, 10), "p90": np.percentile(g, 90),
        "contrast_p90_p10": np.percentile(g, 90) - np.percentile(g, 10),
        "grad_mean": grad.mean(), "grad_p90": np.percentile(grad, 90),
        "lap_var": lap.var(), "lap_mean": lap.mean(),
        "edge_frac": (grad > 0.08).mean(),
        "sat_mean": sat.mean(), "sat_std": sat.std(),
        "blue_minus_red": (a[..., 2] - a[..., 0]).mean(),
        "local_std_mean": lstd.mean(), "local_std_p10": np.percentile(lstd, 10),
        "r_mean": a[..., 0].mean(), "g_mean": a[..., 1].mean(), "b_mean": a[..., 2].mean(),
        "dark_frac": (g < 0.25).mean(), "bright_frac": (g > 0.75).mean(),
    }


def capture_base(fn):
    """去掉副本后缀：'(0)' 连拍编号与 '_数字_11zon' 导出编号，得到同一次拍摄的标识。"""
    s = fn[:-4]
    s = re.sub(r"(_\d+_11zon.*)$", "", s)
    s = re.sub(r"(\(\d+\))+$", "", s)
    return s


def load(root):
    rows = []
    for cls in ["clean", "dirty"]:
        for fn in sorted(os.listdir(os.path.join(root, cls))):
            p = os.path.join(root, cls, fn)
            im = Image.open(p)
            q = im.quantization.get(0)
            ex = im.getexif()
            small = np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
            d = features(im)
            d.update(cls=cls, fn=fn, path=p, md5=hashlib.md5(open(p, "rb").read()).hexdigest(),
                     q0=int(q[0]) if q else None, exif_dt=ex.get(306), software=ex.get(305),
                     size=im.size, thumb=small.ravel(), base=capture_base(fn))
            rows.append(d)
    return rows


def proc_type(r):
    if r["software"] == WPE:
        return "WPE"
    if r["exif_dt"]:
        return "phone"
    return "11zon"


def build_groups(rows):
    """同组 = 完全相同文件（MD5）或同一拍摄标识（文件名去掉副本后缀）。"""
    n = len(rows)
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for key in ["md5", "base"]:
        by = collections.defaultdict(list)
        for i, r in enumerate(rows):
            by[(r["cls"], r[key])].append(i)
        for v in by.values():
            for j in v[1:]:
                a, b = find(v[0]), find(j)
                if a != b:
                    par[a] = b
    g = np.array([find(i) for i in range(n)])
    _, g = np.unique(g, return_inverse=True)
    return g


def models():
    return {
        "多数类基线": lambda: DummyClassifier(strategy="most_frequent"),
        "逻辑回归": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "随机森林": lambda: RandomForestClassifier(n_estimators=300, random_state=0),
    }


def cm_str(yt, yp):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return f"TN {tn} FP {fp} FN {fn} TP {tp}"


def main():
    setup_font()
    root = find_data()
    rows = load(root)
    n = len(rows)
    y = np.array([1 if r["cls"] == "dirty" else 0 for r in rows])
    keys = [k for k in features(Image.new("RGB", (32, 32)))]
    X = np.array([[r[k] for k in keys] for r in rows], dtype=float)
    P = np.array([proc_type(r) for r in rows])
    g = build_groups(rows)

    print("=" * 72)
    print("光伏组件表面积灰图像分类与清洗决策：Kaggle 清洁/积灰组件图像")
    print("=" * 72)
    cnt = collections.Counter(r["cls"] for r in rows)
    print(f"图像总数 {n}：clean {cnt['clean']}，dirty {cnt['dirty']}；多数类基线准确率 {max(cnt.values()) / n:.1%}")

    print("\n[1] 数据审计")
    md5c = collections.Counter(r["md5"] for r in rows)
    print(f"  完全相同文件（MD5）：{sum(1 for v in md5c.values() if v > 1)} 组，多出的副本 {sum(v - 1 for v in md5c.values() if v > 1)} 张，去重后 {len(md5c)} 张")
    print(f"  按 MD5 + 同一拍摄标识分组：{len(set(g))} 组")
    z = np.array(["11zon" in r["fn"] for r in rows])
    print(f"  文件名含 11zon 的导出副本：{int(z.sum())} 张（clean {int(((y == 0) & z).sum())}，dirty {int(((y == 1) & z).sum())}）")
    pc = collections.Counter(zip([r["cls"] for r in rows], P, [r["q0"] for r in rows]))
    names = {"phone": "保留手机 EXIF 的原图", "WPE": "经 Windows 照片编辑器另存", "11zon": "无 EXIF 的 11zon 导出"}
    for (cls, p, q), v in sorted(pc.items()):
        print(f"    {cls:5s} | {names[p]:22s} | JPEG 量化表首项 {q:>2d} | {v} 张")
    sizes = collections.Counter(r["size"] for r in rows)
    print(f"  最常见分辨率：{sizes.most_common(2)}")

    print("\n[2] 元数据捷径（完全不看像素）")
    meta = (P != "phone").astype(int)  # 没有手机 EXIF 或经编辑软件另存 -> 判 dirty
    print(f"  规则：文件不带手机 EXIF 或经 Windows 照片编辑器另存 => 判 dirty")
    print(f"  准确率 {accuracy_score(y, meta):.2%}，dirty 召回 {recall_score(y, meta):.2%}，{cm_str(y, meta)}")

    print("\n[3] 单个手工特征的区分度（AUC，dirty 为正类）")
    for k in ["sat_mean", "gray_std", "contrast_p90_p10", "lap_var", "blue_minus_red", "r_mean", "gray_mean"]:
        auc = roc_auc_score(y, X[:, keys.index(k)])
        mc = np.median(X[y == 0, keys.index(k)])
        md = np.median(X[y == 1, keys.index(k)])
        print(f"  {k:18s} clean 中位数 {mc:.4f}  dirty 中位数 {md:.4f}  AUC {max(auc, 1 - auc):.3f}")

    print("\n[4] 随机分层切分 70/30（10 个随机种子）")
    rand_res = {}
    for name, mk in models().items():
        accs, recs = [], []
        for s in SEEDS:
            tr, te = next(StratifiedShuffleSplit(1, test_size=0.3, random_state=s).split(X, y))
            m = mk().fit(X[tr], y[tr])
            yp = m.predict(X[te])
            accs.append(accuracy_score(y[te], yp))
            recs.append(recall_score(y[te], yp))
        rand_res[name] = (np.mean(accs), np.std(accs), np.mean(recs))
        print(f"  {name:6s} 准确率 {np.mean(accs):.2%} ± {np.std(accs):.2%}，dirty 召回 {np.mean(recs):.2%}")
    leak = []
    for s in SEEDS:
        tr, te = next(StratifiedShuffleSplit(1, test_size=0.3, random_state=s).split(X, y))
        trg = set(g[tr])
        leak.append(np.mean([g[i] in trg for i in te]))
    print(f"  随机切分时，测试图中有同组副本落在训练集的比例：平均 {np.mean(leak):.1%}（各次 {np.min(leak):.1%}~{np.max(leak):.1%}）")

    print("\n[5] 按同一次拍摄分组的 5 折交叉验证（同组图像不会同时出现在训练与测试）")
    grp_res = {}
    oof = {}
    for name, mk in models().items():
        accs, recs = [], []
        prob = np.zeros(n)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
            m = mk().fit(X[tr], y[tr])
            yp = m.predict(X[te])
            accs.append(accuracy_score(y[te], yp))
            recs.append(recall_score(y[te], yp))
            if name != "多数类基线":
                prob[te] = m.predict_proba(X[te])[:, 1]
        grp_res[name] = (np.mean(accs), np.std(accs), np.mean(recs))
        oof[name] = prob
        extra = ""
        if name != "多数类基线":
            yp = (prob >= 0.5).astype(int)
            extra = f"，合并 5 折：准确率 {accuracy_score(y, yp):.2%}，AUC {roc_auc_score(y, prob):.3f}，{cm_str(y, yp)}"
        print(f"  {name:6s} 准确率 {np.mean(accs):.2%} ± {np.std(accs):.2%}，dirty 召回 {np.mean(recs):.2%}{extra}")

    print("\n[6] 跨处理方式迁移")
    orig = P != "11zon"
    shift = {}
    for name in ["逻辑回归", "随机森林"]:
        mk = models()[name]
        m = mk().fit(X[orig], y[orig])
        p = m.predict_proba(X[z])[:, 1]
        yp = (p >= 0.5).astype(int)
        shift[(name, "orig->11zon")] = p
        print(f"  {name}：训练 原图 {int(orig.sum())} 张（dirty {int(y[orig].sum())}）-> 测试 11zon 导出 {int(z.sum())} 张（dirty {int(y[z].sum())}）")
        print(f"      阈值 0.5：准确率 {accuracy_score(y[z], yp):.2%}，dirty 召回 {recall_score(y[z], yp):.2%}，AUC {roc_auc_score(y[z], p):.3f}，{cm_str(y[z], yp)}")
        for t in [0.3, 0.2]:
            yp2 = (p >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[z], yp2, labels=[0, 1]).ravel()
            print(f"      阈值 {t}：dirty 召回 {recall_score(y[z], yp2):.2%}，clean 误报率 {fp / (fp + tn):.2%}")
        m = mk().fit(X[z], y[z])
        p = m.predict_proba(X[orig])[:, 1]
        yp = (p >= 0.5).astype(int)
        print(f"  {name}：训练 11zon 导出 -> 测试 原图：阈值 0.5 准确率 {accuracy_score(y[orig], yp):.2%}，"
              f"dirty 召回 {recall_score(y[orig], yp):.2%}，AUC {roc_auc_score(y[orig], p):.3f}，{cm_str(y[orig], yp)}")

    print("\n[7] 判别阈值与清洗决策（逻辑回归，分组交叉验证的折外概率）")
    p = oof["逻辑回归"]
    sweep = []
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        yp = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
        sweep.append((t, tp / (tp + fn), fp / (fp + tn), tp / (tp + fp), accuracy_score(y, yp)))
        print(f"  阈值 {t:.1f}：dirty 召回 {tp / (tp + fn):.1%}，clean 误报率 {fp / (fp + tn):.1%}，"
              f"dirty 精确率 {tp / (tp + fp):.1%}，准确率 {accuracy_score(y, yp):.1%}，漏报 {fn}，误报 {fp}")
    si = 100 * p
    print("  按积灰概率 SI = 100 × p(dirty) 划分清洗等级（阈值沿用 Khan 等 2026 的 30 / 60）：")
    bands = [("不清洗   SI<30", si < 30), ("轻度清洗 30<=SI<60", (si >= 30) & (si < 60)), ("全面清洗 SI>=60", si >= 60)]
    band_stats = []
    for name, m in bands:
        band_stats.append((name, int(m.sum()), int(y[m].sum()), int((y[m] == 0).sum())))
        print(f"    {name}：{int(m.sum())} 张，其中标注 dirty {int(y[m].sum())}、clean {int((y[m] == 0).sum())}"
              f"（dirty 占 {y[m].mean():.1%}）")

    make_figures(rows, y, X, keys, P, p, sweep, band_stats, rand_res, grp_res, shift, z, orig)
    print("\n图已保存：fig_dataset_audit.png，fig_cleaning_decision.png")


def make_figures(rows, y, X, keys, P, p, sweep, band_stats, rand_res, grp_res, shift, z, orig):
    fig = plt.figure(figsize=(13, 9.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25])
    # 样例图：每类取 4 张
    rng = np.random.default_rng(3)
    for r_i, cls in enumerate(["clean", "dirty"]):
        idx = [i for i, r in enumerate(rows) if r["cls"] == cls]
        pick = rng.choice(idx, 4, replace=False)
        for j, i in enumerate(pick):
            ax = fig.add_subplot(gs[r_i, j])
            im = Image.open(rows[i]["path"]).convert("RGB")
            im.thumbnail((480, 480))
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            tag = {"phone": "手机原图", "WPE": "编辑器另存", "11zon": "11zon 导出"}[P[i]]
            ax.set_title(f"{'清洁 clean' if cls == 'clean' else '积灰 dirty'}｜{tag}", fontsize=10)
    # 饱和度分布
    ax = fig.add_subplot(gs[2, :2])
    sat = X[:, keys.index("sat_mean")]
    bins = np.linspace(0, 0.8, 33)
    for mask, lab, col in [((P == "phone"), "clean·手机原图", "#2b6cb0"),
                           ((y == 0) & (P == "11zon"), "clean·11zon 导出", "#63b3ed"),
                           ((P == "WPE"), "dirty·编辑器另存", "#dd6b20"),
                           ((y == 1) & (P == "11zon"), "dirty·11zon 导出", "#c53030")]:
        ax.hist(sat[mask], bins=bins, alpha=0.55, label=f"{lab}（{int(mask.sum())}）", color=col, density=True)
    ax.set_xlabel("平均饱和度 sat_mean")
    ax.set_ylabel("密度")
    ax.set_title("积灰组件饱和度偏低，但不同导出方式的分布也不一样", fontsize=11)
    ax.legend(fontsize=8)
    # 处理方式构成
    ax = fig.add_subplot(gs[2, 2:])
    cats = [("phone", "保留手机 EXIF\n的原图"), ("WPE", "Windows 照片\n编辑器另存"), ("11zon", "无 EXIF 的\n11zon 导出")]
    xs = np.arange(len(cats))
    clean_v = [int(((y == 0) & (P == c)).sum()) for c, _ in cats]
    dirty_v = [int(((y == 1) & (P == c)).sum()) for c, _ in cats]
    ax.bar(xs - 0.18, clean_v, 0.36, label="clean", color="#2b6cb0")
    ax.bar(xs + 0.18, dirty_v, 0.36, label="dirty", color="#c53030")
    for x, v in zip(xs - 0.18, clean_v):
        ax.text(x, v + 5, str(v), ha="center", fontsize=9)
    for x, v in zip(xs + 0.18, dirty_v):
        ax.text(x, v + 5, str(v), ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([c[1] for c in cats])
    ax.set_ylabel("图像数")
    ax.set_ylim(0, 500)
    ax.set_title("文件处理痕迹与类别高度相关：只看元数据也能判对 90.5%", fontsize=11)
    ax.legend()
    fig.suptitle("光伏组件积灰图像：样例、饱和度分布与文件处理痕迹审计", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(HERE, "fig_dataset_audit.png"), dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ts = [s[0] for s in sweep]
    ax.plot(ts, [s[1] for s in sweep], "o-", label="dirty 召回（该清洗的被找出）", color="#c53030")
    ax.plot(ts, [s[2] for s in sweep], "s-", label="clean 误报率（不该清洗的被派去清洗）", color="#2b6cb0")
    ax.plot(ts, [s[4] for s in sweep], "^--", label="准确率", color="#4a5568")
    ax.axvline(0.5, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("判为 dirty 的概率阈值")
    ax.set_ylim(0, 1.02)
    ax.set_title("阈值越低漏报越少，误报越多", fontsize=11)
    ax.legend(fontsize=8, loc="center left")

    ax = axes[1]
    labels = [b[0].split()[0] for b in band_stats]
    xs = np.arange(len(band_stats))
    d = [b[2] for b in band_stats]
    c = [b[3] for b in band_stats]
    ax.bar(xs, c, 0.55, label="标注 clean", color="#2b6cb0")
    ax.bar(xs, d, 0.55, bottom=c, label="标注 dirty", color="#c53030")
    for x, b in zip(xs, band_stats):
        ax.text(x, b[1] + 6, f"{b[1]} 张", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["不清洗\nSI<30", "轻度清洗\n30≤SI<60", "全面清洗\nSI≥60"])
    ax.set_ylabel("图像数")
    ax.set_ylim(0, 560)
    ax.set_title("按积灰概率 SI 划分三档清洗建议", fontsize=11)
    ax.legend(fontsize=8)

    ax = axes[2]
    names = ["多数类基线", "逻辑回归", "随机森林"]
    xs = np.arange(3)
    ax.bar(xs - 0.2, [rand_res[k][0] for k in names], 0.4, label="随机切分（10 次均值）", color="#90cdf4")
    ax.bar(xs + 0.2, [grp_res[k][0] for k in names], 0.4, label="按拍摄分组 5 折", color="#2b4c7e")
    pz = y[z]
    lr_shift = shift[("逻辑回归", "orig->11zon")]
    rf_shift = shift[("随机森林", "orig->11zon")]
    ax.scatter([1.2 + 0.2], [accuracy_score(pz, lr_shift >= 0.5)], marker="D", s=60, color="#dd6b20",
               label="跨处理迁移：逻辑回归", zorder=3)
    ax.scatter([2.2 + 0.2], [accuracy_score(pz, rf_shift >= 0.5)], marker="D", s=60, color="#c53030",
               label="跨处理迁移：随机森林", zorder=3)
    for x, k in zip(xs, names):
        ax.text(x - 0.2, rand_res[k][0] + 0.015, f"{rand_res[k][0]:.1%}", ha="center", fontsize=8)
        ax.text(x + 0.2, grp_res[k][0] + 0.015, f"{grp_res[k][0]:.1%}", ha="center", fontsize=8)
    ax.text(1.4, accuracy_score(pz, lr_shift >= 0.5) - 0.06, f"{accuracy_score(pz, lr_shift >= 0.5):.1%}", ha="center", fontsize=8)
    ax.text(2.4, accuracy_score(pz, rf_shift >= 0.5) - 0.06, f"{accuracy_score(pz, rf_shift >= 0.5):.1%}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(names)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("准确率")
    ax.set_title("同分布切分分数高，换一种图像导出方式就掉下来", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("从分类准确率到清洗决策", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(HERE, "fig_cleaning_decision.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
