#!/usr/bin/env python3
"""光伏组件红外热成像故障分类：Raptor Maps InfraredSolarModules 真实数据。

多数类基线 / 手工热分布特征 + 随机森林 / 轻量 CNN（普通交叉熵 vs 类别加权）。
数据：https://github.com/RaptorMaps/InfraredSolarModules （MIT）
用法：
  python pv_ir_demo.py --data 2020-02-14_InfraredSolarModules.zip --outdir .
不提供 --data 时，依次查找 PV_IR_ZIP 环境变量、脚本目录下 ir_cache/ 中的压缩包；
仍没有则从固定提交下载到 ir_cache/。原始数据不提交到本仓库。
依赖：numpy、scikit-learn、Pillow、matplotlib、PyTorch
"""
import argparse
import copy
import hashlib
import io
import json
import os
import time
import urllib.request
import warnings
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
COMMIT = "88e2d1febbcefe401c17ec80b8973f36a02a1653"
FNAME = "2020-02-14_InfraredSolarModules.zip"
URL = f"https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/{COMMIT}/{FNAME}"

CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi", "Diode",
           "Diode-Multi", "Shadowing", "Vegetation", "Soiling", "Cracking", "Offline-Module"]
ZH = ["正常", "单电池片热斑", "多电池片热斑", "薄膜单热斑", "薄膜多热斑", "单旁路二极管",
      "多旁路二极管", "阴影", "植被遮挡", "污秽", "裂纹", "离线组件"]
# 数据集发布页面 README 中列出的数量，仅用于核对
DECLARED = {"Cell": 1877, "Cell-Multi": 1288, "Cracking": 941, "Hot-Spot": 251,
            "Hot-Spot-Multi": 247, "Shadowing": 1056, "Diode": 1499, "Diode-Multi": 175,
            "Vegetation": 1639, "Soiling": 205, "Offline-Module": 828, "No-Anomaly": 10000}
# 教学用的粗粒度归并，不是数据集原始标签
COARSE_NAMES = ["正常", "热斑", "二极管", "遮挡与污秽", "裂纹与离线"]
COARSE_MAP = np.array([0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4])


def log(*args):
    print(*args, flush=True)


def setup_font():
    for f in sorted(font_manager.findSystemFonts()):
        if "NotoSansCJK-Regular" in f:
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


def find_data(path):
    for c in [path, os.environ.get("PV_IR_ZIP"), os.path.join(HERE, "ir_cache", FNAME)]:
        if c:
            if os.path.isfile(c):
                return c
            raise FileNotFoundError(c)
    cache = os.path.join(HERE, "ir_cache")
    os.makedirs(cache, exist_ok=True)
    dest = os.path.join(cache, FNAME)
    urllib.request.urlretrieve(URL, dest)
    return dest


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    log("数据压缩包 SHA256:", hashlib.sha256(raw).hexdigest())
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        meta = json.loads(z.read("InfraredSolarModules/module_metadata.json"))
        items = sorted(meta.items(), key=lambda kv: int(kv[0]))
        images, labels, sizes, modes, file_hashes = [], [], Counter(), Counter(), []
        for _, v in items:
            b = z.read("InfraredSolarModules/" + v["image_filepath"])
            im = Image.open(io.BytesIO(b))
            sizes[im.size] += 1
            modes[im.mode] += 1
            images.append(np.asarray(im.convert("L"), dtype=np.uint8))
            labels.append(CLASSES.index(v["anomaly_class"]))
            file_hashes.append(hashlib.md5(b).hexdigest())
    X = np.stack(images)
    y = np.array(labels, dtype=np.int64)
    log(f"图像总数: {len(X)}; 尺寸(宽,高): {dict(sizes)}; 模式: {dict(modes)}")
    log("类别 | 说明文件数量 | 实际数量 | 差值")
    for c, name in enumerate(CLASSES):
        n = int((y == c).sum())
        log(f"{name} | {DECLARED[name]} | {n} | {n - DECLARED[name]:+d}")
    log(f"完全相同文件的多余副本: {len(y) - len(set(file_hashes))}")
    mapping, groups = {}, []
    members = defaultdict(list)
    for i, a in enumerate(X):
        h = hashlib.md5(a.tobytes()).hexdigest()
        if h not in mapping:
            mapping[h] = len(mapping)
        groups.append(mapping[h])
        members[mapping[h]].append(i)
    dup = [m for m in members.values() if len(m) > 1]
    conflicts = [m for m in dup if len(set(y[m])) > 1]
    log(f"解码像素完全相同: {len(dup)} 组, 涉及 {sum(map(len, dup))} 张, "
        f"多余副本 {sum(len(m)-1 for m in dup)} 张; 其中标签冲突 {len(conflicts)} 组")
    for m in conflicts:
        log("  标签冲突: " + ", ".join(f"images/{items[i][0]}.jpg={CLASSES[y[i]]}" for i in m))
    return X, y, np.array(groups)


def split(y, groups):
    """按完全相同像素分组，以组内第一张图的标签做分层，切成约 70/15/15。"""
    rng = np.random.default_rng(SEED)
    G = int(groups.max()) + 1
    first = np.array([0] * G)
    seen = np.zeros(G, dtype=bool)
    for i, g in enumerate(groups):
        if not seen[g]:
            first[g] = i
            seen[g] = True
    gy = y[first]
    assign = np.zeros(G, dtype=int)
    for c in range(len(CLASSES)):
        ids = np.flatnonzero(gy == c)
        rng.shuffle(ids)
        ntr, nva = int(round(.70 * len(ids))), int(round(.15 * len(ids)))
        assign[ids[ntr:ntr+nva]] = 1
        assign[ids[ntr+nva:]] = 2
    parts = [np.flatnonzero(assign[groups] == k) for k in range(3)]
    log("\n切分 | 训练 | 验证 | 测试")
    for c, name in enumerate(CLASSES):
        log(f"{name} | " + " | ".join(str(int((y[p] == c).sum())) for p in parts))
    log("合计 | " + " | ".join(str(len(p)) for p in parts))
    for i in range(3):
        for j in range(i+1, 3):
            overlap = len(set(groups[parts[i]]) & set(groups[parts[j]]))
            assert overlap == 0
    log("训练/验证/测试之间相同像素图像重叠: 0")
    return parts


def manual_features(X):
    """统计亮度、相对热点面积、上下三段与左右三列的空间分布。"""
    a = X.astype(np.float32) / 255.0
    flat = a.reshape(len(a), -1)
    q = np.percentile(flat, [5, 25, 50, 75, 95], axis=1).T
    med = q[:, 2]
    rows = a.mean(axis=2)
    cols = a.mean(axis=1)
    row_seg = np.stack([s.mean(axis=1) for s in np.array_split(rows, 3, axis=1)], axis=1)
    col_seg = np.stack([s.mean(axis=1) for s in np.array_split(cols, 3, axis=1)], axis=1)
    feats = [flat.mean(1), flat.std(1), flat.min(1), flat.max(1)]
    feats += [q[:, k] for k in range(5)]
    feats += [flat.max(1) - med, (flat > med[:, None] + .15).mean(1),
              (flat < med[:, None] - .15).mean(1)]
    feats += [np.abs(np.diff(a, axis=1)).mean((1, 2)),
              np.abs(np.diff(a, axis=2)).mean((1, 2)), rows.std(1), cols.std(1)]
    feats += [row_seg[:, k] - med for k in range(3)]
    feats += [col_seg[:, k] - med for k in range(3)]
    # 各三分之一横带内部的最大亮度与标准差
    for s in np.array_split(a, 3, axis=1):
        f = s.reshape(len(a), -1)
        feats += [f.max(1) - med, f.std(1)]
    return np.stack(feats, axis=1).astype(np.float32)


def to_tensor(X):
    a = torch.from_numpy(X.astype(np.float32) / 255.0)
    mean = a.mean((1, 2), keepdim=True)
    std = a.std((1, 2), unbiased=False, keepdim=True)
    rel = (a - mean) / std.clamp_min(.02)
    return torch.stack([(a - .5) / .25, rel], dim=1)


class TinyCNN(nn.Module):
    def __init__(self, n=12):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]

        self.net = nn.Sequential(
            *block(2, 16), nn.MaxPool2d(2),     # 40x24 -> 20x12
            *block(16, 32), nn.MaxPool2d(2),    # 20x12 -> 10x6
            *block(32, 48),
            nn.AdaptiveAvgPool2d((5, 3)), nn.Flatten(),
            nn.Dropout(.2), nn.Linear(48 * 5 * 3, 48), nn.ReLU(),
            nn.Dropout(.2), nn.Linear(48, n))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict(model, T):
    model.eval()
    out = [torch.softmax(model(T[i:i+512]), dim=1) for i in range(0, len(T), 512)]
    return torch.cat(out).numpy()


def train_cnn(T, y, tr, va, epochs, weighted):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = TinyCNN()
    counts = np.bincount(y[tr], minlength=len(CLASSES))
    w = None
    if weighted:
        ww = 1.0 / np.sqrt(counts.astype(np.float64))
        ww = ww / (ww * counts).sum() * counts.sum()
        w = torch.tensor(ww, dtype=torch.float32)
        log("训练集类别权重: " + ", ".join(f"{c}={v:.3f}" for c, v in zip(CLASSES, ww)))
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.from_numpy(y)
    best, best_state, best_epoch = -1., None, 0
    history = []
    name = "加权 CNN" if weighted else "普通 CNN"
    log(f"\n开始训练 {name}; 参数量 {sum(p.numel() for p in model.parameters())}; epochs={epochs}")
    start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(tr)
        total = 0.
        for k in range(0, len(order), 128):
            ids = order[k:k+128]
            xb = T[ids].clone()
            # 仅训练集做随机水平、垂直翻转
            h = torch.from_numpy(rng.random(len(ids)) < .5)
            v = torch.from_numpy(rng.random(len(ids)) < .5)
            xb[h] = xb[h].flip(-1)
            xb[v] = xb[v].flip(-2)
            opt.zero_grad()
            loss = loss_fn(model(xb), yt[ids])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        sched.step()
        pv = predict(model, T[va]).argmax(1)
        acc = accuracy_score(y[va], pv)
        f1 = f1_score(y[va], pv, average="macro", labels=range(12), zero_division=0)
        history.append((f1, acc))
        if f1 > best:
            best, best_epoch = f1, ep
            best_state = copy.deepcopy(model.state_dict())
        log(f"{name} epoch {ep:02d}: loss={total/len(tr):.4f} val_acc={acc*100:.2f}% val_macroF1={f1*100:.2f}%")
    model.load_state_dict(best_state)
    log(f"{name} 选用验证集 macro-F1 最高的 epoch {best_epoch}; 用时 {time.time()-start:.1f} s")
    return model, np.array(history)


def pct(x):
    return f"{100*x:.2f}%"


def report(name, y, p):
    acc = accuracy_score(y, p)
    bal = np.mean([np.mean(p[y == c] == c) for c in range(12)])
    f1 = f1_score(y, p, average="macro", labels=range(12), zero_division=0)
    wf1 = f1_score(y, p, average="weighted", labels=range(12), zero_division=0)
    coarse = accuracy_score(COARSE_MAP[y], COARSE_MAP[p])
    log(f"{name} | 准确率 {pct(acc)} | 平衡准确率 {pct(bal)} | macro-F1 {pct(f1)} | "
        f"weighted-F1 {pct(wf1)} | 12类预测归并为5大类的准确率 {pct(coarse)}")


def binary(y, score, threshold):
    actual = y != 0
    alarm = score >= threshold
    tp = int((actual & alarm).sum())
    fn = int((actual & ~alarm).sum())
    fp = int((~actual & alarm).sum())
    tn = int((~actual & ~alarm).sum())
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    prec = tp / (tp + fp) if tp + fp else 0.
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, tpr=tpr, fpr=fpr, prec=prec)


def prior_precision(tpr, fpr, pi):
    d = tpr * pi + fpr * (1-pi)
    return tpr * pi / d if d else 0.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    torch.set_num_threads(args.threads)
    np.random.seed(SEED)
    setup_font()
    log(f"环境: torch {torch.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}; "
        f"CPU threads={args.threads}; seed={SEED}")

    X, y, groups = load(find_data(args.data))
    tr, va, te = split(y, groups)

    F = manual_features(X)
    log(f"\n手工特征维度: {F.shape[1]}")
    dummy = DummyClassifier(strategy="most_frequent").fit(F[tr], y[tr])
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=args.threads,
                                random_state=SEED).fit(F[tr], y[tr])
    log("随机森林训练完成")

    T = to_tensor(X)
    cnn, h0 = train_cnn(T, y, tr, va, args.epochs, weighted=False)
    wcnn, h1 = train_cnn(T, y, tr, va, args.epochs, weighted=True)

    probs = {
        "多数类基线": dummy.predict_proba(F[te]),
        "手工特征随机森林": rf.predict_proba(F[te]),
        "普通 CNN": predict(cnn, T[te]),
        "加权 CNN": predict(wcnn, T[te]),
    }
    preds = {k: v.argmax(1) for k, v in probs.items()}
    log("\n=== 测试集 12 类结果 ===")
    for k, p in preds.items():
        report(k, y[te], p)

    log("\n=== 各类测试召回率与 F1 ===")
    recalls = {}
    columns = ["手工特征随机森林", "普通 CNN", "加权 CNN"]
    stats = {k: precision_recall_fscore_support(y[te], preds[k], labels=range(12), zero_division=0)
             for k in columns}
    for k in columns:
        recalls[k] = stats[k][1]
    log("类别 | 测试数 | 随机森林召回 | 普通CNN召回 | 加权CNN召回 | 普通CNN精确率 | 加权CNN精确率 | 普通CNN F1 | 加权CNN F1")
    for c, name in enumerate(CLASSES):
        r0, r1, r2 = stats[columns[0]], stats[columns[1]], stats[columns[2]]
        log(f"{name} | {(y[te]==c).sum()} | {pct(r0[1][c])} | {pct(r1[1][c])} | {pct(r2[1][c])} | "
            f"{pct(r1[0][c])} | {pct(r2[0][c])} | {pct(r1[2][c])} | {pct(r2[2][c])}")

    log("\n=== 五类语义归并结果（把 12 类预测直接映射，不重新训练）===")
    coarse_preds = {}
    yc = COARSE_MAP[y[te]]
    for k in columns:
        pc = COARSE_MAP[preds[k]]
        coarse_preds[k] = pc
        cm = confusion_matrix(yc, pc, labels=range(5))
        f1 = f1_score(yc, pc, average="macro", labels=range(5), zero_division=0)
        log(f"{k}: 准确率 {pct(accuracy_score(yc, pc))}, macro-F1 {pct(f1)}")
        for c, name in enumerate(COARSE_NAMES):
            log(f"  {name}: 正确 {cm[c,c]}/{cm[c].sum()} = {pct(cm[c,c]/cm[c].sum())}; "
                f"判为正常 {cm[c,0] if c else 0}")

    log("\n=== 混淆矩阵（行=真实，列=预测，顺序同下列类别）===")
    log(", ".join(CLASSES))
    cms = {}
    for k in ["普通 CNN", "加权 CNN"]:
        cm = confusion_matrix(y[te], preds[k], labels=range(12))
        cms[k] = cm
        log(k)
        for c, name in enumerate(CLASSES):
            log(f"{name}: " + " ".join(map(str, cm[c])))
        pairs = [(int(cm[i, j]), i, j) for i in range(12) for j in range(12) if i != j]
        log("最多的误判:")
        for n, i, j in sorted(pairs, reverse=True)[:8]:
            log(f"  {CLASSES[i]} -> {CLASSES[j]}: {n}")

    log("\n=== 异常筛查阈值（异常分数 = 1 - P(No-Anomaly)）===")
    models_val = {
        "普通 CNN": predict(cnn, T[va]),
        "加权 CNN": predict(wcnn, T[va]),
    }
    chosen = {}
    for k in ["普通 CNN", "加权 CNN"]:
        p = preds[k]
        cm = cms[k]
        tp = int(((y[te] != 0) & (p != 0)).sum())
        fn = int(((y[te] != 0) & (p == 0)).sum())
        fp = int(((y[te] == 0) & (p != 0)).sum())
        log(f"{k} argmax 二分类: TP={tp} FN={fn} FP={fp}; "
            f"异常召回 {pct(tp/(tp+fn))}; 正常误报率 {pct(fp/(fp + int(((y[te]==0)&(p==0)).sum())))}")
        sv = 1 - models_val[k][:, 0]
        st = 1 - probs[k][:, 0]
        # 在验证集上选择满足异常召回 >= 90% 的最高阈值
        valid_scores = np.sort(sv[y[va] != 0])[::-1]
        need = int(np.ceil(.90 * len(valid_scores)))
        threshold = float(valid_scores[need-1])
        chosen[k] = threshold
        for label, th in [("默认阈值 0.50", .50), ("验证集校准阈值", threshold)]:
            bv = binary(y[va], sv, th)
            b = binary(y[te], st, th)
            prec22 = prior_precision(b["tpr"], b["fpr"], .022)
            log(f"{k} | {label} {th:.4f} | 验证召回 {pct(bv['tpr'])} | "
                f"测试 TP={b['tp']} FN={b['fn']} FP={b['fp']} TN={b['tn']} | "
                f"召回 {pct(b['tpr'])} | 误报率 {pct(b['fpr'])} | 精确率 {pct(b['prec'])} | "
                f"假设异常占比2.2%时推算精确率 {pct(prec22)}")
        b = binary(y[te], st, threshold)
        # 每 10000 块组件的假想推算
        per = 10000
        log(f"{k} 假设每 {per} 块组件中 2.2% 异常，使用验证集校准阈值推算: "
            f"发现异常 {per*.022*b['tpr']:.1f}, 漏报 {per*.022*(1-b['tpr']):.1f}, "
            f"误报 {per*(1-.022)*b['fpr']:.1f}")

    log("\n=== 测试集人工扰动（扰动为人工施加，原始图像为真实数据）===")
    rng = np.random.default_rng(SEED)
    noisy = np.clip(X[te].astype(np.float32) + rng.normal(0, 10, X[te].shape), 0, 255).astype(np.uint8)
    blurred = np.stack([np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(radius=1)))
                        for a in X[te]])
    mean = X[te].astype(np.float32).mean((1, 2), keepdims=True)
    low = np.clip(mean + .5 * (X[te].astype(np.float32) - mean), 0, 255).astype(np.uint8)
    robust = {}
    for label, arr in [("原始", X[te]), ("高斯噪声 sigma=10/255", noisy),
                       ("高斯模糊 radius=1", blurred), ("对比度减半", low)]:
        tt = to_tensor(arr)
        robust[label] = []
        for k, model in [("普通 CNN", cnn), ("加权 CNN", wcnn)]:
            p = predict(model, tt).argmax(1)
            acc = accuracy_score(y[te], p)
            f1 = f1_score(y[te], p, average="macro", labels=range(12), zero_division=0)
            robust[label].append(acc)
            log(f"{label} | {k} | 准确率 {pct(acc)} | macro-F1 {pct(f1)}")

    # 图 1：真实样例，伪彩色仅用于显示
    rng = np.random.default_rng(SEED)
    fig = plt.figure(figsize=(15, 9.6))
    outer = fig.add_gridspec(4, 3, hspace=.32, wspace=.10)
    for c, name in enumerate(CLASSES):
        inner = outer[c // 3, c % 3].subgridspec(1, 3, wspace=.04)
        ids = rng.choice(np.flatnonzero(y == c), 3, replace=False)
        for j, i in enumerate(ids):
            ax = fig.add_subplot(inner[0, j])
            ax.imshow(X[i], cmap="inferno", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 1:
                ax.set_title(f"{ZH[c]}（{name}，n={int((y==c).sum())}）", fontsize=10)
    fig.suptitle("Raptor Maps InfraredSolarModules 真实红外图像样例（伪彩色；像素值不是绝对温度）",
                 fontsize=14, y=.97)
    fig.savefig(os.path.join(args.outdir, "fig_ir_samples.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 图 2：验证曲线、各类召回、加权 CNN 混淆矩阵
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.08], height_ratios=[1, 1.5],
                          hspace=.43, wspace=.30)
    ax = fig.add_subplot(gs[0, 0])
    ep = np.arange(1, args.epochs+1)
    ax.plot(ep, h0[:, 0]*100, marker="o", ms=3, label="普通 CNN")
    ax.plot(ep, h1[:, 0]*100, marker="s", ms=3, label="加权 CNN")
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("验证集 macro-F1（%）")
    ax.set_title("验证集 macro-F1 随训练变化")
    ax.grid(alpha=.25)
    ax.legend()

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(12)
    width = .26
    for j, k in enumerate(columns):
        ax.barh(pos + (j-1)*width, recalls[k]*100, height=width, label=k)
    ax.set_yticks(pos)
    ax.set_yticklabels([f"{z} {c}" for z, c in zip(ZH, CLASSES)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("测试集召回率（%）")
    ax.set_title("各类别召回率对比")
    ax.grid(axis="x", alpha=.25)
    ax.legend(loc="lower right", fontsize=9)

    ax = fig.add_subplot(gs[:, 1])
    cm = cms["加权 CNN"]
    norm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(12)); ax.set_yticks(range(12))
    ax.set_xticklabels(CLASSES, rotation=55, ha="right", fontsize=9)
    ax.set_yticklabels(CLASSES, fontsize=9)
    for i in range(12):
        for j in range(12):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > .55 else "black")
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("加权 CNN 测试集混淆矩阵\n（数字为图像数，颜色为按行归一化比例）")
    fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
    fig.savefig(os.path.join(args.outdir, "fig_ir_results.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    log("\n已保存 fig_ir_samples.png、fig_ir_results.png")


if __name__ == "__main__":
    main()
