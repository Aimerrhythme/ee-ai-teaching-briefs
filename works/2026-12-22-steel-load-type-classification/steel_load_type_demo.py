
#!/usr/bin/env python3
"""工业企业负荷类型分类：UCI 韩国钢厂 15 min 用电数据（2018 全年）。

课堂演示：
  1. 审计 Load_Type 标签：全年只有 3 种日标签模式，对应分时电价的时段表
  2. 复习功率因数与无功：用有功、滞后/超前无功核对功率因数列
  3. 规则基线 vs 随机森林；日历特征 vs 电气特征
  4. 随机切分 / 按天分组切分 / 按时间先后切分的对比，以及月份编码的季节外推问题

数据：https://archive.ics.uci.edu/dataset/851/steel%2Bindustry%2Benergy%2Bconsumption （CC BY 4.0）
脚本优先读取环境变量 STEEL_CSV，否则读取脚本目录下的 Steel_industry_data.csv，
都没有时从 UCI 下载 zip 到 steel_cache/。原始数据不提交到仓库。

依赖：numpy、pandas、scikit-learn、matplotlib
"""
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
UCI_ZIP = "https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip"
LABELS = ["Light_Load", "Medium_Load", "Maximum_Load"]
ABBR = {"Light_Load": "L", "Medium_Load": "m", "Maximum_Load": "X"}
ZH = {"Light_Load": "轻载", "Medium_Load": "中载", "Maximum_Load": "最大负荷"}


def load_data():
    path = os.environ.get("STEEL_CSV")
    if not path or not os.path.exists(path):
        path = os.path.join(HERE, "Steel_industry_data.csv")
    if not os.path.exists(path):
        cache = os.path.join(HERE, "steel_cache")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, "Steel_industry_data.csv")
        if not os.path.exists(path):
            print("下载 UCI 数据 ...")
            raw = urllib.request.urlopen(UCI_ZIP, timeout=120).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                z.extractall(cache)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["dt"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df = df.sort_values("dt").reset_index(drop=True)  # 原文件不是按时间顺序排列（每天 00:00 在当天末尾），必须按时间重排
    df["day"] = df["dt"].dt.date
    df["month"] = df["dt"].dt.month
    df["dow"] = df["dt"].dt.day_of_week
    df["slot"] = df["NSM"] // 900
    df["weekend"] = (df["WeekStatus"] == "Weekend").astype(int)
    df["winter"] = df["month"].isin([11, 12, 1, 2]).astype(int)
    pat = df.groupby("day")["Load_Type"].apply(lambda s: "".join(ABBR[x] for x in s))
    df["pattern"] = df["day"].map(pat)
    df["all_light"] = df["pattern"].str.count("L") == 96
    return df, pat


def runs(p):
    out, cur, start = [], p[0], 0
    for i, ch in enumerate(p):
        if ch != cur:
            out.append((cur, start, i))
            cur, start = ch, i
    out.append((cur, start, len(p)))
    hm = lambda s: "%02d:%02d" % divmod(s * 15, 60)
    name = {"L": "轻载", "m": "中载", "X": "最大负荷"}
    return "；".join(f"{name[c]} {hm(a)}–{hm(b)}" for c, a, b in out)


def tariff_rule(winter, slot, all_light):
    """按数据中观察到的时段边界写的规则（时间戳为 15 min 区间起点）。"""
    if all_light:
        return "Light_Load"
    if slot < 37 or slot >= 93:
        return "Light_Load"
    if not winter:
        if slot < 41: return "Medium_Load"
        if slot < 49: return "Maximum_Load"
        if slot < 53: return "Medium_Load"
        if slot < 69: return "Maximum_Load"
        return "Medium_Load"
    if slot < 41: return "Medium_Load"
    if slot < 49: return "Maximum_Load"
    if slot < 69: return "Medium_Load"
    if slot < 81: return "Maximum_Load"
    if slot < 89: return "Medium_Load"
    return "Maximum_Load"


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


def evaluate(y_true, y_pred):
    return dict(
        acc=accuracy_score(y_true, y_pred) * 100,
        f1=f1_score(y_true, y_pred, average="macro") * 100,
        rec=recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0) * 100,
    )


def fmt(name, r):
    rec = "/".join(f"{v:.1f}" for v in r["rec"])
    return f"{name:<30s} 准确率 {r['acc']:6.2f}%  宏平均F1 {r['f1']:6.2f}%  召回 轻/中/最大 = {rec}"


def main():
    df, pat = load_data()
    y = df["Load_Type"].values
    n = len(df)
    print("=" * 78)
    print("工业企业负荷类型分类：UCI Steel Industry Energy Consumption（2018 年，15 min）")
    print("=" * 78)
    print(f"样本数 {n}，时间 {df.dt.min()} ~ {df.dt.max()}，每天 {df.groupby('day').size().iloc[0]} 条")
    vc = df.Load_Type.value_counts()
    print("标签分布：" + "，".join(f"{ZH[k]} {vc[k]}（{vc[k]/n*100:.1f}%）" for k in LABELS))
    es = df.groupby("Load_Type").Usage_kWh.sum()
    es = es / es.sum() * 100
    print("各标签的用电量占比：" + "，".join(f"{ZH[k]} {es[k]:.1f}%" for k in LABELS))

    # ---------- 1. 标签审计 ----------
    print("\n[1] 标签审计：全年的日标签模式")
    days = df.groupby("day").agg(weekend=("weekend", "first"), month=("month", "first"))
    days["pattern"] = pat
    print(f"不同的日标签模式数：{pat.nunique()}")
    for p, g in days.groupby("pattern"):
        kind = "全天轻载" if p.count("L") == 96 else ("冬季时段表" if p[80] == "X" else "春夏秋时段表")
        months = sorted(g.month.unique())
        print(f"  {kind}：{len(g)} 天（周末 {int(g.weekend.sum())} 天，工作日 {int((1-g.weekend).sum())} 天），月份 {months}")
        print(f"    {runs(p)}")
    wk_allL = days[(days.weekend == 0) & (days.pattern.str.count("L") == 96)]
    print("  全天轻载的工作日：" + "、".join(str(d) for d in wk_allL.index))

    rule_sched = np.array([tariff_rule(w, s, False) for w, s in zip(df.winter, df.slot)])
    rule_oracle = np.array([tariff_rule(w, s, a) for w, s, a in zip(df.winter, df.slot, df.all_light)])
    print(f"  按时段表的规则（不区分休息日）全年准确率：{accuracy_score(y, rule_sched)*100:.2f}%")
    print(f"  时段表 + 已知哪些天全天轻载：全年准确率 {accuracy_score(y, rule_oracle)*100:.2f}%")

    # ---------- 2. 功率因数与无功 ----------
    print("\n[2] 功率因数与无功")
    P = df.Usage_kWh.values
    Ql = df["Lagging_Current_Reactive.Power_kVarh"].values
    Qc = df["Leading_Current_Reactive_Power_kVarh"].values
    den_l = np.sqrt(P**2 + Ql**2)
    pf_l = np.divide(P, den_l, out=np.full_like(P, np.nan), where=den_l > 0) * 100
    den_c = np.sqrt(P**2 + Qc**2)
    pf_c = np.divide(P, den_c, out=np.full_like(P, np.nan), where=den_c > 0) * 100
    print(f"  滞后功率因数列 vs P/sqrt(P^2+Q_lag^2)：平均绝对差 {np.nanmean(np.abs(pf_l - df['Lagging_Current_Power_Factor'])):.4f} 个百分点")
    print(f"  超前功率因数列 vs P/sqrt(P^2+Q_lead^2)：平均绝对差 {np.nanmean(np.abs(pf_c - df['Leading_Current_Power_Factor'])):.4f} 个百分点")
    print(f"  滞后无功>0 且超前无功>0 的记录：{int(((Ql>0)&(Qc>0)).sum())}；两者都为 0：{int(((Ql==0)&(Qc==0)).sum())}")
    net = Ql - Qc
    den_n = np.sqrt(P**2 + net**2)
    df["pf_net"] = np.divide(P, den_n, out=np.full_like(P, np.nan), where=den_n > 0) * 100
    df["leading"] = Qc > Ql
    print("  按标签统计（中位数）：")
    for scope, sub in [("全部", df), ("生产日", df[~df.all_light]), ("全天轻载日", df[df.all_light])]:
        for k, g in sub.groupby("Load_Type"):
            print(f"    {scope:<6s} {ZH[k]:<4s} n={len(g):5d}  用电量 {g.Usage_kWh.median():6.2f} kWh  "
                  f"净功率因数 {g.pf_net.median():6.2f}%  超前为主占比 {(g.leading).mean()*100:5.1f}%")
    prod_light = df[(~df.all_light) & (df.Load_Type == "Light_Load")]
    morn = prod_light[(prod_light.slot >= 33) & (prod_light.slot <= 36)]
    night = prod_light[~((prod_light.slot >= 33) & (prod_light.slot <= 36))]
    print(f"  生产日被标为轻载的 08:15–09:00：n={len(morn)}，用电量中位数 {morn.Usage_kWh.median():.2f} kWh")
    print(f"  生产日其余轻载时段：      n={len(night)}，用电量中位数 {night.Usage_kWh.median():.2f} kWh")
    prof = df[~df.all_light].groupby("slot").Usage_kWh.mean()
    for s in range(31, 38):
        h, m = divmod(s * 15, 60)
        lab = df[(~df.all_light) & (df.slot == s)].Load_Type.value_counts().to_dict()
        print(f"    生产日 {h:02d}:{m:02d} 平均用电 {prof[s]:6.2f} kWh  标签 {lab}")
    print(f"  CO2 列与用电量的相关系数：{df.Usage_kWh.corr(df['CO2(tCO2)']):.4f}")

    # ---------- 3/4. 分类与切分 ----------
    cal = ["slot", "month", "dow", "weekend"]
    calw = ["slot", "winter", "dow", "weekend"]  # 用冬季标记代替数字月份
    elec = ["Usage_kWh", "Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh",
            "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]
    idx = np.arange(n)
    cut = int(n * 0.7)
    splits = {
        "随机切分 70/30（分层）": train_test_split(idx, test_size=0.3, random_state=0, stratify=y),
        "按天分组切分 70/30": next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(df, y, groups=df.day)),
        "按时间先后切分 70/30": (idx[:cut], idx[cut:]),
    }
    print(f"\n按时间切分点：训练集到 {df.dt[cut-1]}，测试集从 {df.dt[cut]} 开始")
    results = {}
    importances = {}
    for sname, (tr, te) in splits.items():
        print(f"\n[3] {sname}：训练 {len(tr)} 条，测试 {len(te)} 条，测试集月份 {sorted(set(df.month.values[te]))}")
        d = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), y[tr])
        rows = [("Dummy（全判轻载）", evaluate(y[te], d.predict(np.zeros((len(te), 1)))))]
        rows.append(("规则：时段表（不看休息日）", evaluate(y[te], rule_sched[te])))
        sun = (df.dow.values == 6)
        rule_sun = np.array([tariff_rule(w, s, a) for w, s, a in zip(df.winter, df.slot, sun)])
        rows.append(("规则：时段表 + 周日全天轻载", evaluate(y[te], rule_sun[te])))
        for mname, cols in [("RF 日历特征（月份为数字）", cal), ("RF 日历特征（冬季标记代替月份）", calw),
                            ("RF 仅电气特征", elec), ("RF 日历 + 电气", cal + elec),
                            ("RF 日历（冬季标记）+ 电气", calw + elec)]:
            m = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
            m.fit(df[cols].values[tr], y[tr])
            rows.append((mname, evaluate(y[te], m.predict(df[cols].values[te]))))
            if mname == "RF 日历 + 电气":
                importances[sname] = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
        for mname, r in rows:
            print("  " + fmt(mname, r))
        results[sname] = rows
        imp = importances[sname]
        print("  RF 日历+电气 特征重要性：" + "，".join(f"{k} {v:.3f}" for k, v in imp.items()))

    # 时间切分下，冬季月份的错误
    tr, te = splits["按时间先后切分 70/30"]
    print("\n[4] 按时间切分的测试集（9 月中旬–12 月）按月份的准确率")
    for mname, cols in [("RF 日历特征（月份为数字）", cal), ("RF 日历特征（冬季标记代替月份）", calw),
                        ("RF 日历 + 电气", cal + elec), ("RF 仅电气特征", elec)]:
        m = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(df[cols].values[tr], y[tr])
        t = df.iloc[te].copy()
        t["ok"] = m.predict(df[cols].values[te]) == y[te]
        by_m = t.groupby("month").ok.mean() * 100
        print(f"  {mname:<28s} " + "  ".join(f"{k}月 {v:.1f}%" for k, v in by_m.items())
              + f"  | 全天轻载日 {t[t.all_light].ok.mean()*100:.1f}%  其余日 {t[~t.all_light].ok.mean()*100:.1f}%")

    make_figures(df, results)
    print("\n图已保存：fig_label_audit.png, fig_split_comparison.png")


def make_figures(df, results):
    setup_font()
    colors = {"Light_Load": "#4C9BE8", "Medium_Load": "#F2B134", "Maximum_Load": "#D9534F"}
    # 图 1：三种日模式的平均用电曲线 + 标签底色
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    days = df.groupby("day").pattern.first()
    groups = []
    for p in days.unique():
        kind = "全天轻载日" if p.count("L") == 96 else ("冬季时段表（生产日）" if p[80] == "X" else "春夏秋时段表（生产日）")
        groups.append((kind, p))
    order = {"春夏秋时段表（生产日）": 0, "冬季时段表（生产日）": 1, "全天轻载日": 2}
    groups.sort(key=lambda g: order[g[0]])
    hours = np.arange(96) * 0.25
    for ax, (kind, p) in zip(axes, groups):
        sub = df[df.pattern == p]
        prof = sub.groupby("slot").Usage_kWh.median()
        for s in range(96):
            ax.axvspan(s * 0.25, (s + 1) * 0.25, color=colors[sub[sub.slot == s].Load_Type.iloc[0]], alpha=0.18, lw=0)
        ax.plot(hours, prof.values, color="#222", lw=1.6)
        ax.set_title(f"{kind}，{days.eq(p).sum()} 天")
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("时刻（区间起点）")
    axes[0].set_ylabel("用电量中位数 (kWh/15 min)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=colors[k], alpha=0.35, label=f"{ZH[k]} {k}") for k in LABELS],
               loc="lower center", ncol=3, frameon=False)
    fig.suptitle("UCI 钢厂数据：三种日标签模式与实际用电曲线（底色 = Load_Type 标签）")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(HERE, "fig_label_audit.png"), dpi=130)
    plt.close(fig)

    # 图 2：三种切分下各方法准确率
    names = [r[0] for r in next(iter(results.values()))]
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.26
    xpos = np.arange(len(names))
    palette = ["#4C9BE8", "#7BC47F", "#D9534F"]
    for i, (sname, rows) in enumerate(results.items()):
        vals = [r[1]["acc"] for r in rows]
        bars = ax.bar(xpos + (i - 1) * w, vals, w, label=sname, color=palette[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels([nm.replace("（", "\n（") for nm in names], fontsize=9)
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper left", ncol=3, frameon=False)
    ax.set_title("同一数据、同一模型，换一种切分方式，准确率差别很大")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_split_comparison.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
