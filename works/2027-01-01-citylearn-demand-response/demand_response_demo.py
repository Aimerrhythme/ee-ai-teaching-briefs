#!/usr/bin/env python3
"""社区共享储能需求响应：无控制、规则控制与表格型 Q-learning。
全部数据为合成数据；这是受 CityLearn 启发的简化课堂模型，不调用 CityLearn。
依赖：numpy、matplotlib。
运行：python demand_response_demo.py
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
CAP = 120.0          # kWh
PMAX = 30.0          # kW
ETA = 0.95           # 充电、放电单向效率
E0 = 0.5 * CAP
EMIN, EMAX = 0.1 * CAP, 0.9 * CAP
EXPORT = 0.25        # 元/kWh，教学假设
ACTIONS = np.array([-30., -15., 0., 15., 30.])  # 正为充电，负为放电
PRICE = np.full(24, 0.65)
PRICE[0:7] = 0.35
PRICE[22:24] = 0.35
PRICE[10:12] = 1.00
PRICE[17:22] = 1.10
SOC_EDGES = np.array([0.2, 0.35, 0.5, 0.65, 0.8])
NET_EDGES = np.array([15., 45., 70.])
N_SOC, N_NET = 6, 4
THRESHOLD = 60.0

def gauss(h, mu, sd):
    return np.exp(-0.5 * ((h - mu) / sd) ** 2)

def make_day(rng):
    h = np.arange(24, dtype=float)
    b1 = 10 + 10*gauss(h, 8, 1.5) + 30*gauss(h, 19.5, 1.8)
    b2 = 7 + 27*gauss(h, 13, 3.5) + 5*gauss(h, 18, 1.5)
    b3 = 9 + 8*gauss(h, 7.5, 1.2) + 22*gauss(h, 20, 2.0) + np.where((h >= 21) & (h <= 22), 8, 0)
    load = np.array([b1, b2, b3])
    scale = rng.uniform(0.85, 1.15, size=(3, 1))
    load = np.maximum(0, load*scale + rng.normal(0, 1.2, size=load.shape))
    solar = np.where((h >= 7) & (h <= 17), np.sin(np.pi*(h-6.5)/11.5), 0.)
    pv = 85 * rng.uniform(0.45, 1.05) * solar * rng.uniform(0.95, 1.05, size=24)
    return load, pv

def bounds(t, e):
    """返回本小时可执行的电池功率范围，并保证日末能回到初始电量。"""
    remaining = 23 - t
    lo = max(EMIN, E0 - remaining*PMAX*ETA)
    hi = min(EMAX, E0 + remaining*PMAX/ETA)

    def to_power(target):
        d = target - e
        return d / ETA if d >= 0 else d * ETA
    lower = max(-PMAX, to_power(lo))
    upper = min(PMAX, to_power(hi))
    if lower > upper:
        # 仅容忍浮点误差：所需功率恰好等于边界功率
        assert lower - upper < 1e-7, (t, e, lower, upper)
        value = float(np.clip(lower, -PMAX, PMAX))
        return value, value
    return lower, upper

def cost_of(g, t):
    return float(max(g, 0.)*PRICE[t] - max(-g, 0.)*EXPORT)

def step(t, e, net, requested):
    lo, hi = bounds(t, e)
    p = float(np.clip(requested, lo, hi))
    en = e + (p*ETA if p >= 0 else p/ETA)
    if t == 23:
        assert abs(en-E0) < 1e-6
        en = E0
    assert EMIN-1e-7 <= en <= EMAX+1e-7
    g = net[t] + p
    return en, p, g, cost_of(g, t)

def state(t, e, net):
    s = int(np.searchsorted(SOC_EDGES, e/CAP, side="right"))
    n = int(np.searchsorted(NET_EDGES, net[t], side="right"))
    return t, s, n

def train(days, seed, penalty, episodes=6000):
    days = [list(map(float, d)) for d in days]
    rng = np.random.default_rng(seed)
    q = np.zeros((24, N_SOC, N_NET, len(ACTIONS)))
    counts = np.zeros_like(q, dtype=np.int64)
    for ep in range(episodes):
        net = days[int(rng.integers(len(days)))]
        eps = max(0.05, 1.0 - 0.95*ep/(0.7*episodes))
        e = E0
        for t in range(24):
            st = state(t, e, net)
            if rng.random() < eps:
                a = int(rng.integers(len(ACTIONS)))
            else:
                a = int(np.argmax(q[st]))
            en, p, g, c = step(t, e, net, ACTIONS[a])
            reward = -(c + penalty*max(0., g-THRESHOLD)**2)/20.
            target = reward
            if t < 23:
                target += float(np.max(q[state(t+1, en, net)]))
            counts[st][a] += 1
            alpha = max(0.03, counts[st][a] ** -0.6)
            q[st][a] += alpha*(target-q[st][a])
            e = en
    return q

def rule_price(t, e, net):
    if PRICE[t] <= 0.35:
        return PMAX
    if PRICE[t] >= 1.0:
        return -min(PMAX, max(net[t], 0.))
    if net[t] < 0:
        return min(PMAX, -net[t])
    return 0.

def rule_flat(t, e, net):
    # 净负荷低于 30 kW 时充电，高于 55 kW 时放电
    if net[t] < 30:
        return min(PMAX, 30-net[t])
    if net[t] > 55:
        return -min(PMAX, net[t]-55)
    return 0.

def learned(q):
    def policy(t, e, net):
        return float(ACTIONS[int(np.argmax(q[state(t, e, net)]))])
    return policy

def simulate(data, policy, control=True):
    load, pv = data
    net = load.sum(axis=0)-pv
    e = E0
    gs, ps, soc = [], [], [e/CAP]
    costs = []
    clipped = 0
    for t in range(24):
        req = policy(t, e, net) if control else 0.
        if control:
            en, p, g, c = step(t, e, net, req)
            clipped += int(abs(p-req) > 1e-7)
        else:
            en, p, g, c = e, 0., float(net[t]), cost_of(float(net[t]), t)
        gs.append(g); ps.append(p); costs.append(c); soc.append(en/CAP)
        e = en
    g, p = np.array(gs), np.array(ps)
    if control:
        assert abs(e-E0) < 1e-6
    return dict(grid=g, battery=p, soc=np.array(soc), cost=float(np.sum(costs)), clipped=clipped)

def metrics(r):
    g = r["grid"]
    return dict(
        cost=r["cost"],
        peak=float(g.max()),
        spread=float(g.max()-g.min()),
        export=float(np.maximum(-g, 0).sum()),
        throughput=float(np.abs(r["battery"]).sum()),
        exceed=int(np.sum(g > THRESHOLD)),
    )

def main():
    train_rng = np.random.default_rng(100)
    train_data = [make_day(train_rng) for _ in range(100)]
    val_rng = np.random.default_rng(200)
    test_rng = np.random.default_rng(300)
    val_data = [make_day(val_rng) for _ in range(20)]
    test_data = [make_day(test_rng) for _ in range(30)]
    train_nets = [l.sum(axis=0)-pv for l, pv in train_data]

    base = {
        "无控制": (lambda t,e,n: 0., False),
        "分时电价规则": (rule_price, True),
        "平滑净负荷规则": (rule_flat, True),
    }
    val_log = {}
    candidates = [0.002, 0.005, 0.01, 0.02]
    # 验证集选择峰值惩罚：在固定训练条件下，选择满足
    # 电费不超过无控制电费的候选中平均日峰值最低者。
    trained = {}
    for pen in [0.0]+candidates:
        trained[pen] = train(train_nets, 11, pen)
        vals = [metrics(simulate(d, learned(trained[pen]))) for d in val_data]
        val_log[str(pen)] = {k: float(np.mean([v[k] for v in vals])) for k in ["cost","peak","spread"]}
    base_val_cost = float(np.mean([simulate(d, base["无控制"][0], False)["cost"] for d in val_data]))
    feasible = [pen for pen in candidates if val_log[str(pen)]["cost"] <= base_val_cost]
    chosen = min(feasible, key=lambda x: val_log[str(x)]["peak"]) if feasible else min(candidates, key=lambda x: val_log[str(x)]["cost"])

    policies = dict(base)
    policies["Q-learning（仅电费）"] = (learned(trained[0.0]), True)
    policies["Q-learning（电费+峰值）"] = (learned(trained[chosen]), True)

    runs, summary = {}, {}
    for name, (pol, ctrl) in policies.items():
        runs[name] = [simulate(d, pol, ctrl) for d in test_data]
        ms = [metrics(r) for r in runs[name]]
        summary[name] = {k: float(np.mean([m[k] for m in ms])) for k in
                         ["cost","peak","spread","export","throughput","exceed"]}
        summary[name]["overall_peak"] = float(max(r["grid"].max() for r in runs[name]))
        summary[name]["clipped_fraction"] = float(np.mean([r["clipped"]/24 for r in runs[name]]))

    b = summary["无控制"]
    for name, s in summary.items():
        for k in ["cost","peak","spread"]:
            s[k+"_reduction_pct"] = 100*(b[k]-s[k])/b[k]
        pair = np.array([r["cost"] for r in runs[name]])
        rule = np.array([r["cost"] for r in runs["分时电价规则"]])
        s["days_cheaper_than_price_rule"] = int(np.sum(pair < rule-1e-8))

    seeds = {}
    for label, pen in [("Q-learning（仅电费）",0.0),("Q-learning（电费+峰值）",chosen)]:
        vals=[]
        for seed in [11,12,13]:
            q = trained[pen] if seed == 11 else train(train_nets, seed, pen)
            ms=[metrics(simulate(d, learned(q))) for d in test_data]
            vals.append(dict(seed=seed, **{k:float(np.mean([m[k] for m in ms])) for k in ["cost","peak","spread"]}))
        seeds[label]=vals

    print("合成数据；时间步长 1 h；训练 100 天，验证 20 天，测试 30 天")
    print(f"电池容量 {CAP:.0f} kWh；功率上限 {PMAX:.0f} kW；SOC 0.1–0.9；初始与结束 SOC 0.5；单向效率 {ETA}")
    print("电价（元/kWh）：", PRICE.tolist(), "；上网收益", EXPORT)
    all_load=np.array([d[0] for d in test_data])
    all_pv=np.array([d[1] for d in test_data])
    print(f"三栋测试楼平均日负荷：{np.round(all_load.sum(axis=2).mean(axis=0),2).tolist()} kWh")
    print(f"测试日平均社区负荷 {all_load.sum(axis=(1,2)).mean():.2f} kWh；平均光伏 {all_pv.sum(axis=1).mean():.2f} kWh")
    print(f"验证集无控制平均电费 {base_val_cost:.2f} 元")
    print("验证集惩罚系数比较：")
    for k,v in val_log.items():
        print(k, json.dumps({a:round(z,3) for a,z in v.items()},ensure_ascii=False))
    print("选定峰值惩罚系数：",chosen)
    print("测试集日均值（主模型种子 11）：")
    print("策略 | 电费/元 | 电费降幅/% | 日购电峰值/kW | 峰值降幅/% | 峰谷差/kW | 峰谷差降幅/% | 上网电量/kWh | 电池吞吐/kWh | 超60kW小时数 | 全测试最高峰值/kW | 动作修正比例/% | 比分时电价规则便宜的天数")
    for name,s in summary.items():
        keys=["cost","cost_reduction_pct","peak","peak_reduction_pct","spread","spread_reduction_pct","export","throughput","exceed","overall_peak"]
        print(name+" | "+" | ".join(f"{s[k]:.2f}" for k in keys)+f" | {100*s['clipped_fraction']:.2f} | {s['days_cheaper_than_price_rule']}")
    print("不同训练种子的测试结果：")
    for name, vals in seeds.items():
        for v in vals:
            print(name, v["seed"], *(f"{v[k]:.2f}" for k in ["cost","peak","spread"]))
        print(name,"均值±样本标准差",
              "; ".join(f"{k}={np.mean([v[k] for v in vals]):.2f}±{np.std([v[k] for v in vals],ddof=1):.2f}" for k in ["cost","peak","spread"]))

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((f for f in ["Noto Sans CJK SC","Noto Serif CJK SC","WenQuanYi Zen Hei","SimHei"] if f in fonts),None)
    if zh:
        plt.rcParams["font.family"]=zh
    plt.rcParams["axes.unicode_minus"]=False
    h=np.arange(24)
    fig, ax=plt.subplots(3,1,figsize=(11,10),sharex=True,gridspec_kw={"height_ratios":[1,2,1.4]})
    load,pv=test_data[0]
    ax[0].plot(h,load.sum(axis=0),label="三栋建筑总负荷",color="#444444")
    ax[0].plot(h,pv,label="光伏出力",color="#e39b19")
    ax[0].set_ylabel("功率 / kW")
    ax[0].set_title("首个测试日：合成社区负荷、光伏与共享储能控制")
    colors=["#333333","#d95f02","#1b9e77","#7570b3","#1f78b4"]
    for (name,rs),c in zip(runs.items(),colors):
        ax[1].plot(h,rs[0]["grid"],label=name,color=c,linewidth=1.8)
        ax[2].step(np.arange(25),rs[0]["soc"],where="post",label=name,color=c,linewidth=1.6)
    ax[1].axhline(THRESHOLD,color="gray",linestyle="--",linewidth=1,label="峰值奖励惩罚阈值 60 kW")
    ax[1].set_ylabel("社区净购电功率 / kW")
    ax[2].set_ylabel("电池 SOC")
    ax[2].set_xlabel("时刻 / h")
    ax[2].set_xticks(range(0,25,2))
    for a in ax:
        a.grid(alpha=.25)
        a.legend(loc="best",fontsize=8,ncol=2)
    fig.tight_layout()
    fig.savefig(HERE/"fig_community_dispatch.png",dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5.5))
    for (name,s),c in zip(summary.items(),colors):
        ax.scatter(s["cost"],s["peak"],s=90,color=c,label=name)
    ax.set_xlabel("测试集平均日净电费 / 元")
    ax.set_ylabel("测试集平均日购电峰值 / kW")
    ax.set_title("30 个测试日：电费与削峰之间的权衡（越靠左下越好）")
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE/"fig_cost_peak_tradeoff.png",dpi=150)
    plt.close(fig)
    print("已检查：所有受控日的 SOC 均在限定范围内，日末 SOC 回到 0.5。")

if __name__=="__main__":
    main()
