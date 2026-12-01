"""
锂电池 SOC 估计教学演示：LSTM vs 安时积分（库仑计数）vs OCV 查表
--------------------------------------------------------------------
* 数据：一阶 Thevenin 等效电路 + 集总热模型生成的**合成**工况数据（3 Ah 单体，1 Hz 仿真，5 s 抽样），
  非真实电池测量；OCV 曲线是手写的 NMC 风格查表，仅供教学。
* 依赖：numpy + PyTorch (CPU)。运行：python soc_lstm_cc_demo.py
"""
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(8)
Q_NOM = 3.0  # Ah，额定容量（BMS 认为的容量）
SOC_T = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
OCV_T = np.array([3.00, 3.30, 3.45, 3.55, 3.62, 3.67, 3.72, 3.80, 3.88, 3.96, 4.06, 4.18])
DT = 1.0      # 仿真步长 s
DEC = 5       # 抽样：每 5 s 一个模型输入点
WIN = 60      # LSTM 窗口：60 点 = 300 s


def ocv(s):
    return np.interp(s, SOC_T, OCV_T)


def inv_ocv(v):
    return np.interp(v, OCV_T, SOC_T)


def r_params(T, r_scale):
    k = np.exp(0.03 * (25.0 - T))          # 低温内阻变大
    return 0.020 * k * r_scale, 0.015 * k * r_scale, 30.0  # R0, R1, tau=R1*C1


def current_profile(rng, n_max):
    """分段常值的"类行驶工况"电流（A，放电为正），含再生制动与静置。"""
    I = np.empty(n_max)
    t = 0
    while t < n_max:
        d = rng.integers(5, 60)
        u = rng.random()
        if u < 0.10:
            val = 0.0
        elif u < 0.30:
            val = -rng.uniform(0.3, 3.0)      # 回馈充电
        else:
            val = rng.uniform(0.5, 9.0)       # 放电，最高 3C
        I[t:t + d] = val
        t += d
    return I


def simulate(rng, Ta, soc0=1.0, q_true=Q_NOM, r_scale=1.0, soc_end=0.05):
    n_max = 4 * 3600
    I = current_profile(rng, n_max)
    soc, v1, T = soc0, 0.0, Ta
    out = []
    for k in range(n_max):
        R0, R1, tau = r_params(T, r_scale)
        i = I[k]
        if soc > 0.98 and i < 0:   # 满电不再回馈
            i = 0.0
        v = ocv(soc) - v1 - i * R0
        out.append((soc, v, i, T))
        soc -= i * DT / (q_true * 3600.0)
        v1 += DT * (-v1 / tau + i * R1 / tau)
        T += DT * (i * i * (R0 + R1) - (T - Ta) / 3.0) / 60.0   # Rth=3 K/W, Cth=60 J/K
        if soc < soc_end or v < 2.8:
            break
    a = np.array(out)
    return dict(soc=a[:, 0], v=a[:, 1], i=a[:, 2], T=a[:, 3], Ta=Ta)


def measure(rng, cyc, i_bias=0.0):
    """加传感器噪声（V 5 mV、I 10 mA、T 0.2 °C）与可选电流偏置。"""
    n = len(cyc["v"])
    return dict(v=cyc["v"] + rng.normal(0, 0.005, n),
                i=cyc["i"] + rng.normal(0, 0.010, n) + i_bias,
                T=cyc["T"] + rng.normal(0, 0.2, n))


def coulomb_count(i_meas, soc0, q=Q_NOM):
    s = soc0 - np.cumsum(i_meas) * DT / (q * 3600.0)
    s = np.concatenate([[soc0], s[:-1]])
    return np.clip(s, 0, 1)


def decimate(x):
    n = len(x) // DEC * DEC
    return x[:n].reshape(-1, DEC).mean(1)


def features(meas):
    v, i, T = decimate(meas["v"]), decimate(meas["i"]), decimate(meas["T"])
    X = np.stack([(v - 3.6) / 0.4, i / 3.0, (T - 20) / 15], 1).astype(np.float32)
    # 窗口不足 WIN 时用首点重复填充
    Xp = np.concatenate([np.repeat(X[:1], WIN - 1, 0), X], 0)
    idx = np.arange(len(X))[:, None] + np.arange(WIN)[None, :]
    return Xp[idx]  # (N, WIN, 3)


class SOCLSTM(nn.Module):
    def __init__(self, h=48):
        super().__init__()
        self.lstm = nn.LSTM(3, h, num_layers=2, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x):
        o, _ = self.lstm(x)
        return torch.sigmoid(self.head(o[:, -1])).squeeze(-1)


def metrics(est, true):
    e = (est - true) * 100
    return np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2)), np.max(np.abs(e))


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    # ---------- 训练集：4 个环境温度 × 8 条工况，初值 SOC 0.6~1.0，容量/内阻 ±5% 随机 ----------
    train_X, train_y = [], []
    for Ta in [0, 10, 25, 40]:
        for _ in range(8):
            cyc = simulate(rng, Ta, soc0=rng.uniform(0.6, 1.0),
                           q_true=Q_NOM * rng.uniform(0.95, 1.05), r_scale=rng.uniform(0.95, 1.05))
            m = measure(rng, cyc)
            train_X.append(features(m)); train_y.append(decimate(cyc["soc"]).astype(np.float32))
    Xtr, ytr = np.concatenate(train_X), np.concatenate(train_y)
    # 验证集：另取 4 条
    val_X, val_y = [], []
    for Ta in [0, 10, 25, 40]:
        cyc = simulate(rng, Ta, soc0=1.0)
        val_X.append(features(measure(rng, cyc))); val_y.append(decimate(cyc["soc"]).astype(np.float32))
    Xva, yva = np.concatenate(val_X), np.concatenate(val_y)
    print(f"训练窗口 {len(Xtr)} 个（32 条工况），验证窗口 {len(Xva)} 个；窗口 {WIN}×{DEC}s = {WIN*DEC}s，输入 V/I/T")

    # ---------- 测试集：环境温度 5 / 25 / 35 °C（5、35 未在训练中出现）× 2 条，均从 SOC=100% 开始 ----------
    trng = np.random.default_rng(7)
    tests = []
    for Ta in [5, 25, 35]:
        for _ in range(2):
            tests.append(("nominal", simulate(trng, Ta, 1.0)))
    for Ta in [5, 25, 35]:   # 老化电芯：实际容量 2.7 Ah（-10%），内阻 ×1.3（超出训练范围）
        tests.append(("aged", simulate(trng, Ta, 1.0, q_true=2.7, r_scale=1.3)))
    dur = [len(c["soc"]) / 3600 for _, c in tests]
    print(f"测试工况 {len(tests)} 条，单条时长 {min(dur):.2f}~{max(dur):.2f} h")

    # ---------- 训练 LSTM（3 个种子） ----------
    models = []
    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        net = SOCLSTM()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
        best, best_state = 1e9, None
        ts = time.time()
        for ep in range(25):
            net.train()
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt), 256):
                j = perm[b:b + 256]
                loss = nn.functional.mse_loss(net(Xt[j]), yt[j])
                opt.zero_grad(); loss.backward(); opt.step()
            if ep == 15:
                for g in opt.param_groups: g["lr"] = 1e-3
            net.eval()
            with torch.no_grad():
                vl = nn.functional.mse_loss(net(Xv), yv).item()
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        n_par = sum(p.numel() for p in net.parameters())
        print(f"  LSTM seed {seed}: 参数 {n_par}，验证 RMSE {np.sqrt(best)*100:.2f}%，训练 {time.time()-ts:.1f}s")
        models.append(net)

    def lstm_est(meas, net):
        with torch.no_grad():
            return net(torch.from_numpy(features(meas))).numpy()

    # ---------- 评测 ----------
    scenarios = {
        "S0 理想：SOC 初值准确、电流无偏置": dict(kind="nominal", soc0=1.0, bias=0.0),
        "S1 初值错误：BMS 以为 80%（实际 100%）": dict(kind="nominal", soc0=0.8, bias=0.0),
        "S2 电流传感器偏置 +0.10 A（≈1/30 C）": dict(kind="nominal", soc0=1.0, bias=0.10),
        "S3 老化电芯：实际 2.7 Ah、内阻×1.3": dict(kind="aged", soc0=1.0, bias=0.0),
    }
    mrng = np.random.default_rng(11)
    for name, sc in scenarios.items():
        res = {"安时积分": [], "OCV 查表(含 IR 补偿)": [], "LSTM": [[], [], []]}
        for kind, cyc in tests:
            if kind != sc["kind"]:
                continue
            m = measure(mrng, cyc, i_bias=sc["bias"])
            true_d = decimate(cyc["soc"])
            cc = decimate(coulomb_count(m["i"], sc["soc0"]))
            R0n = r_params(m["T"], 1.0)[0]
            oc = decimate(np.clip(inv_ocv(m["v"] + m["i"] * R0n), 0, 1))
            res["安时积分"].append((cc, true_d))
            res["OCV 查表(含 IR 补偿)"].append((oc, true_d))
            for k, net in enumerate(models):
                res["LSTM"][k].append((lstm_est(m, net), true_d))
        print(f"\n[{name}]  （SOC 误差，单位：百分点）")
        print(f"  {'方法':<22}{'MAE':>8}{'RMSE':>8}{'最大':>8}")
        for meth in ["安时积分", "OCV 查表(含 IR 补偿)"]:
            e = np.concatenate([a for a, _ in res[meth]]); t = np.concatenate([b for _, b in res[meth]])
            print(f"  {meth:<22}" + "".join(f"{x:8.2f}" for x in metrics(e, t)))
        ms = []
        for k in range(3):
            e = np.concatenate([a for a, _ in res["LSTM"][k]]); t = np.concatenate([b for _, b in res["LSTM"][k]])
            ms.append(metrics(e, t))
        ms = np.array(ms)
        print(f"  {'LSTM (3 种子 均值±std)':<22}" + "".join(f"{mu:6.2f}±{sd:.2f}" for mu, sd in zip(ms.mean(0), ms.std(0))))
        # 末端误差（放电结束时）
        end_cc = np.mean([abs(a[-1] - b[-1]) * 100 for a, b in res["安时积分"]])
        end_l = np.mean([abs(a[-1] - b[-1]) * 100 for k in range(3) for a, b in res["LSTM"][k]])
        print(f"  放电末端平均 |误差|：安时积分 {end_cc:.2f}，LSTM {end_l:.2f}")
        # LSTM 误差分解：前 300 s（窗口靠首点填充）vs 之后；最大误差出现处的真实 SOC
        head, tail, worst = [], [], []
        for k in range(3):
            for a, b in res["LSTM"][k]:
                e = np.abs(a - b) * 100
                head.append(e[:WIN]); tail.append(e[WIN:])
                worst.append((e.max(), b[e.argmax()] * 100, e.argmax() * DEC))
        w = max(worst)
        print(f"  LSTM MAE：前 {WIN*DEC}s {np.mean(np.concatenate(head)):.2f}，之后 {np.mean(np.concatenate(tail)):.2f}；"
              f"最大误差 {w[0]:.2f} 出现在 t={w[2]}s、真实 SOC {w[1]:.1f}%")
    print(f"\n总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
