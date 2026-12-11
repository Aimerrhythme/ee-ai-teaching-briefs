"""贝叶斯优化自动整定 PID 参数 —— 教学演示（合成仿真，无外部数据集）.

对象：他励/永磁直流电机速度环（二阶电机 + 20 ms 驱动器/采样纯滞后），并联 PID，
      微分作用于测量值并带一阶滤波，带电压限幅与条件积分抗饱和。
对比：Ziegler–Nichols 临界比例度法、同预算随机搜索、高斯过程贝叶斯优化（EI）。
目标：阶跃 + 负载扰动实验的 ITAE = ∫ t|e(t)| dt。

依赖: numpy, scipy, scikit-learn, matplotlib
运行: python bo_pid_tuning_demo.py
"""
import platform
import time
import warnings

import numpy as np
import scipy
import sklearn
from scipy.signal import find_peaks
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- 1. 被控对象 ----------------
R, LM, KM, J, B = 1.0, 0.5, 0.5, 0.05, 0.02   # Ω, H, V·s/rad, kg·m², N·m·s/rad
DT = 1e-3
DELAY = 0.020            # 驱动器 + 采样纯滞后 (s)
ND = int(round(DELAY / DT))
UMAX = 120.0             # 电枢电压限幅 (V)
WREF = 100.0             # 速度给定 (rad/s)
TF = 0.02                # 微分滤波时间常数 (s)
LOAD_T, LOAD = 2.0, 0.5  # 2 s 时突加 0.5 N·m 负载
T_END = 4.0


def simulate(Kp, Ki, Kd, t_end=T_END, load_t=LOAD_T, load=LOAD, j_scale=1.0,
             meas_noise=0.0, sim_seed=0, umax=UMAX):
    rng = np.random.default_rng(sim_seed)
    jj = J * j_scale
    n = int(round(t_end / DT))
    cur = w = integ = dfilt = w_prev = 0.0
    buf = [0.0] * ND
    ts, ws, us = np.empty(n), np.empty(n), np.empty(n)
    for k in range(n):
        t = k * DT
        wm = w + (rng.normal(0.0, meas_noise) if meas_noise > 0 else 0.0)
        e = WREF - wm
        dw = (wm - w_prev) / DT
        w_prev = wm
        dfilt += DT / TF * (dw - dfilt)          # 对测量值微分 + 一阶滤波
        u_raw = Kp * e + Ki * integ - Kd * dfilt
        u = min(max(u_raw, -umax), umax)
        if not ((u_raw > umax and e > 0) or (u_raw < -umax and e < 0)):
            integ += e * DT                      # 条件积分抗饱和
        buf.append(u)
        ud = buf.pop(0)                          # 纯滞后
        tl = load if t >= load_t else 0.0

        def f(i_, w_):
            return (ud - R * i_ - KM * w_) / LM, (KM * i_ - B * w_ - tl) / jj

        a = f(cur, w)
        b = f(cur + 0.5 * DT * a[0], w + 0.5 * DT * a[1])
        c = f(cur + 0.5 * DT * b[0], w + 0.5 * DT * b[1])
        d = f(cur + DT * c[0], w + DT * c[1])
        cur += DT / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
        w += DT / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
        ts[k], ws[k], us[k] = t + DT, w, u
    return ts, ws, us


def metrics(Kp, Ki, Kd, **kw):
    load_t = kw.get("load_t", LOAD_T)
    ts, ws, us = simulate(Kp, Ki, Kd, **kw)
    e = WREF - ws
    itae = float(np.trapezoid(ts * np.abs(e), ts))
    pre = ts <= load_t
    overshoot = float(max(0.0, (ws[pre].max() - WREF) / WREF * 100))
    band = 0.02 * WREF
    bad = np.where(np.abs(e[pre]) > band)[0]
    settle = float(ts[pre][bad[-1]]) if len(bad) else 0.0

    def t_cross(frac):
        j = np.where(ws[pre] >= frac * WREF)[0]
        return ts[pre][j[0]] if len(j) else np.nan

    rise = float(t_cross(0.9) - t_cross(0.1))
    post = ts > load_t
    drop = float((WREF - ws[post].min()) / WREF * 100)
    bad2 = np.where(np.abs(e[post]) > band)[0]
    recover = float(ts[post][bad2[-1]] - load_t) if len(bad2) else 0.0
    tv = float(np.abs(np.diff(us)).sum())
    return dict(itae=itae, overshoot=overshoot, settle=settle, rise=rise,
                drop=drop, recover=recover, tv=tv)


# ---------------- 2. Ziegler–Nichols 临界比例度法 ----------------
def ultimate_gain():
    """由频率特性解析求临界增益 Ku 与临界周期 Tu：∠G(jω) − ω·τ = −π。"""
    den = np.polymul([LM, R], [J, B])
    den[-1] += KM * KM
    w = np.logspace(-2, 4, 2_000_000)
    g = KM / np.polyval(den, 1j * w)
    phase = np.unwrap(np.angle(g)) - w * DELAY
    idx = np.where(phase <= -np.pi)[0][0]
    wu = w[idx]
    return 1.0 / abs(g[idx]), 2 * np.pi / wu, wu


def zn_pid():
    ku, tu, _ = ultimate_gain()
    kp = 0.6 * ku
    ti = 0.5 * tu
    td = 0.125 * tu
    return kp, kp / ti, kp * td


# ---------------- 3. 搜索空间与两种搜索 ----------------
BOUNDS = np.array([[0.2, 20.0],    # Kp
                   [0.3, 150.0],   # Ki
                   [0.0, 3.0]])    # Kd
LOG = [True, True, False]          # Kp、Ki 取对数尺度，Kd 线性（含 0）
N_INIT, N_ITER = 5, 25             # 共 30 次评估


def to_unit(x):
    x = np.asarray(x, float)
    z = np.empty_like(x)
    for j in range(3):
        lo, hi = BOUNDS[j]
        if LOG[j]:
            z[..., j] = (np.log(x[..., j]) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            z[..., j] = (x[..., j] - lo) / (hi - lo)
    return z


def from_unit(z):
    z = np.asarray(z, float)
    x = np.empty_like(z)
    for j in range(3):
        lo, hi = BOUNDS[j]
        if LOG[j]:
            x[..., j] = np.exp(np.log(lo) + z[..., j] * (np.log(hi) - np.log(lo)))
        else:
            x[..., j] = lo + z[..., j] * (hi - lo)
    return x


def objective(x, **kw):
    return metrics(float(x[0]), float(x[1]), float(x[2]), **kw)["itae"]


def bayes_opt(seed, n_init=N_INIT, n_iter=N_ITER, n_cand=3000, **kw):
    """GP 代理 + 期望改进（EI）采集函数。返回每次评估的参数与 ITAE。"""
    rng = np.random.default_rng(seed)
    Z = rng.uniform(size=(n_init, 3))
    Y = np.array([objective(from_unit(z), **kw) for z in Z])
    for _ in range(n_iter):
        y = np.log(Y)                       # ITAE 跨数量级，取对数更适合 GP
        yn = (y - y.mean()) / (y.std() + 1e-12)
        kernel = (ConstantKernel(1.0, (1e-2, 1e3))
                  * Matern(length_scale=[0.3] * 3, length_scale_bounds=(0.03, 3.0), nu=2.5)
                  + WhiteKernel(1e-4, (1e-8, 1e-1)))
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(Z, yn)
        cand = rng.uniform(size=(n_cand, 3))
        mu, sd = gp.predict(cand, return_std=True)
        imp = yn.min() - mu                  # 最小化
        zz = imp / np.maximum(sd, 1e-9)
        ei = imp * norm.cdf(zz) + sd * norm.pdf(zz)
        ei[sd < 1e-9] = 0.0
        z_next = cand[np.argmax(ei)]
        Z = np.vstack([Z, z_next])
        Y = np.append(Y, objective(from_unit(z_next), **kw))
    return from_unit(Z), Y


def random_search(seed, n=N_INIT + N_ITER, **kw):
    rng = np.random.default_rng(seed)
    X = from_unit(rng.uniform(size=(n, 3)))
    Y = np.array([objective(x, **kw) for x in X])
    return X, Y


def best_so_far(Y):
    return np.minimum.accumulate(Y)


def fmt(x):
    return f"Kp={x[0]:6.3f} Ki={x[1]:7.3f} Kd={x[2]:6.3f}"


# ---------------- 4. 主流程 ----------------
def main():
    out_lines = []

    def P(*a):
        s = " ".join(str(v) for v in a)
        print(s)
        out_lines.append(s)

    P(f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
      f"scikit-learn {sklearn.__version__} | matplotlib {matplotlib.__version__}")
    P(f"对象: 直流电机 R={R} Ω, L={LM} H, K={KM}, J={J} kg·m², B={B}; 纯滞后 {DELAY*1000:.0f} ms; "
      f"电压限幅 ±{UMAX:.0f} V; 给定 {WREF:.0f} rad/s; {LOAD_T:.0f} s 突加负载 {LOAD} N·m")

    ku, tu, wu = ultimate_gain()
    zn = zn_pid()
    P(f"\n[Z-N] 临界增益 Ku={ku:.3f}，临界频率 {wu:.3f} rad/s，临界周期 Tu={tu:.4f} s")
    P(f"[Z-N] 经典 PID 整定: {fmt(zn)}")

    # 粗网格作为"近似最优"参照（只用于事后评价，不参与搜索）
    t0 = time.time()
    grid = []
    for kp in np.geomspace(0.3, 20, 16):
        for ki in np.geomspace(0.5, 150, 16):
            for kd in np.linspace(0, 3, 13):
                grid.append((objective((kp, ki, kd)), kp, ki, kd))
    grid.sort()
    g_best = grid[0]
    P(f"[参照] 16×16×13={len(grid)} 点粗网格最优 ITAE={g_best[0]:.3f} at {fmt(g_best[1:])}"
      f"（{time.time()-t0:.1f} s）")

    seeds = list(range(10))
    bo_curves, rs_curves, bo_best, rs_best = [], [], [], []
    t0 = time.time()
    for s in seeds:
        X, Y = bayes_opt(s)
        k = int(np.argmin(Y))
        bo_best.append((Y[k], X[k], k + 1))
        bo_curves.append(best_so_far(Y))
        Xr, Yr = random_search(1000 + s)
        kr = int(np.argmin(Yr))
        rs_best.append((Yr[kr], Xr[kr], kr + 1))
        rs_curves.append(best_so_far(Yr))
    t_search = time.time() - t0
    bo_curves, rs_curves = np.array(bo_curves), np.array(rs_curves)

    P(f"\n[搜索] 每次 {N_INIT + N_ITER} 次评估，10 个随机种子；BO + 随机搜索合计 {t_search:.1f} s")
    P("种子 | BO 最优 ITAE  (Kp, Ki, Kd)  第几次 | 随机搜索最优 ITAE  (Kp, Ki, Kd)")
    for i, s in enumerate(seeds):
        b, r = bo_best[i], rs_best[i]
        P(f"{s:4d} | {b[0]:8.3f}  ({b[1][0]:5.2f},{b[1][1]:6.2f},{b[1][2]:5.3f})  #{b[2]:2d} | "
          f"{r[0]:8.3f}  ({r[1][0]:5.2f},{r[1][1]:6.2f},{r[1][2]:5.3f})")
    bo_vals = np.array([b[0] for b in bo_best])
    rs_vals = np.array([r[0] for r in rs_best])
    P(f"BO     最终最优 ITAE: 中位数 {np.median(bo_vals):.3f}，范围 {bo_vals.min():.3f}–{bo_vals.max():.3f}，"
      f"距网格参照 ≤10% 的种子数 {int(np.sum(bo_vals <= 1.1*g_best[0]))}/10")
    P(f"随机   最终最优 ITAE: 中位数 {np.median(rs_vals):.3f}，范围 {rs_vals.min():.3f}–{rs_vals.max():.3f}，"
      f"距网格参照 ≤10% 的种子数 {int(np.sum(rs_vals <= 1.1*g_best[0]))}/10")
    P(f"BO 优于同种子随机搜索的次数: {int(np.sum(bo_vals < rs_vals))}/10")
    for n_eval in [10, 15, 20, 30]:
        P(f"  评估 {n_eval:2d} 次后最优 ITAE 中位数: BO {np.median(bo_curves[:, n_eval-1]):.3f}，"
          f"随机 {np.median(rs_curves[:, n_eval-1]):.3f}")

    # 选代表：BO 取 10 个种子里最终 ITAE 的中位种子
    med_idx = int(np.argsort(bo_vals)[len(bo_vals) // 2])
    bo_rep = bo_best[med_idx][1]
    rs_med_idx = int(np.argsort(rs_vals)[len(rs_vals) // 2])
    rs_rep = rs_best[rs_med_idx][1]

    P("\n[指标] 标称工况（阶跃 + 2 s 负载扰动）")
    P("方法                Kp      Ki      Kd   | ITAE   超调%  上升s  调节s  速降%  恢复s  控制量总变差")
    rows = [("Z-N 经典 PID", zn), (f"随机搜索(中位种子)", rs_rep), ("贝叶斯优化(中位种子)", bo_rep),
            ("粗网格参照", np.array(g_best[1:]))]
    nominal = {}
    for name, x in rows:
        m = metrics(*x)
        nominal[name] = m
        P(f"{name:<18s} {x[0]:6.3f} {x[1]:7.3f} {x[2]:6.3f} | {m['itae']:6.3f} {m['overshoot']:6.2f} "
          f"{m['rise']:6.3f} {m['settle']:6.3f} {m['drop']:6.2f} {m['recover']:6.3f} {m['tv']:9.1f}")

    P("\n[鲁棒性] 换工况后的 ITAE（参数不再重新整定）")
    cases = [("标称", {}),
             ("转动惯量 ×2", dict(j_scale=2.0)),
             ("转动惯量 ×0.5", dict(j_scale=0.5)),
             ("测速噪声 σ=0.5 rad/s", dict(meas_noise=0.5, sim_seed=7))]
    P("工况                    Z-N      随机(中位)  BO(中位)")
    robust = {}
    for cname, kw in cases:
        vals = [metrics(*zn, **kw)["itae"], metrics(*rs_rep, **kw)["itae"], metrics(*bo_rep, **kw)["itae"]]
        robust[cname] = vals
        P(f"{cname:<22s} {vals[0]:7.3f} {vals[1]:9.3f} {vals[2]:9.3f}")
    nz = dict(meas_noise=0.5, sim_seed=7)
    P("测速噪声下控制量总变差 TV: " + ", ".join(
        f"{n} {metrics(*x, **nz)['tv']:.0f}" for n, x in [("Z-N", zn), ("随机", rs_rep), ("BO", bo_rep)]))

    # 在有噪声的实验上直接做 BO（目标带噪声）
    noisy_bo = []
    for s in seeds[:5]:
        X, Y = bayes_opt(s, meas_noise=0.5, sim_seed=7)
        noisy_bo.append(X[int(np.argmin(Y))])
    P("\n[噪声目标] 直接在带测速噪声的实验上做 BO（5 个种子），得到的参数与其在噪声实验上的 ITAE：")
    for x in noisy_bo:
        P(f"  {fmt(x)}  噪声 ITAE={metrics(*x, **nz)['itae']:.3f}  无噪声 ITAE={metrics(*x)['itae']:.3f}")

    # ---------------- 图 ----------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    n = np.arange(1, N_INIT + N_ITER + 1)
    for curves, label, color in [(bo_curves, "Bayesian optimization (GP + EI)", "C0"),
                                 (rs_curves, "Random search", "C1")]:
        med = np.median(curves, axis=0)
        lo, hi = np.percentile(curves, 25, axis=0), np.percentile(curves, 75, axis=0)
        ax.plot(n, med, label=label + ", median of 10 seeds", color=color, lw=2)
        ax.fill_between(n, lo, hi, color=color, alpha=0.2)
    ax.axhline(metrics(*zn)["itae"], color="C3", ls="--", label="Ziegler–Nichols PID")
    ax.axhline(g_best[0], color="k", ls=":", label="Coarse grid best (3328 sims)")
    ax.axvline(N_INIT + 0.5, color="gray", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Number of closed-loop experiments")
    ax.set_ylabel("Best-so-far ITAE (log scale)")
    ax.set_title("PID tuning: Bayesian optimization vs random search")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("fig_convergence.png", dpi=130)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1]))
    for (name, x), color in zip([("Z-N PID", zn), ("Random search", rs_rep), ("Bayesian optimization", bo_rep)],
                                ["C3", "C1", "C0"]):
        ts, ws, us = simulate(*x)
        a1.plot(ts, ws, label=name, color=color)
        a2.plot(ts, us, color=color, lw=0.9)
    a1.axhline(WREF, color="k", lw=0.8, ls="--")
    a1.axhline(WREF * 1.02, color="gray", lw=0.5, ls=":")
    a1.axhline(WREF * 0.98, color="gray", lw=0.5, ls=":")
    a1.set_ylabel("Speed (rad/s)")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a1.set_title("Step response and load disturbance at t = 2 s")
    a2.set_ylabel("Armature voltage (V)")
    a2.set_xlabel("Time (s)")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig_step_response.png", dpi=130)
    P("\n图已保存: fig_convergence.png, fig_step_response.png")

    with open("demo_output.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
