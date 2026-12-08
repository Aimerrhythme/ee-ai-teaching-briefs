"""SINDy 直流电机方程辨识教学演示（合成数据，无外部数据集）.
依赖: pysindy>=2.0, numpy, scipy, scikit-learn
运行: python sindy_dc_motor_demo.py
"""
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=UserWarning)
import pysindy as ps
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

# ---- 1. "教材" 直流电机参数（他励/永磁, 电枢回路 + 机械方程） ----
R, L, K, J, B = 1.0, 0.5, 0.5, 0.05, 0.02   # Ω, H, V·s/rad(=N·m/A), kg·m², N·m·s/rad
# L di/dt = u - R i - K w ;  J dw/dt = K i - B w - TL
TRUE = {"di/dt": {"i": -R/L, "w": -K/L, "u": 1/L},
        "dw/dt": {"i": K/J, "w": -B/J, "TL": -1/J}}
dt = 0.002

def make_inputs(T, seed, u_levels=(0, 12), tl_levels=(0, 1.0), hold=(0.3, 1.0)):
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, dt)
    def piecewise(levels):
        sig = np.zeros_like(t); k = 0
        while k < len(t):
            n = int(rng.uniform(*hold) / dt)
            sig[k:k+n] = rng.uniform(*levels); k += n
        return sig
    return t, np.column_stack([piecewise(u_levels), piecewise(tl_levels)])

def simulate(t, U):
    f = interp1d(t, U, axis=0, kind="previous", fill_value="extrapolate")
    def rhs(tt, x):
        u, tl = f(tt); i, w = x
        return [(u - R*i - K*w)/L, (K*i - B*w - tl)/J]
    sol = solve_ivp(rhs, (t[0], t[-1]), [0.0, 0.0], t_eval=t, method="LSODA",
                    rtol=1e-9, atol=1e-11, max_step=dt)
    return sol.y.T

def fit(X, U, threshold, smooth=False, poly=2, feats=("i", "w", "u", "TL")):
    diff = ps.SmoothedFiniteDifference() if smooth else ps.FiniteDifference()
    m = ps.SINDy(optimizer=ps.STLSQ(threshold=threshold, alpha=1e-6),
                 feature_library=ps.PolynomialLibrary(degree=poly),
                 differentiation_method=diff)
    m.fit(X, t=dt, u=U, feature_names=list(feats))
    return m

def coef_table(m):
    names = m.get_feature_names(); C = m.coefficients()
    return [{n: c for n, c in zip(names, row) if abs(c) > 0} for row in C]

def params_from(m):
    d1, d2 = coef_table(m)
    Lh = 1/d1.get("u", np.nan); Rh = -d1.get("i", np.nan)*Lh; Kh1 = -d1.get("w", np.nan)*Lh
    Jh = -1/d2.get("TL", np.nan); Kh2 = d2.get("i", np.nan)*Jh; Bh = -d2.get("w", np.nan)*Jh
    return dict(R=Rh, L=Lh, K_e=Kh1, K_t=Kh2, J=Jh, B=Bh)

def _term_fn(name, idx):
    """把 '1'、'i'、'i w'、'w^2' 这类特征名解析成函数（与 PolynomialLibrary 命名一致）."""
    parts = [] if name == "1" else name.split(" ")
    def f(z):
        v = 1.0
        for p in parts:
            var, _, k = p.partition("^")
            v = v * z[idx[var]] ** (int(k) if k else 1)
        return v
    return f

def rollout_rmse(m, t, U, Xtrue, feats=("i", "w", "u", "TL")):
    """用辨识出的方程从零状态做 RK4 仿真（输入零阶保持），与真实轨迹比 RMSE."""
    idx = {n: k for k, n in enumerate(feats)}
    fns = [_term_fn(n, idx) for n in m.get_feature_names()]
    C = m.coefficients()
    def rhs(x, u):
        z = np.concatenate([x, u]); th = np.array([f(z) for f in fns])
        return C @ th
    x = np.zeros(2); out = [x]
    for k in range(len(t) - 1):
        u = U[k]
        k1 = rhs(x, u); k2 = rhs(x + dt/2*k1, u); k3 = rhs(x + dt/2*k2, u); k4 = rhs(x + dt*k3, u)
        x = x + dt/6*(k1 + 2*k2 + 2*k3 + k4)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e6:
            return np.inf, np.inf
        out.append(x)
    e = np.array(out) - Xtrue
    return np.sqrt(np.mean(e[:, 0]**2)), np.sqrt(np.mean(e[:, 1]**2))

TRUE_P = dict(R=R, L=L, K_e=K, K_t=K, J=J, B=B)
print("pysindy", ps.__version__, "| numpy", np.__version__)
print("真实方程: di/dt = -2.000 i - 1.000 w + 2.000 u ;  dw/dt = 10.000 i - 0.400 w - 20.000 TL")
print("真实参数:", TRUE_P)

# 训练: 8 s 随机阶跃电压 0–12 V + 随机负载 0–1 N·m；测试: 另一段 4 s，电压范围扩到 0–24 V（外推）
t_tr, U_tr = make_inputs(8.0, seed=1)
X_tr = simulate(t_tr, U_tr)
t_te, U_te = make_inputs(4.0, seed=7, u_levels=(0, 24))
X_te = simulate(t_te, U_te)
print(f"训练样本 {len(t_tr)} 点 (dt={dt}s), i 范围 [{X_tr[:,0].min():.2f},{X_tr[:,0].max():.2f}] A,"
      f" w 范围 [{X_tr[:,1].min():.2f},{X_tr[:,1].max():.2f}] rad/s")
print(f"测试(外推) w 范围 [{X_te[:,1].min():.2f},{X_te[:,1].max():.2f}] rad/s")

print("\n=== 实验 1：无噪声，阈值 0.1 ===")
m = fit(X_tr, U_tr, 0.1)
m.print(precision=3)
p = params_from(m)
print("还原参数:", {k: round(float(v), 4) for k, v in p.items()})
print("相对误差 %:", {k: round(float(100*abs(p[k]-TRUE_P[k])/TRUE_P[k]), 2) for k in p})
print("测试段仿真 RMSE (i A, w rad/s): %.4f, %.4f" % rollout_rmse(m, t_te, U_te, X_te))

print("\n=== 实验 2：不加稀疏（阈值 0 = 普通最小二乘，15 项全保留） ===")
m0 = fit(X_tr, U_tr, 0.0)
print("非零项数:", int(np.count_nonzero(m0.coefficients())), "（SINDy 阈值 0.1:",
      int(np.count_nonzero(m.coefficients())), "）")
print("测试段仿真 RMSE (i, w): %.4f, %.4f" % rollout_rmse(m0, t_te, U_te, X_te))

print("\n=== 实验 3：测量噪声（i、w 加高斯噪声，标准差 = 信号标准差 × 比例） ===")
print("噪声 | 求导方法 | 阈值 | 非零项 | R | L | K_t | J | B | 测试RMSE(w)")
rng = np.random.default_rng(0)
for lvl in [0.005, 0.02, 0.05]:
    Xn = X_tr + rng.normal(size=X_tr.shape) * X_tr.std(axis=0) * lvl
    for smooth in [False, True]:
        for th in [0.1, 0.3]:
            mm = fit(Xn, U_tr, th, smooth=smooth)
            pp = params_from(mm)
            r = rollout_rmse(mm, t_te, U_te, X_te)
            print(f"{lvl*100:4.1f}% | {'平滑差分' if smooth else '普通差分'} | {th} | "
                  f"{np.count_nonzero(mm.coefficients()):2d} | "
                  + " | ".join(f"{pp[k]:.4f}" for k in ["R", "L", "K_t", "J", "B"])
                  + f" | {r[1]:.4f}")

print("\n=== 实验 4：漏测负载转矩 TL（只给 u） ===")
mm = fit(X_tr, U_tr[:, :1], 0.1, feats=("i", "w", "u"))
mm.print(precision=3)
print("非零项数:", int(np.count_nonzero(mm.coefficients())))
print("测试段仿真 RMSE (i, w): %.4f, %.4f" % rollout_rmse(mm, t_te, U_te[:, :1], X_te, feats=("i", "w", "u")))

print("\n=== 实验 5：阈值扫描（无噪声 vs 2% 噪声+平滑差分） ===")
Xn = X_tr + np.random.default_rng(1).normal(size=X_tr.shape) * X_tr.std(axis=0) * 0.02
for th in [0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]:
    a = fit(X_tr, U_tr, th); b = fit(Xn, U_tr, th, smooth=True)
    print(f"阈值 {th:<4} | 无噪声 非零项 {np.count_nonzero(a.coefficients()):2d}, RMSE(w) {rollout_rmse(a, t_te, U_te, X_te)[1]:.4f}"
          f" | 2%噪声 非零项 {np.count_nonzero(b.coefficients()):2d}, RMSE(w) {rollout_rmse(b, t_te, U_te, X_te)[1]:.4f}")
