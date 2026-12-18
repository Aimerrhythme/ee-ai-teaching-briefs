#!/usr/bin/env python3
"""
暂态稳定评估（TSA）教辅演示脚本（2026-12-18）
主题：tsa-39bus-ml-classification（仿 IEEE 39 节点 10 机机电暂态特征 + 机器学习分类）

说明：
- 不下载外部数据；使用经典的 10 机耦合摇摆方程（参数量级仿 IEEE 39 节点新英格兰系统，
  100 MVA 基准、60 Hz）做时域积分，生成 1200 组故障工况（5 档负荷 80%~120%、
  单相/两相/三相短路 70%/20%/10% 分布、9 个故障区、不同切除时间），
  以 4 秒仿真内最大功角差 > 180°（TSI < 0）作为真实失稳标签。
- 仅依赖 numpy、scipy、scikit-learn、matplotlib。
"""

from __future__ import annotations

import os
import time
import numpy as np
from scipy.optimize import root
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 尽量配置中文字体；若环境缺少则退回无衬线字体并用英文图注兜底
plt.rcParams["axes.unicode_minus"] = False
for font in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]:
    if font in matplotlib.font_manager.get_font_names() or font == "DejaVu Sans":
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        break

OMEGA_0 = 2.0 * np.pi * 60.0  # 60 Hz 同步角速度 (rad/s)

# 10 台同步机参数（100 MVA 基准，惯性时间常数 H 与出力分布量级仿 IEEE 39 节点）
# G0 对应等值大网（Bus 39），惯性最大；G1~G9 为网内 9 台同步机
H = np.array([120.0, 5.0, 5.8, 4.6, 4.2, 5.6, 4.4, 4.0, 5.5, 6.6])
D = np.array([10.0, 1.5, 1.8, 1.4, 1.3, 1.7, 1.3, 1.2, 1.7, 2.0])  # 阻尼系数 (p.u.)
# 100% 基准负荷下的机械功率净注入（p.u. on 100 MVA；总和为 0 表示与负荷平衡后的净加速零点）
# 正值为送出有功的机组，G0 吸收剩余功率（负荷中心等值）
P_M_BASE = np.array([-32.0, 3.2, 4.0, 3.6, 3.0, 3.8, 3.3, 3.1, 4.2, 3.8])
E_INT = np.array([1.05, 1.06, 1.07, 1.05, 1.08, 1.06, 1.05, 1.06, 1.07, 1.06])


def build_base_susceptance() -> np.ndarray:
    """构造 10 机 Kron 化简后的等值电纳矩阵 B（对称、无对角线项）。"""
    B = np.zeros((10, 10), dtype=float)
    # 仿新英格兰 39 节点区域互联拓扑（主干环网 + 区域间联络）
    edges = [
        (0, 1, 7.5), (0, 8, 7.0), (0, 9, 8.2), (0, 2, 4.2),
        (1, 2, 6.0), (1, 9, 5.2),
        (2, 3, 5.8), (2, 4, 4.0),
        (3, 4, 6.5), (3, 5, 5.0),
        (4, 5, 6.2), (4, 6, 4.5),
        (5, 6, 6.8), (5, 7, 4.8),
        (6, 7, 5.6), (6, 8, 4.2),
        (7, 8, 6.4), (7, 9, 4.4),
        (8, 9, 6.0),
    ]
    for i, j, val in edges:
        B[i, j] = val
        B[j, i] = val
    # 其余弱耦合（Kron 化简产生的全连通小电纳）
    for i in range(10):
        for j in range(i + 1, 10):
            if B[i, j] == 0.0:
                B[i, j] = 0.8
                B[j, i] = 0.8
    return B


B_BASE = build_base_susceptance()
PMAX_BASE = np.outer(E_INT, E_INT) * (B_BASE * 1.35)  # P_e,i = sum_j PMAX_ij * sin(delta_i - delta_j)


def solve_equilibrium(load_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """求解给定负荷水平下的稳态功角平衡点 delta_0（以 G0 为参考角 0）。"""
    Pm = P_M_BASE * load_scale

    def residual(delta_free: np.ndarray) -> np.ndarray:
        delta = np.concatenate([[0.0], delta_free])
        diff = delta[:, None] - delta[None, :]
        Pe = np.sum(PMAX_BASE * np.sin(diff), axis=1)
        return Pe[1:] - Pm[1:]

    sol = root(residual, np.full(9, 0.35), method="hybr")
    if not sol.success:
        raise RuntimeError(f"Equilibrium did not converge for load={load_scale}: {sol.message}")
    delta0 = np.concatenate([[0.0], sol.x])
    # 转换到惯量中心（COI）坐标系
    delta_coi = np.sum(H * delta0) / np.sum(H)
    delta0 = delta0 - delta_coi
    return delta0, Pm


def make_fault_and_post_pmax(
    fault_gen: int, fault_retain: float, post_retain: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    构造故障期间与切除后的最大电磁功率矩阵：
    - 故障期间：故障机 fault_gen 及邻近联络线的等值传输能力按 fault_retain 衰减；
    - 故障切除后：假设跳开一条相关线路，fault_gen 相关耦合按 post_retain 削弱（N-1 拓扑变弱）。
    """
    P_fault = PMAX_BASE.copy()
    # 直接与故障点相连的机组受电压跌落影响最大
    neighbors = np.where(B_BASE[fault_gen] >= 4.0)[0]
    for nb in neighbors:
        if nb == 0:
            continue
        P_fault[nb, :] *= 0.65 + 0.35 * fault_retain
        P_fault[:, nb] *= 0.65 + 0.35 * fault_retain
    P_fault[fault_gen, :] = PMAX_BASE[fault_gen, :] * fault_retain
    P_fault[:, fault_gen] = PMAX_BASE[:, fault_gen] * fault_retain
    np.fill_diagonal(P_fault, 0.0)

    P_post = PMAX_BASE.copy()
    P_post[fault_gen, :] *= post_retain
    P_post[:, fault_gen] *= post_retain
    np.fill_diagonal(P_post, 0.0)
    return P_fault, P_post


def simulate_single_trajectory(
    load_scale: float,
    fault_gen: int,
    fault_retain: float,
    post_retain: float,
    t_cl: float,
    t_end: float = 4.0,
    dt: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """单工况时域仿真，返回时间序列 t、相对 COI 功角（度）、角速度偏差、最大功角差（度）。"""
    delta0, Pm = solve_equilibrium(load_scale)
    P_fault, P_post = make_fault_and_post_pmax(fault_gen, fault_retain, post_retain)

    n_steps = int(round(t_end / dt))
    ts = np.arange(n_steps + 1) * dt
    deltas = np.zeros((n_steps + 1, 10))
    omegas = np.zeros((n_steps + 1, 10))
    delta = delta0.copy()
    omega = np.zeros(10)
    deltas[0] = delta
    H_sum = np.sum(H)
    coef = OMEGA_0 / (2.0 * H)

    def deriv(d: np.ndarray, w: np.ndarray, Pmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Pe = np.sum(Pmat * np.sin(d[:, None] - d[None, :]), axis=1)
        dw = coef * (Pm - Pe - D * (w / OMEGA_0))
        return w, dw

    for k in range(n_steps):
        t_cur = k * dt
        Pmat = P_fault if t_cur < t_cl else P_post
        k1_d, k1_w = deriv(delta, omega, Pmat)
        k2_d, k2_w = deriv(delta + 0.5 * dt * k1_d, omega + 0.5 * dt * k1_w, Pmat)
        k3_d, k3_w = deriv(delta + 0.5 * dt * k2_d, omega + 0.5 * dt * k2_w, Pmat)
        k4_d, k4_w = deriv(delta + dt * k3_d, omega + dt * k3_w, Pmat)
        delta = delta + (dt / 6.0) * (k1_d + 2 * k2_d + 2 * k3_d + k4_d)
        omega = omega + (dt / 6.0) * (k1_w + 2 * k2_w + 2 * k3_w + k4_w)
        # 减去 COI 偏移，便于画图观察相对功角
        d_coi = np.sum(H * delta) / H_sum
        w_coi = np.sum(H * omega) / H_sum
        deltas[k + 1] = delta - d_coi
        omegas[k + 1] = omega - w_coi

    deg = np.rad2deg(deltas)
    spread = np.max(deg, axis=1) - np.min(deg, axis=1)
    return ts, deg, omegas, float(np.max(spread))


def compute_cct(
    load_scale: float, fault_gen: int, fault_retain: float, post_retain: float
) -> float:
    """二分法求给定故障的极限切除时间 CCT（秒），判据为 4 s 内最大功角差 <= 180°。"""
    lo, hi = 0.04, 0.50
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        _, _, _, max_spread = simulate_single_trajectory(
            load_scale, fault_gen, fault_retain, post_retain, mid, t_end=3.5, dt=0.008
        )
        if max_spread <= 180.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_dataset(n_cases: int = 1200, seed: int = 20261218) -> dict[str, np.ndarray]:
    """
    向量化 RK4 批量生成 1200 组故障仿真及三套不同时刻的特征：
    1) X_fault_only : 仅故障前 + 故障发生瞬间特征（未知切除时间）
    2) X_clear      : 故障前 + 故障切除瞬间（t = t_cl）特征（对应 Zenodo 7350829 的启动+跳闸快照）
    3) X_post100    : 切除后再多观测 0.10 s（t = t_cl + 0.10 s）特征
    同时保留物理汇总特征（总暂态动能、最大功角偏差、最大角速度偏差等）。
    """
    rng = np.random.default_rng(seed)
    load_levels = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    eq_cache = {lv: solve_equilibrium(lv) for lv in load_levels}

    loads = rng.choice(load_levels, size=n_cases, p=[0.2, 0.2, 0.2, 0.2, 0.2])
    fault_gens = rng.integers(1, 10, size=n_cases)  # G1..G9
    # 故障类型分布仿 Zenodo 7350829：单相 70%、两相 20%、三相 10%
    fault_types = rng.choice([1, 2, 3], size=n_cases, p=[0.70, 0.20, 0.10])

    fault_retains = np.empty(n_cases)
    post_retains = np.empty(n_cases)
    t_cls = np.empty(n_cases)
    for i in range(n_cases):
        ft = fault_types[i]
        if ft == 1:  # 单相接地（相对轻微，偶发后备延时或重负荷失稳）
            fault_retains[i] = rng.uniform(0.26, 0.60)
            t_cls[i] = rng.uniform(0.09, 0.27)
        elif ft == 2:  # 两相短路
            fault_retains[i] = rng.uniform(0.10, 0.32)
            t_cls[i] = rng.uniform(0.09, 0.27)
        else:  # 三相短路（最严酷）
            fault_retains[i] = rng.uniform(0.03, 0.16)
            t_cls[i] = rng.uniform(0.09, 0.27)
        post_retains[i] = rng.uniform(0.70, 0.88)

    dt = 0.005
    t_end = 4.0
    n_steps = int(round(t_end / dt))
    cl_steps = np.round(t_cls / dt).astype(int)
    post100_steps = cl_steps + int(round(0.10 / dt))

    # 预先组装每个工况的初始状态和功率矩阵
    delta = np.zeros((n_cases, 10))
    omega = np.zeros((n_cases, 10))
    Pm = np.zeros((n_cases, 10))
    P_fault = np.zeros((n_cases, 10, 10))
    P_post = np.zeros((n_cases, 10, 10))

    for i in range(n_cases):
        d0, pm0 = eq_cache[loads[i]]
        delta[i] = d0
        Pm[i] = pm0
        pf, pp = make_fault_and_post_pmax(int(fault_gens[i]), fault_retains[i], post_retains[i])
        P_fault[i] = pf
        P_post[i] = pp

    # 故障前 + 故障发生瞬间（t = 0+）的加速功率
    diff0 = delta[:, :, None] - delta[:, None, :]
    Pe_pre = np.sum(PMAX_BASE[None, :, :] * np.sin(diff0), axis=2)
    Pe_f0 = np.sum(P_fault * np.sin(diff0), axis=2)
    Pacc_f0 = Pm - Pe_f0  # 故障瞬间不平衡加速功率

    # 记录三个关键时刻的状态
    delta_pre = delta.copy()
    delta_cl = np.zeros((n_cases, 10))
    omega_cl = np.zeros((n_cases, 10))
    Pacc_cl_post = np.zeros((n_cases, 10))

    delta_p100 = np.zeros((n_cases, 10))
    omega_p100 = np.zeros((n_cases, 10))

    max_spread_rad = np.max(delta, axis=1) - np.min(delta, axis=1)
    H_sum = np.sum(H)
    coef = OMEGA_0 / (2.0 * H)  # (10,)

    def step_deriv(d: np.ndarray, w: np.ndarray, Pmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Pe = np.sum(Pmat * np.sin(d[:, :, None] - d[:, None, :]), axis=2)
        dw = coef[None, :] * (Pm - Pe - D[None, :] * (w / OMEGA_0))
        return w, dw

    for k in range(n_steps):
        # 构造当前步每个样本对应的功率矩阵（故障中 vs 切除后）
        is_fault = (k < cl_steps)[:, None, None]
        Pmat = np.where(is_fault, P_fault, P_post)

        k1_d, k1_w = step_deriv(delta, omega, Pmat)
        k2_d, k2_w = step_deriv(delta + 0.5 * dt * k1_d, omega + 0.5 * dt * k1_w, Pmat)
        k3_d, k3_w = step_deriv(delta + 0.5 * dt * k2_d, omega + 0.5 * dt * k2_w, Pmat)
        k4_d, k4_w = step_deriv(delta + dt * k3_d, omega + dt * k3_w, Pmat)

        delta = delta + (dt / 6.0) * (k1_d + 2 * k2_d + 2 * k3_d + k4_d)
        omega = omega + (dt / 6.0) * (k1_w + 2 * k2_w + 2 * k3_w + k4_w)

        # 跟踪 COI 相对坐标
        d_coi = np.sum(delta * H[None, :], axis=1, keepdims=True) / H_sum
        w_coi = np.sum(omega * H[None, :], axis=1, keepdims=True) / H_sum
        d_rel = delta - d_coi
        w_rel = omega - w_coi

        # 防止发散样本溢出
        spread = np.max(d_rel, axis=1) - np.min(d_rel, axis=1)
        max_spread_rad = np.maximum(max_spread_rad, spread)

        step_idx = k + 1
        hit_cl = step_idx == cl_steps
        if np.any(hit_cl):
            delta_cl[hit_cl] = d_rel[hit_cl]
            omega_cl[hit_cl] = w_rel[hit_cl]
            dc = d_rel[hit_cl]
            Pe_c = np.sum(P_post[hit_cl] * np.sin(dc[:, :, None] - dc[:, None, :]), axis=2)
            Pacc_cl_post[hit_cl] = Pm[hit_cl] - Pe_c

        hit_p100 = step_idx == post100_steps
        if np.any(hit_p100):
            delta_p100[hit_p100] = d_rel[hit_p100]
            omega_p100[hit_p100] = w_rel[hit_p100]

    max_spread_deg = np.rad2deg(max_spread_rad)
    tsi = (360.0 - max_spread_deg) / (360.0 + max_spread_deg)
    y_unstable = (max_spread_deg > 180.0).astype(int)  # 1 = 失稳, 0 = 稳定

    # 添加微弱 PMU 量测噪声（角度 ±0.2°、角速度 ±0.02 rad/s、功率 ±0.5%）
    d_cl_m = np.rad2deg(delta_cl) + rng.normal(0.0, 0.2, size=delta_cl.shape)
    w_cl_m = omega_cl + rng.normal(0.0, 0.02, size=omega_cl.shape)
    d_p100_m = np.rad2deg(delta_p100) + rng.normal(0.0, 0.2, size=delta_p100.shape)
    w_p100_m = omega_p100 + rng.normal(0.0, 0.02, size=omega_p100.shape)
    d_pre_m = np.rad2deg(delta_pre) + rng.normal(0.0, 0.1, size=delta_pre.shape)
    Pacc_f0_m = Pacc_f0 + rng.normal(0.0, 0.05, size=Pacc_f0.shape)
    Pacc_cl_m = Pacc_cl_post + rng.normal(0.0, 0.05, size=Pacc_cl_post.shape)

    # 构造物理聚合特征（与故障机编号无关的置换不变特征，便于泛化到未见故障点）
    Ek_cl = np.sum(0.5 * (2.0 * H[None, :] / OMEGA_0) * (w_cl_m ** 2), axis=1)  # 切除瞬间总暂态动能
    max_d_cl = np.max(d_cl_m, axis=1) - np.min(d_cl_m, axis=1)
    max_w_cl = np.max(np.abs(w_cl_m), axis=1)
    max_d_jump = np.max(np.abs(d_cl_m - d_pre_m), axis=1)
    max_pacc_f0 = np.max(np.abs(Pacc_f0_m), axis=1)
    max_pacc_cl = np.max(np.abs(Pacc_cl_m), axis=1)
    mean_d_pre = np.max(d_pre_m, axis=1) - np.min(d_pre_m, axis=1)

    Ek_p100 = np.sum(0.5 * (2.0 * H[None, :] / OMEGA_0) * (w_p100_m ** 2), axis=1)
    max_d_p100 = np.max(d_p100_m, axis=1) - np.min(d_p100_m, axis=1)
    max_w_p100 = np.max(np.abs(w_p100_m), axis=1)
    d_trend = max_d_p100 - max_d_cl  # 切除后 0.10 s 功角是否仍在张开

    # 特征矩阵组装
    X_phys_clear = np.column_stack([
        Ek_cl, max_d_cl, max_w_cl, max_d_jump,
        max_pacc_f0, max_pacc_cl, mean_d_pre, t_cls, loads,
    ])
    phys_clear_names = [
        "Ek_cl", "max_d_cl", "max_w_cl", "max_d_jump",
        "max_pacc_f0", "max_pacc_cl", "spread_pre", "t_cl", "load",
    ]

    # 按机组编号排列的原始 PMU 快照特征（仿 Zenodo 7350829 的逐机组特征）
    X_raw_clear = np.hstack([d_pre_m, Pacc_f0_m, d_cl_m, w_cl_m, Pacc_cl_m])
    X_full_clear = np.hstack([X_phys_clear, X_raw_clear])

    # 仅故障前 + 故障瞬间（未等到切除）
    X_fault_only = np.hstack([
        np.column_stack([mean_d_pre, max_pacc_f0, loads]),
        d_pre_m, Pacc_f0_m,
    ])

    # 切除后 + 0.10 s 特征
    X_post100 = np.hstack([
        X_full_clear,
        np.column_stack([Ek_p100, max_d_p100, max_w_p100, d_trend]),
        d_p100_m, w_p100_m,
    ])

    return {
        "loads": loads,
        "fault_gens": fault_gens,
        "fault_types": fault_types,
        "t_cls": t_cls,
        "max_spread_deg": max_spread_deg,
        "tsi": tsi,
        "y": y_unstable,
        "X_fault_only": X_fault_only,
        "X_phys_clear": X_phys_clear,
        "X_raw_clear": X_raw_clear,
        "X_full_clear": X_full_clear,
        "X_post100": X_post100,
        "phys_clear_names": np.array(phys_clear_names),
    }


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # 失稳召回率 (1 - 漏报率)
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0  # 失稳漏报率（最危险）
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # 稳定误报率
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if (y_prob is not None and len(np.unique(y_true)) == 2) else np.nan
    ap = average_precision_score(y_true, y_prob) if (y_prob is not None and len(np.unique(y_true)) == 2) else np.nan
    return {
        "acc": acc, "recall": rec, "fnr": fnr, "fpr": fpr, "f1": f1,
        "roc_auc": auc, "pr_auc": ap, "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
    }


def main() -> None:
    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("=== 1. 时域功角曲线与极限切除时间 (CCT) ===")
    # 典型工况：100% 负荷、G4 附近严重三相故障（fault_retain=0.10, post_retain=0.82）
    cct_100 = compute_cct(1.0, 4, 0.08, 0.78)
    t_st = round(cct_100 - 0.035, 3)
    t_un = round(cct_100 + 0.075, 3)
    ts, deg_st, _, sp_st = simulate_single_trajectory(1.0, 4, 0.08, 0.78, t_cl=t_st)
    _, deg_un, _, sp_un = simulate_single_trajectory(1.0, 4, 0.08, 0.78, t_cl=t_un)
    print(f"100% 负荷 G4 附近三相故障（CCT={cct_100*1000:.1f} ms）：")
    print(f"  t_cl={t_st*1000:.0f} ms → 最大功角差 {sp_st:.1f}° (稳定)")
    print(f"  t_cl={t_un*1000:.0f} ms → 最大功角差 {sp_un:.1f}° (失稳)")

    load_grid = [0.8, 0.9, 1.0, 1.1, 1.2]
    ccts = [compute_cct(lv, 4, 0.08, 0.78) for lv in load_grid]
    for lv, c in zip(load_grid, ccts):
        print(f"  负荷 {int(lv*100):3d}% → CCT = {c*1000:.1f} ms")

    # 图 1：左=稳定 vs 失稳功角曲线，右=CCT 随负荷变化
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)
    ax = axes[0]
    for g in range(10):
        lw = 2.0 if g == 4 else 0.9
        alpha = 0.95 if g == 4 else 0.35
        ax.plot(ts, deg_st[:, g], color="#1f77b4", lw=lw, alpha=alpha,
                label=f"Stable (t_cl={t_st*1000:.0f} ms, G4 highlighted)" if g == 4 else None)
        ax.plot(ts, deg_un[:, g], color="#d62728", lw=lw, ls="--", alpha=alpha,
                label=f"Unstable (t_cl={t_un*1000:.0f} ms, G4 highlighted)" if g == 4 else None)
    ax.axhline(180, color="gray", ls=":", lw=1.0, label="180 deg instability ref")
    ax.set_ylim(-60, 260)
    ax.set_xlim(0, 2.5)
    ax.set_xlabel("Time after fault (s)")
    ax.set_ylabel("Rotor angle relative to COI (deg)")
    ax.set_title("10-Gen Swing Curves (100% Load, Fault near G4)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    pcts = [int(lv * 100) for lv in load_grid]
    cct_ms = [c * 1000 for c in ccts]
    ax.plot(pcts, cct_ms, "o-", color="#2ca02c", lw=2.2, markersize=6, label="CCT boundary")
    ax.fill_between(pcts, 0, cct_ms, color="#2ca02c", alpha=0.12, label="Stable region")
    ax.fill_between(pcts, cct_ms, 320, color="#d62728", alpha=0.10, label="Unstable region")
    for x, y_val in zip(pcts, cct_ms):
        ax.annotate(f"{y_val:.0f} ms", (x, y_val), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 320)
    ax.set_xticks(pcts)
    ax.set_xlabel("System load level (% of base)")
    ax.set_ylabel("Critical Clearing Time, CCT (ms)")
    ax.set_title("CCT Shrinks Under Heavy Load")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_swing_curves.png"))
    plt.close(fig)

    print("\n=== 2. 批量生成 1200 组故障工况与类别分布 ===")
    data = generate_dataset(n_cases=1200, seed=20261218)
    y = data["y"]
    print(f"总样本: {len(y)}，失稳: {y.sum()} ({100*y.mean():.1f}%)，稳定: {(1-y).sum()} ({100*(1-y.mean()):.1f}%)")
    for lv in load_grid:
        m = data["loads"] == lv
        print(f"  负荷 {int(lv*100):3d}%: n={m.sum():3d}, 失稳={y[m].sum():3d} ({100*y[m].mean():5.1f}%)")
    for ft, name in [(1, "单相"), (2, "两相"), (3, "三相")]:
        m = data["fault_types"] == ft
        print(f"  {name}故障: n={m.sum():3d} ({100*m.mean():4.1f}%), 失稳={y[m].sum():3d} ({100*y[m].mean():5.1f}%)")

    print("\n=== 3. 分层随机切分（80/20）：分类器对比与代价敏感阈值 ===")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(sss.split(data["X_full_clear"], y))
    X_tr, X_te = data["X_full_clear"][tr_idx], data["X_full_clear"][te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    models = {
        "Dummy (全判稳定)": DummyClassifier(strategy="most_frequent"),
        "DecisionTree (depth=4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=42),
        "LogReg (L2)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "RandomForest (默认 0.5)": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }

    rf_prob_te = None
    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        prob = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else np.zeros(len(y_te))
        pred = (prob >= 0.5).astype(int) if name != "Dummy (全判稳定)" else clf.predict(X_te)
        m = eval_metrics(y_te, pred, prob if name != "Dummy (全判稳定)" else None)
        print(f"  {name:24s} | Acc={m['acc']:.3f} | 失稳召回={m['recall']:.3f} (漏报FN={m['fn']:2d}) | 误报率={m['fpr']:.3f} (FP={m['fp']:2d}) | F1={m['f1']:.3f} | AUC={m['roc_auc']:.3f}")
        if name == "RandomForest (默认 0.5)":
            rf_prob_te = prob

    # 代价敏感阈值：把随机森林的判定阈值从 0.5 下调
    print("  -- 随机森林阈值扫描（测试集，代价敏感：降低失稳漏报 FN） --")
    thresholds = [0.50, 0.35, 0.25, 0.18, 0.12]
    thr_recs, thr_fprs = [], []
    for thr in thresholds:
        pred_t = (rf_prob_te >= thr).astype(int)
        m = eval_metrics(y_te, pred_t, rf_prob_te)
        thr_recs.append(m["recall"])
        thr_fprs.append(m["fpr"])
        print(f"  RF (thr={thr:.2f})             | Acc={m['acc']:.3f} | 失稳召回={m['recall']:.3f} (漏报FN={m['fn']:2d}) | 误报率={m['fpr']:.3f} (FP={m['fp']:2d}) | F1={m['f1']:.3f}")

    # 输出浅层决策树在物理特征上的前两层规则（课堂可解释性展示）
    dt_phys = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
    dt_phys.fit(data["X_phys_clear"][tr_idx], y_tr)
    m_dtp = eval_metrics(y_te, dt_phys.predict(data["X_phys_clear"][te_idx]),
                         dt_phys.predict_proba(data["X_phys_clear"][te_idx])[:, 1])
    print(f"\n  仅用 9 个物理汇总特征的 3 层决策树: Acc={m_dtp['acc']:.3f}, 失稳召回={m_dtp['recall']:.3f}, AUC={m_dtp['roc_auc']:.3f}")
    print(export_text(dt_phys, feature_names=list(data["phys_clear_names"])))

    print("=== 4. 观测窗口消融（精度 vs 决策延迟） ===")
    window_sets = [
        ("仅故障前+故障瞬间 (无 t_cl)", data["X_fault_only"]),
        ("故障切除瞬间 (t = t_cl)", data["X_full_clear"]),
        ("切除后 +0.10 s (多等 100 ms)", data["X_post100"]),
    ]
    for label, Xw in window_sets:
        rf_w = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf_w.fit(Xw[tr_idx], y_tr)
        prob_w = rf_w.predict_proba(Xw[te_idx])[:, 1]
        m_w = eval_metrics(y_te, (prob_w >= 0.5).astype(int), prob_w)
        print(f"  {label:28s} | Acc={m_w['acc']:.3f} | 失稳召回={m_w['recall']:.3f} (FN={m_w['fn']:2d}) | 误报率={m_w['fpr']:.3f} | AUC={m_w['roc_auc']:.3f} | PR-AUC={m_w['pr_auc']:.3f}")

    print("\n=== 5. 泛化陷阱：未见重负荷外推 & 未见故障点 ===")
    # 场景 A：负荷外推（用 80%~100% 负荷训练，测试 110%~120% 重负荷）
    tr_load = data["loads"] <= 1.0
    te_load = data["loads"] > 1.0
    print(f"  [负荷外推] 训练集(80~100%): n={tr_load.sum()}, 失稳={y[tr_load].sum()} ({100*y[tr_load].mean():.1f}%)")
    print(f"             测试集(110~120%): n={te_load.sum()}, 失稳={y[te_load].sum()} ({100*y[te_load].mean():.1f}%)")

    extrap_results = []
    for feat_label, Xf in [
        ("仅逐机组原始特征 (50维)", data["X_raw_clear"]),
        ("9维物理汇总特征", data["X_phys_clear"]),
        ("全部特征 (59维)", data["X_full_clear"]),
    ]:
        rf_e = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf_e.fit(Xf[tr_load], y[tr_load])
        prob_e = rf_e.predict_proba(Xf[te_load])[:, 1]
        m50 = eval_metrics(y[te_load], (prob_e >= 0.50).astype(int), prob_e)
        m20 = eval_metrics(y[te_load], (prob_e >= 0.20).astype(int), prob_e)
        extrap_results.append((feat_label, m50, m20))
        print(f"    {feat_label:22s} | thr=0.50: Acc={m50['acc']:.3f}, 失稳召回={m50['recall']:.3f} (FN={m50['fn']:2d}), FPR={m50['fpr']:.3f} | thr=0.20: 失稳召回={m20['recall']:.3f} (FN={m20['fn']:2d}), FPR={m20['fpr']:.3f}")

    # 场景 B：未见故障点（留出 G8、G9 附近故障作为测试集）
    tr_loc = ~np.isin(data["fault_gens"], [8, 9])
    te_loc = np.isin(data["fault_gens"], [8, 9])
    print(f"  [未见故障点] 训练集(G1~G7): n={tr_loc.sum()}, 失稳={y[tr_loc].sum()} ({100*y[tr_loc].mean():.1f}%)")
    print(f"               测试集(G8~G9): n={te_loc.sum()}, 失稳={y[te_loc].sum()} ({100*y[te_loc].mean():.1f}%)")
    loc_results = []
    for feat_label, Xf in [
        ("仅逐机组原始特征 (50维)", data["X_raw_clear"]),
        ("9维物理汇总特征", data["X_phys_clear"]),
        ("全部特征 (59维)", data["X_full_clear"]),
    ]:
        rf_l = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf_l.fit(Xf[tr_loc], y[tr_loc])
        prob_l = rf_l.predict_proba(Xf[te_loc])[:, 1]
        m50 = eval_metrics(y[te_loc], (prob_l >= 0.50).astype(int), prob_l)
        m20 = eval_metrics(y[te_loc], (prob_l >= 0.20).astype(int), prob_l)
        loc_results.append((feat_label, m50, m20))
        print(f"    {feat_label:22s} | thr=0.50: Acc={m50['acc']:.3f}, 失稳召回={m50['recall']:.3f} (FN={m50['fn']:2d}), FPR={m50['fpr']:.3f} | thr=0.20: 失稳召回={m20['recall']:.3f} (FN={m20['fn']:2d}), FPR={m20['fpr']:.3f}")

    # 图 2：左=代价敏感阈值权衡曲线，右=随机切分 vs 负荷外推 vs 未见故障点（失稳召回对比）
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=150)

    ax = axes[0]
    dense_thrs = np.linspace(0.05, 0.85, 81)
    recs_d, fprs_d = [], []
    for th in dense_thrs:
        m = eval_metrics(y_te, (rf_prob_te >= th).astype(int))
        recs_d.append(m["recall"] * 100)
        fprs_d.append(m["fpr"] * 100)
    ax.plot(fprs_d, recs_d, "-", color="#1f77b4", lw=2.2, label="RF threshold sweep")
    for th, r, f in zip([0.50, 0.25, 0.12], [thr_recs[0], thr_recs[2], thr_recs[4]], [thr_fprs[0], thr_fprs[2], thr_fprs[4]]):
        ax.scatter([f * 100], [r * 100], s=60, zorder=5, color="#d62728" if th == 0.50 else "#2ca02c")
        ax.annotate(f"thr={th:.2f}\n(Rec={r*100:.1f}%, FPR={f*100:.1f}%)",
                    (f * 100, r * 100), textcoords="offset points",
                    xytext=(8, -14 if th == 0.50 else -20), fontsize=8)
    ax.set_xlabel("False Alarm Rate on Stable Cases (%)")
    ax.set_ylabel("Unstable Recall (%)  [1 - Missed Instability]")
    ax.set_title("Cost-Sensitive Threshold Trade-off (RF, Random Split)")
    ax.set_xlim(-0.5, max(12, max(fprs_d) * 1.18))
    ax.set_ylim(50, 103)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    scenarios = ["Random Split\n(all loads/locs)", "Heavy Load\n(110-120% unseen)", "Unseen Fault Loc\n(G8-G9 held out)"]
    # 对比：逐机组原始特征 (thr=0.5) vs 物理汇总特征 (thr=0.5) vs 物理汇总特征 (thr=0.20)
    rf_raw_rand = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(data["X_raw_clear"][tr_idx], y_tr)
    rf_phy_rand = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(data["X_phys_clear"][tr_idx], y_tr)
    r_raw_rand = eval_metrics(y_te, rf_raw_rand.predict(data["X_raw_clear"][te_idx]))["recall"] * 100
    p_phy_rand = rf_phy_rand.predict_proba(data["X_phys_clear"][te_idx])[:, 1]
    r_phy_rand50 = eval_metrics(y_te, (p_phy_rand >= 0.50).astype(int))["recall"] * 100
    r_phy_rand20 = eval_metrics(y_te, (p_phy_rand >= 0.20).astype(int))["recall"] * 100

    vals_raw50 = [r_raw_rand, extrap_results[0][1]["recall"] * 100, loc_results[0][1]["recall"] * 100]
    vals_phy50 = [r_phy_rand50, extrap_results[1][1]["recall"] * 100, loc_results[1][1]["recall"] * 100]
    vals_phy20 = [r_phy_rand20, extrap_results[1][2]["recall"] * 100, loc_results[1][2]["recall"] * 100]

    x = np.arange(len(scenarios))
    w = 0.25
    b1 = ax.bar(x - w, vals_raw50, width=w, color="#ff7f0e", label="Raw per-gen (thr=0.50)")
    b2 = ax.bar(x, vals_phy50, width=w, color="#1f77b4", label="Physics summary (thr=0.50)")
    b3 = ax.bar(x + w, vals_phy20, width=w, color="#2ca02c", label="Physics summary (thr=0.20)")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h_val = bar.get_height()
            ax.annotate(f"{h_val:.1f}%", (bar.get_x() + bar.get_width() / 2, h_val),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Unstable Recall (%)")
    ax.set_title("Generalization: Random vs Heavy Load vs Unseen Fault")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_tsa_eval.png"))
    plt.close(fig)

    print(f"\n完成，用时 {time.time() - t0:.2f} s。")


if __name__ == "__main__":
    main()
