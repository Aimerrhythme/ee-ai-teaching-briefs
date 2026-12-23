#!/usr/bin/env python3
"""
Wind Turbine SCADA Early Fault Detection: Normal Behavior Model (NBM) & CARE Score Demo
Classroom simulation inspired by the CARE to Compare benchmark (Gueck et al., Data 2024)
and chronological threshold calibration (Liu et al., WESD 2026).

Note: Uses physics-grounded synthetic 10-minute SCADA data (not real turbine records)
so the script runs self-contained in seconds without downloading the 5.5 GB Zenodo archive.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.covariance import LedoitWolf

RNG = np.random.default_rng(20261223)

FEATURE_NAMES = [
    "wind_speed",      # m/s
    "ambient_temp",    # degC
    "gen_rpm",         # rpm
    "pitch_deg",       # deg
    "active_power",    # kW
    "gbx_brg_temp",    # degC
    "gbx_oil_temp",    # degC
    "gen_stator_temp", # degC
    "gen_brg_temp",    # degC
    "nacelle_temp",    # degC
    "vib_rms",         # mm/s
    "hyd_pressure",    # bar
]


def simulate_scada_block(
    n_steps: int,
    rng: np.random.Generator,
    base_amb_temp: float = 12.0,
    wind_mean: float = 8.0,
    fault_type: str | None = None,
    fault_start_frac: float = 0.5,
):
    """Simulate 10-minute wind turbine SCADA signals with thermal inertia and status_normal."""
    wind = np.zeros(n_steps)
    wind[0] = wind_mean
    for i in range(1, n_steps):
        diurnal = 1.1 * np.sin(2 * np.pi * i / 144.0)
        wind[i] = 0.94 * wind[i - 1] + 0.06 * (wind_mean + diurnal) + rng.normal(0, 0.70)
    wind = np.clip(wind, 0.5, 24.0)

    amb = np.zeros(n_steps)
    amb[0] = base_amb_temp
    for i in range(1, n_steps):
        diurnal = 4.0 * np.sin(2 * np.pi * (i - 36) / 144.0)
        amb[i] = 0.985 * amb[i - 1] + 0.015 * (base_amb_temp + diurnal) + rng.normal(0, 0.22)

    # Status: 1 = normal grid-connected operation, 0 = curtailment / maintenance / low-wind standstill
    status_normal = np.ones(n_steps, dtype=int)
    status_normal[wind < 3.0] = 0
    for _ in range(2):
        s0 = int(rng.integers(int(0.05 * n_steps), int(0.85 * n_steps)))
        dur = int(rng.integers(12, 28))
        status_normal[s0 : min(n_steps, s0 + dur)] = 0

    # Nonlinear power curve (2000 kW rated, cut-in 3 m/s, rated 12 m/s)
    p_norm = np.clip((wind - 3.0) / (12.0 - 3.0), 0.0, 1.0)
    power_ideal = 2000.0 * (p_norm ** 3)
    power = np.where(status_normal == 1, power_ideal + rng.normal(0, 22.0, n_steps), rng.uniform(0, 120.0, n_steps))
    power = np.clip(power, 0.0, 2050.0)
    p_pu = power / 2000.0

    gen_rpm = np.where(
        status_normal == 1,
        900.0 + 600.0 * np.sqrt(np.clip(p_pu, 0, 1)) + rng.normal(0, 10.0, n_steps),
        rng.uniform(0, 200.0, n_steps),
    )
    pitch = np.where(
        status_normal == 1,
        np.where(wind > 12.0, 2.0 + 1.8 * (wind - 12.0), 0.5) + rng.normal(0, 0.30, n_steps),
        85.0 + rng.normal(0, 1.0, n_steps),
    )
    pitch = np.clip(pitch, 0.0, 90.0)

    # First-order thermal dynamics (realistic ranges: gbx_brg ~ 50-78C normal, up to 86C hot summer)
    gbx_brg = np.zeros(n_steps)
    gbx_oil = np.zeros(n_steps)
    gen_stator = np.zeros(n_steps)
    gen_brg = np.zeros(n_steps)
    nacelle = np.zeros(n_steps)

    nacelle[0] = amb[0] + 6.0
    gbx_oil[0] = nacelle[0] + 22.0
    gbx_brg[0] = gbx_oil[0] + 6.0
    gen_stator[0] = nacelle[0] + 35.0
    gen_brg[0] = nacelle[0] + 20.0

    for i in range(1, n_steps):
        nac_eq = amb[i] + 5.0 + 4.5 * p_pu[i]
        nacelle[i] = 0.88 * nacelle[i - 1] + 0.12 * nac_eq + rng.normal(0, 0.22)

        gbx_oil_eq = nacelle[i] + 15.0 + 16.0 * p_pu[i] + 0.003 * gen_rpm[i]
        gbx_oil[i] = 0.85 * gbx_oil[i - 1] + 0.15 * gbx_oil_eq + rng.normal(0, 0.28)

        gbx_brg_eq = gbx_oil[i] + 4.5 + 8.5 * p_pu[i] + 0.002 * gen_rpm[i]
        gbx_brg[i] = 0.80 * gbx_brg[i - 1] + 0.20 * gbx_brg_eq + rng.normal(0, 0.30)

        # Copper loss scales nonlinearly with I^2*R ~ p_pu^2
        gen_stator_eq = nacelle[i] + 18.0 + 44.0 * (p_pu[i] ** 2) + 6.0 * p_pu[i]
        gen_stator[i] = 0.78 * gen_stator[i - 1] + 0.22 * gen_stator_eq + rng.normal(0, 0.40)

        gen_brg_eq = nacelle[i] + 12.0 + 14.0 * p_pu[i] + 0.004 * gen_rpm[i]
        gen_brg[i] = 0.82 * gen_brg[i - 1] + 0.18 * gen_brg_eq + rng.normal(0, 0.30)

    vib_rms = 0.8 + 1.3 * p_pu + 0.0004 * gen_rpm + rng.normal(0, 0.10, n_steps)
    hyd_p = 160.0 - 3.0 * (pitch > 5.0) + rng.normal(0, 0.9, n_steps)

    # Gradual early-fault degradation in second half of anomaly event
    ground_truth = np.zeros(n_steps, dtype=int)
    if fault_type is not None:
        f0 = int(n_steps * fault_start_frac)
        ground_truth[f0:] = 1
        ramp = np.zeros(n_steps)
        ramp[f0:] = np.linspace(0.20, 1.0, n_steps - f0)
        if fault_type == "gbx_bearing":
            gbx_brg += 10.5 * ramp
            gbx_oil += 3.0 * ramp
            vib_rms += 0.55 * ramp
        elif fault_type == "gen_stator":
            gen_stator += (13.5 * ramp) * (0.45 + 0.75 * p_pu)
            gen_brg += 2.0 * ramp
        elif fault_type == "hyd_leak":
            hyd_p -= 8.5 * ramp
            pitch += 0.6 * ramp * (status_normal == 1)

    X = np.column_stack([
        wind, amb, gen_rpm, pitch, power,
        gbx_brg, gbx_oil, gen_stator, gen_brg, nacelle,
        vib_rms, hyd_p,
    ])
    return X, status_normal, ground_truth


# --- CARE Score (Gueck, Roelofs & Faulstich, Data 2024, 9(12), 138) ---
def compute_criticality(preds: np.ndarray, status_normal: np.ndarray) -> np.ndarray:
    crit = np.zeros(len(preds) + 1, dtype=int)
    for i in range(len(preds)):
        if status_normal[i] == 1:
            crit[i + 1] = crit[i] + 1 if preds[i] == 1 else max(crit[i] - 1, 0)
        else:
            crit[i + 1] = crit[i]
    return crit[1:]


def f_beta_score(tp: int, fp: int, fn: int, beta: float = 0.5) -> float:
    denom = (1 + beta ** 2) * tp + (beta ** 2) * fn + fp
    return ((1 + beta ** 2) * tp) / denom if denom > 0 else 0.0


def weighted_earliness(preds_event: np.ndarray) -> float:
    m = len(preds_event)
    rel = np.linspace(0.0, 1.0, m)
    w = np.where(rel <= 0.5, 1.0, 2.0 * (1.0 - rel))
    denom = np.sum(w)
    return float(np.sum(w * preds_event) / denom) if denom > 0 else 0.0


def evaluate_care(events, preds_list, crit_threshold: int = 72, beta: float = 0.5):
    cov_list, ws_list, acc_list = [], [], []
    ev_tp = ev_fp = ev_fn = ev_tn = 0

    for ev, p in zip(events, preds_list):
        s = ev["status"]
        gt = ev["gt"]
        crit = compute_criticality(p, s)
        alarm = int(np.max(crit) >= crit_threshold)

        if ev["is_anomaly"]:
            if alarm == 1:
                ev_tp += 1
            else:
                ev_fn += 1
            mask = s == 1
            tp = int(np.sum((p[mask] == 1) & (gt[mask] == 1)))
            fp = int(np.sum((p[mask] == 1) & (gt[mask] == 0)))
            fn = int(np.sum((p[mask] == 0) & (gt[mask] == 1)))
            cov_list.append(f_beta_score(tp, fp, fn, beta=beta))
            anom_idx = np.where(gt == 1)[0]
            ws_list.append(weighted_earliness(p[anom_idx] * s[anom_idx]))
        else:
            if alarm == 1:
                ev_fp += 1
            else:
                ev_tn += 1
            mask = s == 1
            tn = int(np.sum(p[mask] == 0))
            fp = int(np.sum(p[mask] == 1))
            acc_list.append(tn / (tn + fp) if (tn + fp) > 0 else 1.0)

    cov = float(np.mean(cov_list))
    ws = float(np.mean(ws_list))
    acc = float(np.mean(acc_list))
    ef = f_beta_score(ev_tp, ev_fp, ev_fn, beta=beta)

    if ev_tp == 0:
        care = 0.0
    elif acc < 0.5:
        care = acc
    else:
        care = (1.0 * cov + 1.0 * ws + 1.0 * ef + 2.0 * acc) / 5.0

    return {
        "CARE": care, "Coverage": cov, "Accuracy": acc,
        "Reliability": ef, "Earliness": ws,
        "ev_TP": ev_tp, "ev_FP": ev_fp, "ev_FN": ev_fn, "ev_TN": ev_tn,
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. Full-season Normal Training (90d: winter 5C + mild 17C + summer 29C)
    #    + Disjoint Chronological Calibration (21d covering mild + warm)
    tr_blocks = [
        simulate_scada_block(4320, RNG, base_amb_temp=5.0, wind_mean=9.0),
        simulate_scada_block(4320, RNG, base_amb_temp=17.0, wind_mean=8.0),
        simulate_scada_block(4320, RNG, base_amb_temp=29.0, wind_mean=9.5),
    ]
    X_train_raw = np.vstack([b[0] for b in tr_blocks])
    s_train = np.concatenate([b[1] for b in tr_blocks])

    cal_blocks = [
        simulate_scada_block(1512, RNG, base_amb_temp=14.0, wind_mean=8.5),
        simulate_scada_block(1512, RNG, base_amb_temp=27.0, wind_mean=9.5),
    ]
    X_cal_raw = np.vstack([b[0] for b in cal_blocks])
    s_cal = np.concatenate([b[1] for b in cal_blocks])

    X_train_norm = X_train_raw[s_train == 1]
    X_cal_norm = X_cal_raw[s_cal == 1]

    # 2. 20 Test Events (14 days = 2016 steps each): 10 anomaly + 10 normal (3 hot-summer high-wind)
    events = []
    fault_types = ["gbx_bearing"] * 4 + ["gen_stator"] * 3 + ["hyd_leak"] * 3
    for idx, ft in enumerate(fault_types):
        amb_t = float(RNG.uniform(8.0, 22.0))
        w_m = float(RNG.uniform(7.5, 10.5))
        X_ev, s_ev, gt_ev = simulate_scada_block(
            2016, RNG, base_amb_temp=amb_t, wind_mean=w_m, fault_type=ft, fault_start_frac=0.5
        )
        events.append({"id": f"A{idx+1}_{ft}", "X": X_ev, "status": s_ev, "gt": gt_ev, "is_anomaly": True, "amb": amb_t})

    for idx in range(10):
        if idx < 3:
            amb_t, w_m = float(RNG.uniform(28.0, 31.0)), float(RNG.uniform(10.5, 12.5))
        else:
            amb_t, w_m = float(RNG.uniform(8.0, 22.0)), float(RNG.uniform(7.0, 10.5))
        X_ev, s_ev, gt_ev = simulate_scada_block(
            2016, RNG, base_amb_temp=amb_t, wind_mean=w_m, fault_type=None
        )
        events.append({"id": f"N{idx+1}_{'hot' if idx < 3 else 'std'}", "X": X_ev, "status": s_ev, "gt": gt_ev, "is_anomaly": False, "amb": amb_t})

    # 3. Fit Normal Behavior Models (normal-status only)
    scaler = StandardScaler().fit(X_train_norm)
    Z_train = scaler.transform(X_train_norm)
    Z_cal = scaler.transform(X_cal_norm)

    pca = PCA(n_components=5, random_state=42).fit(Z_train)
    cal_err_pca = Z_cal - pca.inverse_transform(pca.transform(Z_cal))
    cal_score_pca = np.sqrt(np.mean(cal_err_pca ** 2, axis=1))
    thr_pca = float(np.quantile(cal_score_pca, 0.995))

    ae = MLPRegressor(
        hidden_layer_sizes=(12, 5, 12),
        activation="tanh",
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    ).fit(Z_train, Z_train)
    cal_err_ae = Z_cal - ae.predict(Z_cal)
    cal_score_ae_rmse = np.sqrt(np.mean(cal_err_ae ** 2, axis=1))
    thr_ae_rmse = float(np.quantile(cal_score_ae_rmse, 0.995))

    lw = LedoitWolf().fit(cal_err_ae)
    cal_score_ae_maha = np.sqrt(lw.mahalanobis(cal_err_ae))
    thr_ae_maha = float(np.quantile(cal_score_ae_maha, 0.995))

    # Also train a "no-summer" AE (only winter + mild blocks) for seasonal-coverage ablation
    X_nosum = np.vstack([tr_blocks[0][0][tr_blocks[0][1] == 1], tr_blocks[1][0][tr_blocks[1][1] == 1]])
    sc_ns = StandardScaler().fit(X_nosum)
    ae_ns = MLPRegressor(
        hidden_layer_sizes=(12, 5, 12), activation="tanh", max_iter=300,
        random_state=42, early_stopping=True, validation_fraction=0.1,
    ).fit(sc_ns.transform(X_nosum), sc_ns.transform(X_nosum))
    Z_cal_ns = sc_ns.transform(cal_blocks[0][0][cal_blocks[0][1] == 1])
    thr_ns = float(np.quantile(np.sqrt(np.mean((Z_cal_ns - ae_ns.predict(Z_cal_ns)) ** 2, axis=1)), 0.995))

    def get_preds_static():
        return [
            ((ev["X"][:, 5] > 78.0) | (ev["X"][:, 7] > 103.0) | (ev["X"][:, 11] < 152.5)).astype(int)
            for ev in events
        ]

    scores_pca = [
        np.sqrt(np.mean((scaler.transform(ev["X"]) - pca.inverse_transform(pca.transform(scaler.transform(ev["X"])))) ** 2, axis=1))
        for ev in events
    ]
    scores_ae_rmse = [
        np.sqrt(np.mean((scaler.transform(ev["X"]) - ae.predict(scaler.transform(ev["X"]))) ** 2, axis=1))
        for ev in events
    ]
    scores_ae_maha = [
        np.sqrt(lw.mahalanobis(scaler.transform(ev["X"]) - ae.predict(scaler.transform(ev["X"]))))
        for ev in events
    ]
    scores_ae_nosum = [
        np.sqrt(np.mean((sc_ns.transform(ev["X"]) - ae_ns.predict(sc_ns.transform(ev["X"]))) ** 2, axis=1))
        for ev in events
    ]

    methods = {
        "Static Threshold": get_preds_static(),
        "PCA + RMSE (q=0.995)": [(sc > thr_pca).astype(int) for sc in scores_pca],
        "AE + RMSE (q=0.995)": [(sc > thr_ae_rmse).astype(int) for sc in scores_ae_rmse],
        "AE + Mahalanobis (q=0.995)": [(sc > thr_ae_maha).astype(int) for sc in scores_ae_maha],
    }

    print("=== Wind Turbine SCADA NBM & CARE Score Demo ===")
    print(f"Train normal points: {len(X_train_norm)} / {len(X_train_raw)} (full-season, status filtered)")
    print(f"Calib normal points: {len(X_cal_norm)} / {len(X_cal_raw)} (disjoint chronological block)")
    print(f"Test suite: 20 events x 2016 steps (10 anomaly, 10 normal incl. 3 hot-summer high-wind)")
    print(f"Thresholds (q=0.995): PCA_RMSE={thr_pca:.3f}, AE_RMSE={thr_ae_rmse:.3f}, AE_Maha={thr_ae_maha:.3f}\n")

    print("=== Table 1: Method Comparison (Criticality t_c = 72, i.e., 12 h) ===")
    header = f"{'Method':<28} | {'CARE':>6} | {'Cov':>6} | {'Acc':>6} | {'Rel':>6} | {'Early':>6} | {'TP/10':>5} | {'FP/10':>5}"
    print(header)
    print("-" * len(header))
    res_table = {}
    for name, plist in methods.items():
        r = evaluate_care(events, plist, crit_threshold=72)
        res_table[name] = r
        print(
            f"{name:<28} | {r['CARE']:6.3f} | {r['Coverage']:6.3f} | {r['Accuracy']:6.3f} | "
            f"{r['Reliability']:6.3f} | {r['Earliness']:6.3f} | {r['ev_TP']:2d}/10 | {r['ev_FP']:2d}/10"
        )

    # Ablation A: Calibration Quantile Sweep on AE + Mahalanobis
    print("\n=== Table 2: Calibration Quantile Sweep (AE + Mahalanobis, t_c = 72) ===")
    quantiles = [0.95, 0.98, 0.99, 0.995, 0.999]
    q_results = []
    print(f"{'Quantile (1-a)':<15} | {'Thr':>6} | {'CARE':>6} | {'Cov':>6} | {'Acc':>6} | {'Rel':>6} | {'Early':>6} | {'TP':>2} | {'FP':>2}")
    print("-" * 76)
    for q in quantiles:
        thr = float(np.quantile(cal_score_ae_maha, q))
        plist = [(sc > thr).astype(int) for sc in scores_ae_maha]
        r = evaluate_care(events, plist, crit_threshold=72)
        q_results.append((q, thr, r))
        print(
            f"{q:<15.3f} | {thr:6.2f} | {r['CARE']:6.3f} | {r['Coverage']:6.3f} | {r['Accuracy']:6.3f} | "
            f"{r['Reliability']:6.3f} | {r['Earliness']:6.3f} | {r['ev_TP']:2d} | {r['ev_FP']:2d}"
        )

    # Ablation B: Criticality counter effect (AE + Mahalanobis, q=0.995)
    print("\n=== Table 3: Criticality Counter Effect (AE + Mahalanobis, q=0.995) ===")
    for tc in [1, 18, 36, 72, 144]:
        r = evaluate_care(events, methods["AE + Mahalanobis (q=0.995)"], crit_threshold=tc)
        print(f"t_c={tc:3d} ({tc/6:4.1f} h) -> CARE={r['CARE']:.3f}, Rel={r['Reliability']:.3f}, TP={r['ev_TP']}/10, FP={r['ev_FP']}/10")

    # Ablation C: Missing summer season in training data (AE + RMSE, q=0.995)
    r_ns = evaluate_care(events, [(sc > thr_ns).astype(int) for sc in scores_ae_nosum], crit_threshold=72)
    print("\n=== Table 4: Seasonal Coverage Ablation (AE + RMSE, q=0.995, t_c = 72) ===")
    print(f"Full-season train (5/17/29 C) : CARE={res_table['AE + RMSE (q=0.995)']['CARE']:.3f}, Acc={res_table['AE + RMSE (q=0.995)']['Accuracy']:.3f}, TP={res_table['AE + RMSE (q=0.995)']['ev_TP']}/10, FP={res_table['AE + RMSE (q=0.995)']['ev_FP']}/10")
    print(f"Missing summer (5/17 C only)  : CARE={r_ns['CARE']:.3f}, Acc={r_ns['Accuracy']:.3f}, TP={r_ns['ev_TP']}/10, FP={r_ns['ev_FP']}/10")

    # --- Figure 1: Anomaly Event (A1 gbx_bearing) vs Hot-Summer Normal Event (N1 hot) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    days = np.arange(2016) / 144.0
    for col, (ev_idx, title) in enumerate([
        (0, "Anomaly Event: Gearbox Bearing Drift (A1)"),
        (10, "Normal Event: Hot Summer High Wind (N1)"),
    ]):
        ev = events[ev_idx]
        s = ev["status"]
        sc_ae = scores_ae_rmse[ev_idx]
        sc_plot = np.where(s == 1, sc_ae, np.nan)
        pred_ae = (sc_ae > thr_ae_rmse).astype(int)
        crit_ae = compute_criticality(pred_ae, s)

        ax_top = axes[0, col]
        ax_top.plot(days, ev["X"][:, 5], color="#1f77b4", lw=1.0, label="Gearbox Brg Temp (°C)")
        ax_top.axhline(78.0, color="#d62728", ls="--", lw=1.2, label="Static Limit (78 °C)")
        if ev["is_anomaly"]:
            ax_top.axvspan(7.0, 14.0, color="#ffcccc", alpha=0.35, label="True Anomaly Window")
        ax_top.set_title(title, fontsize=11, fontweight="bold")
        ax_top.set_ylabel("Temperature (°C)")
        ax_top.set_ylim(45, 95)
        ax_top.legend(loc="upper left", fontsize=8)
        ax_top.grid(alpha=0.25)

        ax_bot = axes[1, col]
        ax_bot.plot(days, sc_plot, color="#2ca02c", lw=0.95, alpha=0.9, label="AE RMSE (normal status)")
        ax_bot.axhline(thr_ae_rmse, color="#ff7f0e", ls="--", lw=1.2, label=f"Calib Thr (q=0.995: {thr_ae_rmse:.3f})")
        ax_bot.set_ylabel("Reconstruction RMSE", color="#2ca02c")
        ax_bot.set_xlabel("Time (days)")
        ax_bot.set_ylim(0, 0.50)
        ax_bot.grid(alpha=0.25)

        ax_r = ax_bot.twinx()
        ax_r.plot(days, crit_ae, color="#9467bd", lw=1.6, label="Criticality Counter")
        ax_r.axhline(72, color="#9467bd", ls=":", lw=1.2, label="Event Alarm (t_c=72)")
        ax_r.set_ylabel("Criticality Counter", color="#9467bd")
        ax_r.set_ylim(0, max(120, int(np.max(crit_ae) * 1.15)))

        h1, l1 = ax_bot.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax_bot.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    plt.tight_layout()
    fig1_path = os.path.join(out_dir, "fig_nbm_timeseries.png")
    plt.savefig(fig1_path, dpi=150)
    plt.close()

    # --- Figure 2: Method Comparison & Quantile Trade-off ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    m_names = ["Static\nThreshold", "PCA +\nRMSE", "AE +\nRMSE", "AE +\nMahalanobis"]
    m_keys = list(methods.keys())
    metrics = ["CARE", "Coverage", "Accuracy", "Reliability", "Earliness"]
    x = np.arange(len(m_names))
    w = 0.15
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, met in enumerate(metrics):
        vals = [res_table[k][met] for k in m_keys]
        ax1.bar(x + (i - 2) * w, vals, width=w, label=met, color=colors[i])
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names, fontsize=9)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Score")
    ax1.set_title("CARE Sub-scores by Method (t_c = 72)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8, ncol=3)
    ax1.grid(axis="y", alpha=0.25)

    qs = [item[0] for item in q_results]
    q_labels = [f"{q:.3f}" for q in qs]
    xi = np.arange(len(qs))
    ax2.plot(xi, [item[2]["CARE"] for item in q_results], "o-", lw=2.2, color="#1f77b4", label="CARE")
    ax2.plot(xi, [item[2]["Accuracy"] for item in q_results], "s--", lw=1.4, color="#2ca02c", label="Accuracy (Normal)")
    ax2.plot(xi, [item[2]["Reliability"] for item in q_results], "^--", lw=1.4, color="#d62728", label="Reliability (EF0.5)")
    ax2.plot(xi, [item[2]["Earliness"] for item in q_results], "d--", lw=1.4, color="#9467bd", label="Earliness (WS)")
    ax2.set_xticks(xi)
    ax2.set_xticklabels(q_labels, fontsize=9)
    ax2.set_xlabel("Calibration Quantile (1 - alpha)")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("Threshold Trade-off (AE + Mahalanobis)", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig2_path = os.path.join(out_dir, "fig_care_tradeoff.png")
    plt.savefig(fig2_path, dpi=150)
    plt.close()

    print(f"\nSaved figures: {os.path.basename(fig1_path)}, {os.path.basename(fig2_path)}")


if __name__ == "__main__":
    main()
