import numpy as np
from datetime import datetime
from thermal_solver_1d import solve_1d_thermal_engine
from metallurgy_solver_1d import (
    calculate_pags,
    calculate_critical_temps,
    simulate_phase_transformations,
    predict_radial_hardness,
)
from jominy_calibration import calculate_ideal_diameter_DI, predict_jominy_curve


def calculate_tempered_hardness(as_quenched_HRC, phase_results, comp, T_temper_C=500.0, time_hours=2.0):
    if T_temper_C <= 100.0 or time_hours <= 0.0:
        return as_quenched_HRC.copy(), 0.0

    C = comp.get('C', 0.40)
    Cr = comp.get('Cr', 0.0)
    Mo = comp.get('Mo', 0.0)
    Si = comp.get('Si', 0.25)

    C_hj = 20.0 - 2.5 * C
    T_K = T_temper_C + 273.15
    HJP = T_K * (C_hj + np.log10(max(time_hours, 0.05)))

    base_tempered_M = 65.0 * np.sqrt(C / 0.40) - 0.0038 * max(0.0, HJP - 9500.0)
    alloy_retardation = (2.8 * Cr + 6.5 * Mo + 2.2 * Si) * (max(0.0, HJP - 11000.0) / 6000.0)

    sec_peak = 0.0
    if 475.0 <= T_temper_C <= 575.0 and (Mo > 0.1 or Cr > 0.8):
        sec_peak = 2.5 * Mo + 0.8 * Cr

    hrc_tempered_M = np.clip(base_tempered_M + alloy_retardation + sec_peak, 22.0, 65.0)

    n_nodes = len(as_quenched_HRC)
    tempered_HRC = np.zeros(n_nodes)

    for i in range(n_nodes):
        x_m = phase_results["X_martensite"][i]
        x_other = 1.0 - x_m
        hrc_m_eff = min(as_quenched_HRC[i], hrc_tempered_M)
        hrc_other_eff = as_quenched_HRC[i] * (1.0 - 0.12 * max(0.0, (T_temper_C - 200.0) / 450.0))
        tempered_HRC[i] = x_m * hrc_m_eff + x_other * hrc_other_eff

    return tempered_HRC, float(HJP)


def assess_quench_crack_risk(time_arr, T_history, phase_results, comp, medium="oil", agitation=1.0):
    C = comp.get('C', 0.40)
    Ms = phase_results["critical_temps"]["Ms"]

    base_H = {"oil": 0.35, "polymer": 0.65, "water": 1.20}.get(medium.lower(), 0.35)
    grossmann_H = base_H * (0.7 + 0.3 * agitation)

    delta_T_curve = T_history[:, 0] - T_history[:, -1]
    max_delta_T = float(np.max(delta_T_curve))
    time_of_max_dT = float(time_arr[np.argmax(delta_T_curve)])

    surf_M = phase_results["X_martensite"][-1]
    core_M = phase_results["X_martensite"][0]
    phase_gradient = abs(surf_M - core_M)

    carbon_risk = np.clip((C - 0.25) * 90.0, 0.0, 35.0)
    thermal_risk = np.clip((max_delta_T - 150.0) / 10.0, 0.0, 35.0)
    ms_risk = np.clip((350.0 - Ms) * 0.12, 0.0, 20.0)
    gradient_risk = phase_gradient * 10.0

    total_risk_score = float(np.clip(carbon_risk + thermal_risk + ms_risk + gradient_risk, 0.0, 100.0))

    if total_risk_score < 35.0:
        risk_level = "LOW (Safe Process Window)"
    elif total_risk_score < 65.0:
        risk_level = "MODERATE (Monitor Agitation / Consider Martempering)"
    else:
        risk_level = "HIGH (Severe Distortion / Quench Cracking Hazard)"

    return {
        "crack_risk_score": total_risk_score,
        "risk_level": risk_level,
        "max_delta_T_C": max_delta_T,
        "time_max_dT_s": time_of_max_dT,
        "grossmann_H": grossmann_H,
        "surface_core_M_diff": float(phase_gradient * 100.0)
    }


AISI_TOLERANCE_BANDS = {
    "AISI 4140": {
        "min": {'C': 0.38, 'Mn': 0.75, 'Si': 0.15, 'Cr': 0.80, 'Ni': 0.00, 'Mo': 0.15},
        "nom": {'C': 0.40, 'Mn': 0.85, 'Si': 0.25, 'Cr': 1.00, 'Ni': 0.15, 'Mo': 0.20},
        "max": {'C': 0.43, 'Mn': 1.00, 'Si': 0.35, 'Cr': 1.10, 'Ni': 0.25, 'Mo': 0.25},
    },
    "AISI 4340": {
        "min": {'C': 0.38, 'Mn': 0.60, 'Si': 0.15, 'Cr': 0.70, 'Ni': 1.65, 'Mo': 0.20},
        "nom": {'C': 0.40, 'Mn': 0.70, 'Si': 0.25, 'Cr': 0.80, 'Ni': 1.80, 'Mo': 0.25},
        "max": {'C': 0.43, 'Mn': 0.80, 'Si': 0.35, 'Cr': 0.90, 'Ni': 2.00, 'Mo': 0.30},
    },
    "AISI 1045": {
        "min": {'C': 0.43, 'Mn': 0.60, 'Si': 0.15, 'Cr': 0.00, 'Ni': 0.00, 'Mo': 0.00},
        "nom": {'C': 0.45, 'Mn': 0.75, 'Si': 0.22, 'Cr': 0.05, 'Ni': 0.05, 'Mo': 0.01},
        "max": {'C': 0.50, 'Mn': 0.90, 'Si': 0.30, 'Cr': 0.15, 'Ni': 0.15, 'Mo': 0.05},
    }
}


def compute_chemistry_hardenability_band(grade_name, radius_m=0.025, medium="oil", T_aust_C=850.0, soak_min=30.0):
    band_comps = AISI_TOLERANCE_BANDS[grade_name]
    results = {}

    for bound in ["min", "nom", "max"]:
        comp = band_comps[bound]
        d_g, g_num = calculate_pags(T_aust_C, soak_min)
        crit = calculate_critical_temps(comp, d_g)
        t_arr, r_arr, T_hist = solve_1d_thermal_engine(
            radius_m=radius_m, T_initial=T_aust_C, medium=medium, Ms=crit["Ms"], total_time=45.0, n_nodes=21
        )
        phases = simulate_phase_transformations(t_arr, T_hist, comp, T_aust_C=T_aust_C, soak_time_min=soak_min)
        hrc = predict_radial_hardness(t_arr, T_hist, phases, comp)
        DI_in, _ = calculate_ideal_diameter_DI(comp, g_num)
        results[bound] = {"r_mm": r_arr * 1000.0, "HRC": hrc, "DI_inch": DI_in, "Ms": crit["Ms"]}

    return results


def generate_compliance_report(grade, dia_mm, medium, T_aust, soak_min, T_temp, t_temp, hrc_aq, hrc_temp, risk_data, DI_in):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mid_idx = len(hrc_aq) // 2

    lines = [
        "========================================================================",
        "QUENCHIQ INDUSTRIAL TMM SIMULATION - AUDIT COMPLIANCE PACKAGE",
        "Standard Alignment: AIAG CQI-9 (Heat Treat System) / SAE AMS 2759",
        f"Generated Timestamp: {timestamp}",
        "========================================================================",
        "",
        "1. MATERIAL & GEOMETRY SPECIFICATION",
        f"   - Alloy Grade          : {grade}",
        f"   - Section Diameter     : {dia_mm:.1f} mm (Radius: {dia_mm/2.0:.1f} mm)",
        f"   - Ideal Diameter (DI)  : {DI_in:.2f} inches (ASTM A255)",
        "",
        "2. THERMAL CYCLE PARAMETERS",
        f"   - Austenitizing Temp   : {T_aust:.1f} C | Soak Time: {soak_min:.0f} min",
        f"   - Quench Medium        : {medium.upper()} (Grossmann H = {risk_data['grossmann_H']:.2f})",
        f"   - Tempering Cycle      : {T_temp:.1f} C for {t_temp:.1f} hrs",
        "",
        "3. RADIAL HARDNESS PROFILE (AS-QUENCHED vs. TEMPERED)",
        f"   - Surface Hardness     : {hrc_aq[-1]:.1f} HRC (AQ) --> {hrc_temp[-1]:.1f} HRC (Tempered)",
        f"   - Mid-Radius Hardness  : {hrc_aq[mid_idx]:.1f} HRC (AQ) --> {hrc_temp[mid_idx]:.1f} HRC (Tempered)",
        f"   - Core Hardness        : {hrc_aq[0]:.1f} HRC (AQ) --> {hrc_temp[0]:.1f} HRC (Tempered)",
        "",
        "4. DISTORTION & QUENCH CRACK SUSCEPTIBILITY AUDIT",
        f"   - Max Thermal Gradient : {risk_data['max_delta_T_C']:.1f} C (at t = {risk_data['time_max_dT_s']:.2f} s)",
        f"   - Crack Risk Index     : {risk_data['crack_risk_score']:.1f} / 100",
        f"   - Audit Assessment     : {risk_data['risk_level']}",
        "========================================================================"
    ]
    return "\n".join(lines)

