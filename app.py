from flask import Flask, render_template, request, jsonify
import numpy as np

from thermal_solver_1d import solve_1d_thermal_engine
from metallurgy_solver_1d import (
    calculate_pags,
    calculate_critical_temps,
    simulate_phase_transformations,
    predict_radial_hardness,
)
from jominy_calibration import calculate_ideal_diameter_DI, predict_jominy_curve
from industrial_features import (
    AISI_TOLERANCE_BANDS,
    calculate_tempered_hardness,
    assess_quench_crack_risk,
    compute_chemistry_hardenability_band,
    generate_compliance_report,
)

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/simulate", methods=["POST"])
def simulate():
    data = request.json
    grade = data.get("grade", "AISI 4140")
    dia_mm = float(data.get("dia_mm", 50.0))
    T_aust = float(data.get("T_aust", 850.0))
    soak_min = float(data.get("soak_min", 30.0))
    medium = data.get("medium", "oil")
    agitation = float(data.get("agitation", 1.0))
    T_fluid = float(data.get("T_fluid", 30.0))
    apply_temper = bool(data.get("apply_temper", True))
    T_temper = float(data.get("T_temper", 520.0))
    t_temper = float(data.get("t_temper", 2.0))

    comp = AISI_TOLERANCE_BANDS[grade]["nom"].copy()
    radius_m = (dia_mm / 2.0) / 1000.0
    sim_time = max(30.0, dia_mm * 1.2)

    d_gamma, astm_G = calculate_pags(T_aust, soak_min)
    crit = calculate_critical_temps(comp, d_gamma)
    DI_inch, DI_mm = calculate_ideal_diameter_DI(comp, astm_G)

    t_arr, r_arr, T_hist = solve_1d_thermal_engine(
        radius_m=radius_m, T_initial=T_aust, T_fluid=T_fluid,
        medium=medium, agitation=agitation, Ms=crit["Ms"],
        total_time=sim_time, dt=0.05, n_nodes=25
    )
    r_mm = (r_arr * 1000.0).tolist()

    phases = simulate_phase_transformations(t_arr, T_hist, comp, T_aust_C=T_aust, soak_time_min=soak_min)
    hrc_aq = predict_radial_hardness(t_arr, T_hist, phases, comp)

    if apply_temper:
        hrc_final, _ = calculate_tempered_hardness(hrc_aq, phases, comp, T_temper_C=T_temper, time_hours=t_temper)
    else:
        hrc_final = hrc_aq.copy()

    risk_data = assess_quench_crack_risk(t_arr, T_hist, phases, comp, medium=medium, agitation=agitation)
    jominy_data = predict_jominy_curve(comp, T_aust_C=T_aust, soak_time_min=soak_min)
    band = compute_chemistry_hardenability_band(grade, radius_m=radius_m, medium=medium, T_aust_C=T_aust, soak_min=soak_min)

    report_str = generate_compliance_report(
        grade, dia_mm, medium, T_aust, soak_min,
        T_temper if apply_temper else 25.0,
        t_temper if apply_temper else 0.0,
        hrc_aq, hrc_final, risk_data, DI_inch
    )

    mid_idx = len(r_arr) // 2
    return jsonify({
        "kpis": {
            "surf_hrc": round(float(hrc_final[-1]), 1),
            "core_hrc": round(float(hrc_final[0]), 1),
            "di_inch": round(DI_inch, 2),
            "ms_c": round(crit["Ms"], 0),
            "pags_um": round(d_gamma, 1),
            "risk_score": round(risk_data["crack_risk_score"], 0),
            "risk_level": risk_data["risk_level"],
            "max_dt": round(risk_data["max_delta_T_C"], 0)
        },
        "cooling": {
            "time": t_arr[::4].tolist(),
            "surface": T_hist[::4, -1].tolist(),
            "mid": T_hist[::4, mid_idx].tolist(),
            "core": T_hist[::4, 0].tolist(),
            "ms": crit["Ms"]
        },
        "hardness": {
            "r_mm": r_mm,
            "aq": hrc_aq.tolist(),
            "tempered": hrc_final.tolist(),
            "band_min": band["min"]["HRC"].tolist(),
            "band_max": band["max"]["HRC"].tolist(),
            "band_r": band["min"]["r_mm"].tolist()
        },
        "phases": {
            "r_mm": r_mm,
            "martensite": (phases["X_martensite"] * 100).tolist(),
            "bainite": (phases["X_bainite"] * 100).tolist(),
            "fp": (phases["X_fp"] * 100).tolist()
        },
        "jominy": {
            "j_pos": jominy_data["j_sixteenths"].tolist(),
            "hrc": jominy_data["HRC"].tolist()
        },
        "report": report_str
    })

if __name__ == "__main__":
    app.run(debug=True)

