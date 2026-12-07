import numpy as np
from thermal_solver_1d import solve_1d_thermal_engine


def calculate_pags(T_aust_C, soak_time_min, d0_um=15.0):
    T_K = T_aust_C + 273.15
    t_sec = soak_time_min * 60.0
    R = 8.314

    m = 2.5
    A = 1.5e14
    Q_act = 285000.0

    d_gamma = (d0_um**m + A * t_sec * np.exp(-Q_act / (R * T_K))) ** (1.0 / m)
    d_mm = d_gamma / 1000.0
    astm_G = -2.0 * np.log2(d_mm / 0.3535)
    return float(d_gamma), float(astm_G)


def calculate_critical_temps(comp, d_gamma_um=20.0):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    Ae3 = 910.0 - 203.0 * np.sqrt(C) - 15.2 * Ni + 44.7 * Si + 31.5 * Mo - 30.0 * Mn - 11.0 * Cr
    Ae1 = 723.0 - 10.7 * Mn - 16.9 * Ni + 29.1 * Si + 16.9 * Cr
    Bs = 830.0 - 270.0 * C - 90.0 * Mn - 37.0 * Ni - 70.0 * Cr - 83.0 * Mo

    grain_effect = 12.0 * (1.0 - np.exp(-0.04 * (d_gamma_um - 15.0)))
    Ms = (
        545.0
        - 423.0 * C
        - 30.4 * Mn
        - 7.5 * Si
        - 12.1 * Cr
        - 17.7 * Ni
        - 7.5 * Mo
        + grain_effect
    )
    return {"Ae3": float(Ae3), "Ae1": float(Ae1), "Bs": float(Bs), "Ms": float(Ms)}


def jmak_incubation_and_rate(T, phase, comp, d_gamma_um, temps):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    alloy_factor = np.exp(1.8 * C + 0.9 * Mn + 1.1 * Cr + 0.4 * Ni + 1.6 * Mo)
    grain_factor = (d_gamma_um / 20.0) ** 0.35
    retardation = alloy_factor * grain_factor

    if phase == "ferrite_pearlite":
        Ae3 = temps["Ae3"]
        Bs = temps["Bs"]
        if T >= Ae3 or T <= Bs:
            return np.inf, 0.0, 1.5

        T_nose = 620.0
        undercooling = max(Ae3 - T, 1.0)
        tau_inc = 0.08 * retardation * np.exp(((T - T_nose) ** 2) / (2.0 * (55.0 ** 2))) * (150.0 / undercooling)
        n = 1.5
        t_50 = 3.5 * tau_inc
        b = np.log(2.0) / (t_50 ** n)
        return tau_inc, b, n

    elif phase == "bainite":
        Bs = temps["Bs"]
        Ms = temps["Ms"]
        if T >= Bs or T <= Ms:
            return np.inf, 0.0, 2.0

        T_nose = 0.5 * (Bs + Ms) + 20.0
        undercooling = max(Bs - T, 1.0)
        tau_inc = 0.12 * retardation * np.exp(((T - T_nose) ** 2) / (2.0 * (45.0 ** 2))) * (100.0 / undercooling)
        n = 2.0
        t_50 = 3.0 * tau_inc
        b = np.log(2.0) / (t_50 ** n)
        return tau_inc, b, n

    return np.inf, 0.0, 1.0


def simulate_phase_transformations(time_arr, T_history, comp, T_aust_C=850.0, soak_time_min=30.0):
    n_steps, n_nodes = T_history.shape
    dt = time_arr[1] - time_arr[0]

    d_gamma, astm_G = calculate_pags(T_aust_C, soak_time_min)
    temps = calculate_critical_temps(comp, d_gamma)
    Ms = temps["Ms"]

    X_fp = np.zeros(n_nodes)
    X_bainite = np.zeros(n_nodes)
    X_martensite = np.zeros(n_nodes)
    X_retained = np.zeros(n_nodes)

    alpha_m = 0.011

    for node in range(n_nodes):
        T_curve = T_history[:, node]
        scheil_fp = 0.0
        scheil_b = 0.0
        x_fp = 0.0
        x_b = 0.0
        x_m = 0.0
        T_min_reached = T_aust_C

        for step in range(1, n_steps):
            T_curr = T_curve[step]
            T_prev = T_curve[step - 1]
            T_avg = 0.5 * (T_curr + T_prev)

            if T_curr < T_min_reached:
                T_min_reached = T_curr

            x_aust_rem = max(0.0, 1.0 - (x_fp + x_b + x_m))
            if x_aust_rem <= 1e-5:
                break

            if temps["Bs"] < T_avg < temps["Ae3"]:
                tau_inc, b, n = jmak_incubation_and_rate(T_avg, "ferrite_pearlite", comp, d_gamma, temps)
                if scheil_fp < 1.0:
                    scheil_fp += dt / tau_inc
                else:
                    x_norm = min(x_fp / max(x_fp + x_aust_rem, 1e-6), 0.999)
                    t_star = (-np.log(1.0 - x_norm) / b) ** (1.0 / n) if x_norm > 0 else 0.0
                    x_new_norm = 1.0 - np.exp(-b * ((t_star + dt) ** n))
                    dx = max(0.0, (x_new_norm - x_norm) * (x_fp + x_aust_rem))
                    x_fp += min(dx, x_aust_rem)

            x_aust_rem = max(0.0, 1.0 - (x_fp + x_b + x_m))
            if Ms < T_avg <= temps["Bs"] and x_aust_rem > 1e-5:
                tau_inc, b, n = jmak_incubation_and_rate(T_avg, "bainite", comp, d_gamma, temps)
                if scheil_b < 1.0:
                    scheil_b += dt / tau_inc
                else:
                    x_norm = min(x_b / max(x_b + x_aust_rem, 1e-6), 0.999)
                    t_star = (-np.log(1.0 - x_norm) / b) ** (1.0 / n) if x_norm > 0 else 0.0
                    x_new_norm = 1.0 - np.exp(-b * ((t_star + dt) ** n))
                    dx = max(0.0, (x_new_norm - x_norm) * (x_b + x_aust_rem))
                    x_b += min(dx, x_aust_rem)

            x_aust_before_m = max(0.0, 1.0 - (x_fp + x_b))
            if T_curr < Ms and x_aust_before_m > 1e-5:
                km_fraction = 1.0 - np.exp(-alpha_m * (Ms - T_min_reached))
                x_m = x_aust_before_m * km_fraction

        X_fp[node] = x_fp
        X_bainite[node] = x_b
        X_martensite[node] = x_m
        X_retained[node] = max(0.0, 1.0 - (x_fp + x_b + x_m))

    return {
        "PAGS_um": d_gamma,
        "ASTM_G": astm_G,
        "critical_temps": temps,
        "X_fp": X_fp,
        "X_bainite": X_bainite,
        "X_martensite": X_martensite,
        "X_retained": X_retained
    }


def predict_radial_hardness(time_arr, T_history, phase_results, comp):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    n_nodes = T_history.shape[1]
    HRC_profile = np.zeros(n_nodes)

    for node in range(n_nodes):
        T_col = T_history[:, node]
        idx_700 = np.argmin(np.abs(T_col - 700.0))
        if 0 < idx_700 < len(time_arr) - 1:
            dT = T_col[idx_700 - 1] - T_col[idx_700 + 1]
            dt = time_arr[idx_700 + 1] - time_arr[idx_700 - 1]
            Vr = max((dT / dt) * 3600.0, 1.0)
        else:
            Vr = 3600.0

        log_Vr = np.log10(Vr)

        HV_m = 127 + 949*C + 27*Si + 11*Mn + 8*Ni + 16*Cr + 21*log_Vr
        HV_b = -323 + 185*C + 330*Si + 153*Mn + 65*Ni + 144*Cr + 191*Mo + log_Vr*(89 + 53*C - 55*Si - 22*Mn - 10*Ni - 20*Cr - 33*Mo)
        HV_fp = 42 + 223*C + 53*Si + 30*Mn + 12.6*Ni + 7*Cr + 19*Mo + log_Vr*(10 - 19*Si + 4*Ni + 8*Cr)
        HV_ra = 250.0

        HV_total = (
            phase_results["X_martensite"][node] * HV_m
            + phase_results["X_bainite"][node] * HV_b
            + phase_results["X_fp"][node] * HV_fp
            + phase_results["X_retained"][node] * HV_ra
        )

        if HV_total < 200:
            HRC = 20.0
        else:
            HRC = -68.0 + 47.0 * np.log10(HV_total) + 0.015 * HV_total
            HRC = np.clip(HRC, 20.0, 67.0)

        HRC_profile[node] = HRC

    return HRC_profile

