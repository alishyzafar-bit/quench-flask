import numpy as np
from metallurgy_solver_1d import calculate_pags, calculate_critical_temps


def calculate_ideal_diameter_DI(comp, astm_G=7.0):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    D_base = 0.54 * np.sqrt(C) * (1.0 - 0.05 * (astm_G - 7.0))

    f_Mn = 1.0 + 3.333 * Mn if Mn <= 1.2 else 1.0 + 3.333 * 1.2 + 5.1 * (Mn - 1.2)
    f_Si = 1.0 + 0.70 * Si
    f_Cr = 1.0 + 2.16 * Cr
    f_Ni = 1.0 + 0.363 * Ni
    f_Mo = 1.0 + 3.00 * Mo

    DI_inch = D_base * f_Mn * f_Si * f_Cr * f_Ni * f_Mo
    DI_mm = DI_inch * 25.4
    return float(DI_inch), float(DI_mm)


def get_jominy_cooling_rates_700C(j_sixteenths):
    j_ref = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32])
    cr_ref = np.array([310.0, 170.0, 105.0, 68.0, 48.0, 35.0, 22.0, 15.5, 11.5, 7.2, 5.1, 3.9, 2.6])
    return np.interp(j_sixteenths, j_ref, cr_ref)


def predict_jominy_curve(comp, T_aust_C=850.0, soak_time_min=30.0, calibration_gain=1.0):
    C = comp.get('C', 0.40)
    d_gamma, astm_G = calculate_pags(T_aust_C, soak_time_min)
    DI_inch, DI_mm = calculate_ideal_diameter_DI(comp, astm_G)

    j_positions = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32], dtype=float)
    j_mm = j_positions * 1.5875

    IH = 35.0 + 62.0 * np.sqrt(C) - 18.0 * (C ** 2)
    IH = np.clip(IH, 35.0, 66.0)

    hrc_predicted = np.zeros_like(j_positions)
    lambda_j = (2.8 * (DI_inch ** 1.35)) * calibration_gain

    for idx, j in enumerate(j_positions):
        if j <= 1.0:
            hrc_predicted[idx] = IH
        else:
            drop_ratio = 1.0 / (1.0 + ((j - 1.0) / max(lambda_j, 0.5)) ** 1.65)
            min_hrc = 18.0 + 25.0 * C + 4.0 * comp.get('Cr', 0.0) + 3.0 * comp.get('Mn', 0.0)
            hrc_predicted[idx] = min_hrc + (IH - min_hrc) * drop_ratio

    return {
        "j_sixteenths": j_positions,
        "j_mm": j_mm,
        "HRC": hrc_predicted,
        "DI_inch": DI_inch,
        "DI_mm": DI_mm,
        "IH_HRC": IH
    }

