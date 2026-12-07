import numpy as np

def tdma_solver(a, b, c, d):
    n = len(d)
    c_prime = np.zeros(n - 1)
    d_prime = np.zeros(n)
    x = np.zeros(n)

    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]

    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * c_prime[i - 1]
        c_prime[i] = c[i] / denom
        d_prime[i] = (d[i] - a[i - 1] * d_prime[i - 1]) / denom

    d_prime[n - 1] = (d[n - 1] - a[n - 2] * d_prime[n - 2]) / (b[n - 1] - a[n - 2] * c_prime[n - 2])

    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]

    return x

def get_steel_k(T):
    T_arr = np.array([20, 200, 400, 600, 750, 800, 900])
    k_arr = np.array([42.6, 42.2, 37.7, 33.1, 28.5, 26.0, 27.2])
    return np.interp(T, T_arr, k_arr)

def get_steel_cp(T):
    T_arr = np.array([20, 200, 400, 600, 700, 750, 800, 900])
    cp_arr = np.array([473, 519, 586, 712, 850, 1150, 620, 640])
    return np.interp(T, T_arr, cp_arr)

def get_quenchant_h(T_surf, medium="oil", agitation=1.0):
    if medium.lower() == "water":
        T_points = np.array([20, 100, 250, 450, 650, 850])
        h_points = np.array([1200, 3500, 9500, 11000, 2500, 600])
    elif medium.lower() == "polymer":
        T_points = np.array([20, 100, 250, 400, 580, 850])
        h_points = np.array([800, 2000, 5500, 6500, 1200, 400])
    else:
        T_points = np.array([20, 150, 300, 480, 620, 850])
        h_points = np.array([450, 1100, 3200, 3800, 650, 300])

    h_val = np.interp(T_surf, T_points, h_points) * agitation
    return float(h_val)

def get_latent_heat_cp_boost(T, cooling_rate, Ms=350.0, Mf=150.0, Ar3=720.0, Ar1=650.0):
    cp_latent = np.zeros_like(T, dtype=float)
    dH_diffusional = 75000.0
    dH_martensite = 80000.0

    for i in range(len(T)):
        if abs(cooling_rate[i]) < 25.0 and (Ar1 <= T[i] <= Ar3):
            dT_range = max(Ar3 - Ar1, 1.0)
            cp_latent[i] = dH_diffusional / dT_range
        elif Mf <= T[i] <= Ms:
            dT_range = max(Ms - Mf, 1.0)
            cp_latent[i] = dH_martensite / dT_range

    return cp_latent

def solve_1d_thermal_engine(
    radius_m=0.025, T_initial=850.0, T_fluid=30.0, medium="oil",
    agitation=1.0, rho=7850.0, Ms=350.0, Mf=150.0,
    total_time=40.0, dt=0.05, n_nodes=51
):
    dr = radius_m / (n_nodes - 1)
    r = np.linspace(0, radius_m, n_nodes)
    n_steps = int(total_time / dt)
    time_array = np.linspace(0, total_time, n_steps + 1)

    T_history = np.zeros((n_steps + 1, n_nodes))
    T = np.full(n_nodes, T_initial, dtype=float)
    T_prev = T.copy()
    T_history[0, :] = T

    for step in range(1, n_steps + 1):
        cooling_rate = (T - T_prev) / dt
        k_nodes = get_steel_k(T)
        cp_base = get_steel_cp(T)
        cp_latent = get_latent_heat_cp_boost(T, cooling_rate, Ms=Ms, Mf=Mf)
        cp_eff = cp_base + cp_latent

        alpha_nodes = k_nodes / (rho * cp_eff)
        h_surf = get_quenchant_h(T[-1], medium=medium, agitation=agitation)

        a = np.zeros(n_nodes - 1)
        b = np.zeros(n_nodes)
        c = np.zeros(n_nodes - 1)
        d = np.zeros(n_nodes)

        Fo_0 = (alpha_nodes[0] * dt) / (dr ** 2)
        b[0] = 1.0 + 2.0 * Fo_0
        c[0] = -2.0 * Fo_0
        d[0] = (1.0 - 2.0 * Fo_0) * T[0] + 2.0 * Fo_0 * T[1]

        for i in range(1, n_nodes - 1):
            r_i = r[i]
            k_minus = 0.5 * (k_nodes[i - 1] + k_nodes[i])
            k_plus = 0.5 * (k_nodes[i] + k_nodes[i + 1])

            cap = rho * cp_eff[i] * (dr ** 2) / dt
            coeff_minus = 0.5 * (k_minus / cap) * (1.0 - dr / (2.0 * r_i))
            coeff_plus = 0.5 * (k_plus / cap) * (1.0 + dr / (2.0 * r_i))

            a[i - 1] = -coeff_minus
            b[i] = 1.0 + coeff_minus + coeff_plus
            c[i] = -coeff_plus

            d[i] = (
                coeff_minus * T[i - 1]
                + (1.0 - coeff_minus - coeff_plus) * T[i]
                + coeff_plus * T[i + 1]
            )

        k_surf = k_nodes[-1]
        Fo_surf = (alpha_nodes[-1] * dt) / (dr ** 2)
        Biot_grid = (h_surf * dr) / k_surf
        factor_surf = 1.0 + dr / (2.0 * radius_m)

        a[n_nodes - 2] = -Fo_surf
        b[n_nodes - 1] = 1.0 + Fo_surf * (1.0 + Biot_grid * factor_surf)

        d[n_nodes - 1] = (
            Fo_surf * T[n_nodes - 2]
            + (1.0 - Fo_surf * (1.0 + Biot_grid * factor_surf)) * T[n_nodes - 1]
            + 2.0 * Fo_surf * Biot_grid * factor_surf * T_fluid
        )

        T_prev = T.copy()
        T = tdma_solver(a, b, c, d)
        T_history[step, :] = T

    return time_array, r, T_history

