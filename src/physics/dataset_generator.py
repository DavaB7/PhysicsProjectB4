from dataclasses import dataclass
import numpy as np
from scipy.signal import dlsim

from src.physics.quarter_car import (
    QuarterCarParams,
    build_ode_rhs,
    compute_body_acceleration,
    check_tire_contact,
)
from src.physics.road_generator import DefectSpec, build_road_profile
from src.numerics.integrators import rk4_integrate
from src.classical.tikhonov_solver import build_state_space_matrices


@dataclass
class DiscreteRK4System:
    Phi: np.ndarray
    Gamma0: np.ndarray
    Gamma1: np.ndarray
    Cc: np.ndarray
    dt: float


def build_discrete_rk4_system(params: QuarterCarParams, dt: float) -> DiscreteRK4System:
    """Точные дискретные матрицы шага RK4 для быстрой генерации 10 000 проездов."""
    Ac, Bc, Cc = build_state_space_matrices(params)
    I4 = np.eye(4, dtype=np.float64)
    h = dt

    A2 = Ac @ Ac
    A3 = A2 @ Ac
    A4 = A3 @ Ac
    Phi = I4 + h * Ac + (h**2 / 2.0) * A2 + (h**3 / 6.0) * A3 + (h**4 / 24.0) * A4

    g1_z0 = Bc
    g2_z0 = 0.5 * h * (Ac @ g1_z0) + 0.5 * Bc
    g3_z0 = 0.5 * h * (Ac @ g2_z0) + 0.5 * Bc
    g4_z0 = h * (Ac @ g3_z0)
    Gamma0 = (h / 6.0) * (g1_z0 + 2.0 * g2_z0 + 2.0 * g3_z0 + g4_z0)

    g1_z1 = np.zeros(4, dtype=np.float64)
    g2_z1 = 0.5 * Bc
    g3_z1 = 0.5 * h * (Ac @ g2_z1) + 0.5 * Bc
    g4_z1 = h * (Ac @ g3_z1) + Bc
    Gamma1 = (h / 6.0) * (g1_z1 + 2.0 * g2_z1 + 2.0 * g3_z1 + g4_z1)

    return DiscreteRK4System(Phi=Phi, Gamma0=Gamma0, Gamma1=Gamma1, Cc=Cc, dt=dt)


def simulate_fast_rk4(
    sys: DiscreteRK4System,
    zr_t: np.ndarray,
    y0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Одиночная симуляция траектории на сетке dt с точностью RK4."""
    n = len(zr_t)
    u = np.zeros((n, 4), dtype=np.float64)
    u[:-1] = np.outer(zr_t[:-1], sys.Gamma0) + np.outer(zr_t[1:], sys.Gamma1)

    _, _, states = dlsim(
        (sys.Phi, np.eye(4), np.eye(4), np.zeros((4, 4)), sys.dt),
        u,
        x0=y0,
    )
    acc_s = states @ sys.Cc
    return acc_s, states


def simulate_fast_rk4_batch(
    sys: DiscreteRK4System,
    zr_batch: np.ndarray,
    y0_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Векторизованная батч-симуляция B траекторий длины T с точностью RK4."""
    b_size, n_steps = zr_batch.shape
    u = (
        zr_batch[:, :-1, None] * sys.Gamma0[None, None, :]
        + zr_batch[:, 1:, None] * sys.Gamma1[None, None, :]
    )

    states = np.empty((b_size, n_steps, 4), dtype=np.float64)
    states[:, 0, :] = y0_batch
    Phi_T = sys.Phi.T

    for k in range(n_steps - 1):
        states[:, k + 1, :] = states[:, k, :] @ Phi_T + u[:, k, :]

    acc_s = states @ sys.Cc
    return acc_s, states


def simulate_nonlinear_damper_rk4_batch(
    params: QuarterCarParams,
    dt: float,
    zr_batch: np.ndarray,
    y0_batch: np.ndarray,
    v_knee: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Векторизованный RK4 для B траекторий с нелинейным (дегрессивным) амортизатором:
    F_damper = c_s * v_knee * arcsinh((v_s - v_u) / v_knee).
    """
    b_size, n_steps = zr_batch.shape
    inv_ms = 1.0 / params.m_s
    inv_mu = 1.0 / params.m_u
    ks, cs, kt = params.k_s, params.c_s, params.k_t

    def rhs_batch(y: np.ndarray, zr: np.ndarray) -> np.ndarray:
        zs, vs, zu, vu = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
        dv = vs - vu
        f_damper = cs * v_knee * np.arcsinh(dv / v_knee)
        f_susp = ks * (zs - zu) + f_damper
        f_tire = kt * (zu - zr)
        out = np.empty_like(y)
        out[:, 0] = vs
        out[:, 1] = -f_susp * inv_ms
        out[:, 2] = vu
        out[:, 3] = (f_susp - f_tire) * inv_mu
        return out

    states = np.empty((b_size, n_steps, 4), dtype=np.float64)
    states[:, 0, :] = y0_batch
    h = dt

    for k in range(n_steps - 1):
        yk = states[:, k, :]
        z0 = zr_batch[:, k]
        z1 = zr_batch[:, k + 1]
        z_mid = 0.5 * (z0 + z1)

        k1 = rhs_batch(yk, z0)
        k2 = rhs_batch(yk + 0.5 * h * k1, z_mid)
        k3 = rhs_batch(yk + 0.5 * h * k2, z_mid)
        k4 = rhs_batch(yk + h * k3, z1)
        states[:, k + 1, :] = yk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    dv_arr = states[:, :, 1] - states[:, :, 3]
    f_damper_arr = cs * v_knee * np.arcsinh(dv_arr / v_knee)
    acc_s = (-ks * (states[:, :, 0] - states[:, :, 2]) - f_damper_arr) * inv_ms
    return acc_s, states


def verify_fast_simulator(params: QuarterCarParams, n_checks: int = 30) -> None:
    """Сверка быстрого дискретного решателя с пошаговым rk4_integrate на 30 примерах."""
    rng = np.random.default_rng(101)
    dt = 0.01
    n_samples = 500
    t_grid = np.arange(n_samples) * dt
    sys = build_discrete_rk4_system(params, dt)

    zr_batch = rng.normal(0.0, 0.01, size=(n_checks, n_samples))
    y0_batch = rng.normal(0.0, 0.01, size=(n_checks, 4))
    acc_batch, _ = simulate_fast_rk4_batch(sys, zr_batch, y0_batch)

    max_err = 0.0
    for i in range(n_checks):
        zr = zr_batch[i]
        rhs = build_ode_rhs(params, lambda t, zr=zr: float(np.interp(t, t_grid, zr)))
        traj_ref = rk4_integrate(rhs, y0_batch[i], t_grid)
        acc_ref = compute_body_acceleration(params, traj_ref)
        max_err = max(max_err, float(np.max(np.abs(acc_ref - acc_batch[i]))))

    print(f"[Сверка генератора] Макс. расхождение на {n_checks} прогонах vs RK4: {max_err:.2e}")
    assert max_err < 1e-12


def generate_dataset_split(
    n_accepted: int,
    params: QuarterCarParams,
    speed_kmh_range: tuple[float, float] = (30.0, 60.0),
    pothole_kind: str = "pothole_cos",
    include_potholes: bool = True,
    nonlinear_damper: bool = False,
    seed: int = 42,
    length_m: float = 200.0,
    n_spatial: int = 1000,
    fs: float = 100.0,
    batch_size: int = 512,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    """
    Батч-генерация независимых дорог и проездов с проверкой контакта N(t) >= 0.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs
    x_spatial = np.linspace(0.0, length_m, n_spatial, endpoint=False)
    x_dense = np.linspace(0.0, length_m, 2000, endpoint=False)
    base_sys = build_discrete_rk4_system(params, dt)

    X_acc = np.zeros((n_accepted, n_spatial), dtype=np.float32)
    X_speed = np.zeros(n_accepted, dtype=np.float32)
    Y_zr = np.zeros((n_accepted, n_spatial), dtype=np.float32)
    Y_has_deep = np.zeros(n_accepted, dtype=np.float32)
    Y_mask = np.zeros((n_accepted, n_spatial), dtype=np.float32)
    Y_center = np.zeros(n_accepted, dtype=np.float32)

    stats = {
        "speed_bins": {"30-40": [0, 0], "40-50": [0, 0], "50-60": [0, 0], "60+": [0, 0]},
        "depth_bins": {"no_pothole": [0, 0], "1.5-3cm": [0, 0], "3-5.5cm": [0, 0], "5.5-8cm": [0, 0]},
    }

    accepted = 0
    while accepted < n_accepted:
        cur_b = min(batch_size, max(64, int((n_accepted - accepted) * 1.4)))
        meta = []
        max_n_time = 0

        for _ in range(cur_b):
            speed_kmh = float(rng.uniform(*speed_kmh_range))
            speed_mps = speed_kmh / 3.6
            road_class = str(rng.choice(["A", "B", "C"], p=[0.35, 0.45, 0.20]))

            defects: list[DefectSpec] = []
            max_depth = 0.0
            deepest_center = 0.0

            if include_potholes:
                n_def = int(rng.choice([0, 1, 2], p=[0.25, 0.55, 0.20]))
                used_centers: list[float] = []
                for _ in range(n_def):
                    center = float(rng.uniform(15.0, length_m - 15.0))
                    if any(abs(center - c) < 12.0 for c in used_centers):
                        continue
                    used_centers.append(center)
                    depth = float(rng.uniform(0.015, 0.08))
                    ramp = float(rng.uniform(0.35, 0.90))
                    flat = float(rng.uniform(0.0, 0.80))
                    defects.append(
                        DefectSpec(
                            kind=pothole_kind,  # type: ignore[arg-type]
                            center_x=center,
                            depth=depth,
                            ramp_len=ramp,
                            flat_len=flat,
                        )
                    )
                    if depth > max_depth:
                        max_depth = depth
                        deepest_center = center

            s_key = (
                "30-40" if speed_kmh < 40 else
                "40-50" if speed_kmh < 50 else
                "50-60" if speed_kmh <= 60 else "60+"
            )
            d_key = (
                "no_pothole" if max_depth == 0.0 else
                "1.5-3cm" if max_depth <= 0.03 else
                "3-5.5cm" if max_depth <= 0.055 else "5.5-8cm"
            )
            stats["speed_bins"][s_key][0] += 1
            stats["depth_bins"][d_key][0] += 1

            _, zr_space = build_road_profile(
                length_m=length_m,
                n_points=2000,
                road_class=road_class,
                defects=defects,
                rng=rng,
                use_custom_idft=False,
            )
            zr_space -= np.mean(zr_space)

            n_time = int(np.floor((length_m / speed_mps) * fs))
            x_of_t = speed_mps * (np.arange(n_time) * dt)
            zr_t = np.interp(x_of_t, x_dense, zr_space)
            max_n_time = max(max_n_time, n_time)

            meta.append((speed_mps, defects, deepest_center, s_key, d_key, zr_space, x_of_t, zr_t))

        zr_batch = np.zeros((cur_b, max_n_time), dtype=np.float64)
        for i, item in enumerate(meta):
            zt = item[7]
            zr_batch[i, : len(zt)] = zt
            zr_batch[i, len(zt) :] = zt[-1]

        y0_batch = np.column_stack(
            [
                rng.normal(0.0, 0.005, size=cur_b),
                rng.normal(0.0, 0.02, size=cur_b),
                rng.normal(0.0, 0.002, size=cur_b),
                rng.normal(0.0, 0.02, size=cur_b),
            ]
        )

        if nonlinear_damper:
            acc_batch, states_batch = simulate_nonlinear_damper_rk4_batch(params, dt, zr_batch, y0_batch)
        else:
            acc_batch, states_batch = simulate_fast_rk4_batch(base_sys, zr_batch, y0_batch)

        for i, (speed_mps, defects, deepest_center, s_key, d_key, zr_space, x_of_t, zr_t) in enumerate(meta):
            n_time = len(zr_t)
            st = states_batch[i, :n_time]
            ac = acc_batch[i, :n_time]

            is_valid, _ = check_tire_contact(params, st, zr_t)
            if not is_valid:
                stats["speed_bins"][s_key][1] += 1
                stats["depth_bins"][d_key][1] += 1
                continue

            noise_std = float(rng.uniform(0.01, 0.10))
            acc_noisy = ac + rng.normal(0.0, noise_std, size=n_time)

            acc_spatial = np.interp(x_spatial, x_of_t, acc_noisy)
            zr_target = np.interp(x_spatial, x_dense, zr_space)

            mask = np.zeros(n_spatial, dtype=np.float32)
            has_deep = 0.0
            for d in defects:
                if d.depth > 0.03:
                    has_deep = 1.0
                    half_w = 0.5 * d.flat_len + d.ramp_len
                    mask[np.abs(x_spatial - d.center_x) <= half_w] = 1.0

            X_acc[accepted] = acc_spatial.astype(np.float32)
            X_speed[accepted] = np.float32(speed_mps)
            Y_zr[accepted] = zr_target.astype(np.float32)
            Y_has_deep[accepted] = np.float32(has_deep)
            Y_mask[accepted] = mask
            Y_center[accepted] = np.float32(deepest_center / length_m if has_deep > 0.5 else 0.0)
            accepted += 1

            if accepted >= n_accepted:
                break

    data = {
        "acc": X_acc,
        "speed": X_speed,
        "zr": Y_zr,
        "has_deep": Y_has_deep,
        "mask": Y_mask,
        "center_norm": Y_center,
    }
    return data, stats