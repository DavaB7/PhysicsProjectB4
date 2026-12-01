import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.numerics.dft import dft, idft
from src.numerics.integrators import rk4_integrate
from src.numerics.linalg import cholesky_decompose, cholesky_solve
from src.physics.quarter_car import (
    QuarterCarParams,
    build_ode_rhs,
    compute_body_acceleration,
    analytical_frf_acceleration,
)
from src.physics.road_generator import DefectSpec, build_road_profile
from src.classical.tikhonov_solver import build_forward_operators, build_second_diff_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT_DIR / "figures"


def check_cholesky() -> None:
    rng = np.random.default_rng(7)
    n = 120
    B = rng.normal(0.0, 1.0, size=(n, n))
    A = B.T @ B + 5.0 * np.eye(n)
    b = rng.normal(0.0, 1.0, size=n)

    L = cholesky_decompose(A)
    x_custom = cholesky_solve(L, b)
    x_numpy = np.linalg.solve(A, b)

    err = float(np.max(np.abs(x_custom - x_numpy)))
    print(f"[1. Холецкий] Макс. ошибка vs np.linalg.solve: {err:.2e}")
    assert err < 1e-12


def solve_frequency_dft(
    acc: np.ndarray,
    params: QuarterCarParams,
    dt: float,
    reg_lambda: float = 2.0,
    zero_pad: bool = False,
) -> np.ndarray:
    """Частотное обращение через собственное ДПФ/ОДПФ с регуляризацией Тихонова."""
    if zero_pad:
        # Отражённое дополнение краёв убирает скачок при периодическом продолжении ДПФ
        sig = np.concatenate([acc, acc[::-1]])
    else:
        sig = acc.copy()

    m = len(sig)
    freqs = np.fft.fftfreq(m, d=dt)
    H_f = analytical_frf_acceleration(params, freqs)

    # Подавление низких частот и деления на ноль в s = 0
    omega = 2.0 * np.pi * freqs
    reg = reg_lambda * (1.0 + (omega / 15.0) ** 4) + 15.0 / (1.0 + (omega / 2.5) ** 4)
    A_f = dft(sig)
    Z_f = (np.conj(H_f) * A_f) / (np.abs(H_f) ** 2 + reg)
    zr_rec = idft(Z_f).real

    return zr_rec[: len(acc)]


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    params = QuarterCarParams()
    check_cholesky()

    # Параметры контрольного участка дороги: 200 м, V = 50 км/ч, fs = 100 Гц (N = 1440 точек)
    length_m = 200.0
    speed_kmh = 50.0
    speed_mps = speed_kmh / 3.6
    fs = 100.0
    dt = 1.0 / fs
    total_time = length_m / speed_mps
    n_pts = int(round(total_time * fs))
    t_grid = np.arange(n_pts) * dt
    x_grid = speed_mps * t_grid

    rng = np.random.default_rng(123)
    defects = [
        DefectSpec(kind="pothole_cos", center_x=95.0, depth=0.05, ramp_len=0.55, flat_len=0.40),
        DefectSpec(kind="pothole_cos", center_x=155.0, depth=0.04, ramp_len=0.50, flat_len=0.30),
    ]
    _, zr_true = build_road_profile(
        length_m=length_m,
        n_points=n_pts,
        road_class="B",
        defects=defects,
        rng=rng,
        use_custom_idft=False,
    )
    zr_true -= np.mean(zr_true)
    y0_true = np.array([0.004, -0.015, 0.002, 0.01], dtype=np.float64)

    # 2. Сверка матричного оператора H * zr + H0 * y0 с пошаговым RK4
    rhs = build_ode_rhs(params, lambda t: float(np.interp(t, t_grid, zr_true)))
    traj_rk4 = rk4_integrate(rhs, y0_true, t_grid)
    acc_rk4 = compute_body_acceleration(params, traj_rk4)

    H, H0 = build_forward_operators(params, n_pts, dt)
    acc_mat = H @ zr_true + H0 @ y0_true
    op_err = float(np.max(np.abs(acc_rk4 - acc_mat)))
    print(f"[2. Оператор H] Макс. расхождение матричного оператора и RK4: {op_err:.2e}")
    assert op_err < 1e-11

    # Подготовка матриц для регуляризации Тихонова во временной области
    D2 = build_second_diff_matrix(n_pts)
    DtD = D2.T @ D2
    I_n = np.eye(n_pts, dtype=np.float64)
    ones = np.ones((n_pts, 1), dtype=np.float64) / np.sqrt(n_pts)
    slope = np.linspace(-1.0, 1.0, n_pts, dtype=np.float64)[:, None]
    slope /= np.linalg.norm(slope)
    base_reg = 1e-3 * I_n + 10.0 * (ones @ ones.T) + 10.0 * (slope @ slope.T)

    M = np.hstack([H, H0])
    MtM = M.T @ M

    def solve_tikhonov_cholesky(acc_vec: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        A_mat = MtM.copy()
        A_mat[:n_pts, :n_pts] += alpha * DtD + base_reg
        A_mat[n_pts:, n_pts:] += 1e-2 * np.eye(4, dtype=np.float64)
        rhs_vec = M.T @ acc_vec
        L_chol = cholesky_decompose(A_mat)
        theta = cholesky_solve(L_chol, rhs_vec)
        return theta[:n_pts], theta[n_pts:]

    # 3. Предельный тест без шума (alpha -> 0)
    zr_noiseless, _ = solve_tikhonov_cholesky(acc_rk4, alpha=1e-8)
    rmse_noiseless = float(np.sqrt(np.mean((zr_noiseless - zr_true) ** 2)) * 100.0)
    print(f"[3. Предельный тест (без шума, alpha->0)] RMSE профиля: {rmse_noiseless:.3f} см")

    # 4. Зашумлённые измерения (sigma = 0.05 м/с^2) и выбор alpha по L-кривой
    acc_noisy = acc_rk4 + rng.normal(0.0, 0.05, size=n_pts)
    alphas = np.logspace(-2, 2, 30)
    res_norms, sem_norms = [], []

    for a in alphas:
        zr_a, y0_a = solve_tikhonov_cholesky(acc_noisy, float(a))
        res_norms.append(float(np.linalg.norm(H @ zr_a + H0 @ y0_a - acc_noisy)))
        sem_norms.append(float(np.linalg.norm(D2 @ zr_a)))

    res_arr = np.array(res_norms)
    sem_arr = np.array(sem_norms)
    lx, ly = np.log(res_arr), np.log(sem_arr)
    dx_l, dy_l = np.gradient(lx), np.gradient(ly)
    curvature = (dx_l * np.gradient(dy_l) - dy_l * np.gradient(dx_l)) / ((dx_l**2 + dy_l**2) ** 1.5 + 1e-30)
    best_idx = int(np.argmax(curvature[2:-2]) + 2)
    alpha_opt = float(alphas[best_idx])
    print(f"[4. L-кривая] Выбранный alpha = {alpha_opt:.3e}")

    # График 03: L-кривая
    plt.figure(figsize=(6.4, 4.8))
    plt.loglog(res_arr, sem_arr, "o-", markersize=5, lw=1.6)
    plt.loglog(
        res_arr[best_idx],
        sem_arr[best_idx],
        "ro",
        markersize=10,
        label=f"Угол L-кривой ($\\alpha = {alpha_opt:.2e}$)",
    )
    plt.xlabel("Норма невязки $\\|H z_r + H_0 y_0 - a\\|_2$")
    plt.ylabel("Полунорма гладкости $\\|D_2 z_r\\|_2$")
    plt.title("Выбор параметра регуляризации по L-кривой")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_l_curve.png", dpi=150)
    plt.close()

    # 5. Сравнение временного обращения Тихонова и частотного ДПФ
    zr_tikh, _ = solve_tikhonov_cholesky(acc_noisy, alpha=alpha_opt)
    zr_dft_nopad = solve_frequency_dft(acc_noisy, params, dt, reg_lambda=2.0, zero_pad=False)

    t0 = time.perf_counter()
    zr_dft_pad = solve_frequency_dft(acc_noisy, params, dt, reg_lambda=2.0, zero_pad=True)
    dft_ms = (time.perf_counter() - t0) * 1000.0

    rmse_tikh = float(np.sqrt(np.mean((zr_tikh - zr_true) ** 2)) * 100.0)
    rmse_nopad = float(np.sqrt(np.mean((zr_dft_nopad - zr_true) ** 2)) * 100.0)
    rmse_pad = float(np.sqrt(np.mean((zr_dft_pad - zr_true) ** 2)) * 100.0)

    print("[5. Сравнение (шум 0.05 м/с^2)]:")
    print(f"    Тихонов (временная область + нач. усл.): RMSE = {rmse_tikh:.3f} см")
    print(f"    ДПФ без zero-padding (циклическая):       RMSE = {rmse_nopad:.3f} см")
    print(f"    ДПФ с zero-padding:                      RMSE = {rmse_pad:.3f} см (время {dft_ms:.1f} мс)")

    # График 04: Сравнение восстановления профиля и крупный план ямы
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.8))
    axes[0].plot(x_grid, zr_true * 100.0, "k-", lw=1.6, label="Истинный профиль")
    axes[0].plot(x_grid, zr_tikh * 100.0, "b-", lw=1.2, alpha=0.85, label="Тихонов (временная область)")
    axes[0].plot(x_grid, zr_dft_nopad * 100.0, "r--", lw=1.0, alpha=0.85, label="ДПФ без zero-padding")
    axes[0].set_ylabel("Высота профиля, см")
    axes[0].set_title("Восстановление профиля дороги (200 м, V = 50 км/ч, шум 0.05 м/с²)")
    axes[0].grid(True, ls=":")
    axes[0].legend()

    zoom = (x_grid >= 88.0) & (x_grid <= 102.0)
    axes[1].plot(x_grid[zoom], zr_true[zoom] * 100.0, "k-", lw=1.8, label="Истинная яма (5 см)")
    axes[1].plot(x_grid[zoom], zr_tikh[zoom] * 100.0, "b-", lw=1.4, label="Тихонов (временная область)")
    axes[1].plot(x_grid[zoom], zr_dft_pad[zoom] * 100.0, "g--", lw=1.4, label="ДПФ с zero-padding")
    axes[1].set_xlabel("Координата вдоль дороги x, м")
    axes[1].set_ylabel("Высота профиля, см")
    axes[1].set_title("Крупный план ямы на 95 м")
    axes[1].grid(True, ls=":")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_classical_reconstruction.png", dpi=150)
    plt.close()
    print(f"Готово! Графики 03 и 04 сохранены в {FIGURES_DIR}.")


if __name__ == "__main__":
    main()