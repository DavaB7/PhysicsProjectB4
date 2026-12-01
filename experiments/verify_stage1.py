from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.numerics.dft import dft, idft
from src.numerics.integrators import rk4_integrate, simpson_integrate
from src.physics.quarter_car import (
    QuarterCarParams,
    build_ode_rhs,
    compute_body_acceleration,
    analytical_frf_acceleration,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT_DIR / "figures"


def check_dft() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=256)
    X_custom = dft(x)
    X_numpy = np.fft.fft(x)
    x_rec = idft(X_custom)

    err_fft = float(np.max(np.abs(X_custom - X_numpy)))
    err_inv = float(np.max(np.abs(x_rec.real - x)))
    print(f"[1. ДПФ] Макс. ошибка DFT vs np.fft: {err_fft:.2e}, ошибка IDFT(DFT(x)): {err_inv:.2e}")
    assert err_fft < 1e-10 and err_inv < 1e-11


def check_rk4_and_energy(params: QuarterCarParams) -> None:
    # Свободные затухающие колебания подвески на ровной дороге (zr = 0)
    y0 = np.array([0.05, 0.0, 0.02, 0.0], dtype=np.float64)
    T = 4.0
    rhs = build_ode_rhs(params, lambda t: 0.0)

    # Эталонное решение с очень мелким шагом
    dt_ref = 0.00025
    t_ref = np.arange(0.0, T + 0.5 * dt_ref, dt_ref)
    traj_ref = rk4_integrate(rhs, y0, t_ref)
    y_T_ref = traj_ref[-1]

    # Сетка шагов внутри области абсолютной устойчивости RK4 (dt < 0.0388 с)
    steps = np.array([0.025, 0.02, 0.01, 0.005, 0.0025], dtype=np.float64)
    errors = []
    for dt in steps:
        t_grid = np.arange(0.0, T + 0.5 * dt, dt)
        traj = rk4_integrate(rhs, y0, t_grid)
        err = float(np.linalg.norm(traj[-1] - y_T_ref))
        errors.append(err)
    errors_arr = np.array(errors)

    slope = float(np.polyfit(np.log(steps), np.log(errors_arr), 1)[0])
    print(f"[2. RK4] Наблюдаемый порядок сходимости (наклон log-log): {slope:.3f} (ожидается ~4.0)")

    # График 01: Сходимость RK4
    plt.figure(figsize=(6.8, 4.6))
    plt.loglog(steps, errors_arr, "o-", lw=1.8, label=f"RK4 (наклон = {slope:.2f})")
    ref_line = errors_arr[-1] * (steps / steps[-1]) ** 4
    plt.loglog(steps, ref_line, "k--", alpha=0.7, label="Теоретический наклон $O(h^4)$")
    plt.xlabel("Шаг по времени $\\Delta t$, с")
    plt.ylabel("Норма ошибки в конечной точке $\\|y(T) - y_{ref}(T)\\|_2$")
    plt.title("Экспериментальная сходимость интегратора RK4")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_rk4_convergence.png", dpi=150)
    plt.close()

    # Проверка баланса механической энергии через квадратурную формулу Симпсона
    def mech_energy(state: np.ndarray) -> float:
        zs, vs, zu, vu = state
        e_kin = 0.5 * params.m_s * vs**2 + 0.5 * params.m_u * vu**2
        e_pot = 0.5 * params.k_s * (zs - zu) ** 2 + 0.5 * params.k_t * zu**2
        return float(e_kin + e_pot)

    delta_e = mech_energy(traj_ref[0]) - mech_energy(traj_ref[-1])
    damper_power = params.c_s * (traj_ref[:, 1] - traj_ref[:, 3]) ** 2
    try:
        work_simpson = float(simpson_integrate(damper_power, dt_ref))
    except TypeError:
        work_simpson = float(simpson_integrate(t_ref, damper_power))

    rel_err_e = abs(delta_e - work_simpson) / abs(delta_e)
    print(
        f"[3. Энергия] Убыль E: {delta_e:.6f} Дж, Симпсон (работа демпфера): "
        f"{work_simpson:.6f} Дж, отн. ошибка: {rel_err_e:.2e}"
    )


def check_frf(params: QuarterCarParams) -> None:
    freqs_test = np.array([0.5, 1.0, 1.2, 1.5, 2.5, 4.0, 7.0, 10.5, 12.0, 15.0, 22.0])
    amp_zr = 0.005
    num_gains = []

    for f in freqs_test:
        omega = 2.0 * np.pi * f
        periods = max(12.0, 8.0 * f)
        T_sim = periods / f
        dt = min(0.002, 1.0 / (40.0 * f))
        t_grid = np.arange(0.0, T_sim, dt)
        rhs = build_ode_rhs(params, lambda t, w=omega: amp_zr * np.sin(w * t))
        traj = rk4_integrate(rhs, np.zeros(4, dtype=np.float64), t_grid)
        acc = compute_body_acceleration(params, traj)

        # Берём вторую половину траектории после затухания переходного процесса
        steady_acc = acc[len(acc) // 2 :]
        gain = (float(np.max(steady_acc)) - float(np.min(steady_acc))) / (2.0 * amp_zr)
        num_gains.append(gain)

    num_gains_arr = np.array(num_gains)
    ana_gains_test = np.abs(analytical_frf_acceleration(params, freqs_test))
    max_rel_err = float(np.max(np.abs(num_gains_arr - ana_gains_test) / ana_gains_test))
    print(f"[4. АЧХ] Макс. относительное расхождение RK4 и аналитической АЧХ: {max_rel_err:.2e}")

    # График 02: Аналитическая и численная АЧХ
    f_dense = np.logspace(np.log10(0.3), np.log10(30.0), 400)
    ana_dense = np.abs(analytical_frf_acceleration(params, f_dense))

    plt.figure(figsize=(7.2, 4.6))
    plt.loglog(f_dense, ana_dense, lw=2.0, label="Аналитическая АЧХ $|H_{z_r \\to \\ddot{z}_s}(f)|$")
    plt.loglog(freqs_test, num_gains_arr, "ro", markersize=6, label="Численный прогон RK4")
    plt.axvline(1.2, color="green", ls="--", alpha=0.8, label="Резонанс кузова (~1.2 Гц)")
    plt.axvline(11.6, color="orange", ls="--", alpha=0.8, label="Резонанс колеса (~11.6 Гц)")
    plt.xlabel("Временная частота $f = V/\\lambda$, Гц")
    plt.ylabel("Коэффициент передачи $|\\ddot{z}_s|/|z_r|$, $\\text{с}^{-2}$")
    plt.title("АЧХ подвески «дорога $\\to$ ускорение кузова»")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_quarter_car_frf.png", dpi=150)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    params = QuarterCarParams()
    check_dft()
    check_rk4_and_energy(params)
    check_frf(params)
    print(f"Готово! Графики сохранены в {FIGURES_DIR}.")


if __name__ == "__main__":
    main()