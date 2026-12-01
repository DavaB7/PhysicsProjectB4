from dataclasses import dataclass
import numpy as np
from src.physics.quarter_car import QuarterCarParams
from src.numerics.linalg import cholesky_decompose, cholesky_solve


@dataclass
class TikhonovResult:
    zr_est: np.ndarray
    y0_est: np.ndarray
    residual_norm: float
    seminorm: float


def build_state_space_matrices(params: QuarterCarParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Непрерывная модель в пространстве состояний:
    dy/dt = Ac @ y + Bc * z_r,   a_s = Cc @ y
    где y = [z_s, v_s, z_u, v_u]^T.
    """
    ms, mu = params.m_s, params.m_u
    ks, cs, kt = params.k_s, params.c_s, params.k_t

    Ac = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-ks / ms, -cs / ms, ks / ms, cs / ms],
            [0.0, 0.0, 0.0, 1.0],
            [ks / mu, cs / mu, -(ks + kt) / mu, -cs / mu],
        ],
        dtype=np.float64,
    )
    Bc = np.array([0.0, 0.0, 0.0, kt / mu], dtype=np.float64)
    Cc = np.array([-ks / ms, -cs / ms, ks / ms, cs / ms], dtype=np.float64)
    return Ac, Bc, Cc


def build_forward_operators(
    params: QuarterCarParams,
    n_samples: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Строит точные дискретные матрицы оператора RK4 (с кусочно-линейным z_r между узлами):
    a = H @ z_r + H0 @ y0
    где H имеет размер (N, N), а H0 — (N, 4).
    """
    Ac, Bc, Cc = build_state_space_matrices(params)
    I4 = np.eye(4, dtype=np.float64)
    h = dt

    # Матрица перехода за один шаг RK4 для автономной части
    A2 = Ac @ Ac
    A3 = A2 @ Ac
    A4 = A3 @ Ac
    Phi = I4 + h * Ac + (h**2 / 2.0) * A2 + (h**3 / 6.0) * A3 + (h**4 / 24.0) * A4

    # Векторы влияния z_r[k] и z_r[k+1] за один шаг RK4 при линейной интерполяции z_r
    # k1 = Ac*y + Bc*z0
    # k2 = Ac*(y + h/2*k1) + Bc*(z0 + z1)/2
    # k3 = Ac*(y + h/2*k2) + Bc*(z0 + z1)/2
    # k4 = Ac*(y + h*k3) + Bc*z1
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

    # Матрица отклика на начальные условия H0
    H0 = np.zeros((n_samples, 4), dtype=np.float64)
    Phi_pow = I4.copy()
    for k in range(n_samples):
        H0[k] = Cc @ Phi_pow
        Phi_pow = Phi_pow @ Phi

    # Импульсные последовательности для H
    imp_col0 = np.zeros(n_samples, dtype=np.float64)
    v0 = Gamma0.copy()
    for k in range(1, n_samples):
        imp_col0[k] = Cc @ v0
        v0 = Phi @ v0

    imp_shift = np.zeros(n_samples, dtype=np.float64)
    imp_shift[0] = Cc @ Gamma1
    v_shift = Phi @ Gamma1 + Gamma0
    for m in range(1, n_samples):
        imp_shift[m] = Cc @ v_shift
        v_shift = Phi @ v_shift

    H = np.zeros((n_samples, n_samples), dtype=np.float64)
    H[:, 0] = imp_col0
    for j in range(1, n_samples):
        H[j:, j] = imp_shift[: n_samples - j]

    return H, H0


def build_second_diff_matrix(n: int) -> np.ndarray:
    """Разностный оператор 2-го порядка D2 размером (n - 2, n)."""
    D = np.zeros((n - 2, n), dtype=np.float64)
    idx = np.arange(n - 2)
    D[idx, idx] = 1.0
    D[idx, idx + 1] = -2.0
    D[idx, idx + 2] = 1.0
    return D


def solve_tikhonov_time_domain(
    acc_meas: np.ndarray,
    H: np.ndarray,
    H0: np.ndarray,
    alpha: float,
    alpha0: float = 1e-3,
    alpha_ic: float = 1e-2,
    alpha_mean: float = 10.0,
    alpha_slope: float = 10.0,
) -> TikhonovResult:
    """
    Решает задачу Тихонова с неизвестными начальными условиями y0:
    min ||H z_r + H0 y0 - a||^2 + alpha ||D2 z_r||^2 + alpha0 ||z_r||^2 + R_apriori
    с помощью собственного разложения Холецкого.
    """
    n = len(acc_meas)
    D2 = build_second_diff_matrix(n)

    # Объединённая матрица M = [H, H0] размера (N, N + 4)
    M = np.hstack([H, H0])
    A_mat = M.T @ M

    # Штраф на вторую разность и L2-норму профиля
    reg_zr = alpha * (D2.T @ D2) + alpha0 * np.eye(n, dtype=np.float64)

    # Априорные ограничения на нулевое среднее и нулевой наклон профиля на участке
    ones = np.ones((n, 1), dtype=np.float64) / np.sqrt(n)
    slope_vec = np.linspace(-1.0, 1.0, n, dtype=np.float64)[:, None]
    slope_vec /= np.linalg.norm(slope_vec)
    reg_zr += alpha_mean * (ones @ ones.T) + alpha_slope * (slope_vec @ slope_vec.T)

    A_mat[:n, :n] += reg_zr
    A_mat[n:, n:] += alpha_ic * np.eye(4, dtype=np.float64)

    rhs = M.T @ acc_meas
    L = cholesky_decompose(A_mat)
    theta = cholesky_solve(L, rhs)

    zr_est = theta[:n]
    y0_est = theta[n:]

    res_norm = float(np.linalg.norm(H @ zr_est + H0 @ y0_est - acc_meas))
    seminorm = float(np.linalg.norm(D2 @ zr_est))
    return TikhonovResult(zr_est=zr_est, y0_est=y0_est, residual_norm=res_norm, seminorm=seminorm)


def select_alpha_l_curve(
    acc_meas: np.ndarray,
    H: np.ndarray,
    H0: np.ndarray,
    alphas: np.ndarray,
    **reg_kwargs,
) -> tuple[float, np.ndarray, np.ndarray, list[TikhonovResult]]:
    """
    Перебирает сетку alpha и выбирает оптимальный параметр по углу L-кривой
    (максимум кривизны в координатах log(residual_norm) - log(seminorm)).
    """
    results = [
        solve_tikhonov_time_domain(acc_meas, H, H0, alpha=float(a), **reg_kwargs)
        for a in alphas
    ]
    res_norms = np.array([r.residual_norm for r in results])
    seminorms = np.array([r.seminorm for r in results])

    x = np.log(res_norms + 1e-30)
    y = np.log(seminorms + 1e-30)

    # Дискретная кривизна параметрической кривой (x(alpha), y(alpha))
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    curvature = (dx * ddy - dy * ddx) / ((dx**2 + dy**2) ** 1.5 + 1e-30)

    # Ищем максимум кривизны во внутренних точках сетки
    best_idx = int(np.argmax(curvature[1:-1]) + 1)
    return float(alphas[best_idx]), res_norms, seminorms, results