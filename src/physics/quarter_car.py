from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class QuarterCarParams:
    m_s: float = 350.0      # Подрессоренная масса (кузов), кг
    m_u: float = 40.0       # Неподрессоренная масса (колесо), кг
    k_s: float = 22000.0    # Жёсткость пружины подвески, Н/м
    c_s: float = 1600.0     # Коэффициент демпфирования амортизатора, Н*с/м
    k_t: float = 190000.0   # Жёсткость шины, Н/м
    g: float = 9.81         # Ускорение свободного падения, м/с^2

    @property
    def omega_body_approx(self) -> float:
        """Оценка собственной частоты кузова, рад/с."""
        k_eq = (self.k_s * self.k_t) / (self.k_s + self.k_t)
        return np.sqrt(k_eq / self.m_s)

    @property
    def omega_wheel_approx(self) -> float:
        """Оценка собственной частоты колеса, рад/с."""
        return np.sqrt((self.k_s + self.k_t) / self.m_u)


def build_ode_rhs(
    params: QuarterCarParams,
    zr_func: Callable[[float], float],
) -> Callable[[float, np.ndarray], np.ndarray]:
    """
    Формирует правую часть системы ОДУ 1-го порядка для состояния:
    y = [z_s, dz_s/dt, z_u, dz_u/dt]
    """
    inv_ms = 1.0 / params.m_s
    inv_mu = 1.0 / params.m_u
    ks, cs, kt = params.k_s, params.c_s, params.k_t

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        zs, vs, zu, vu = y
        zr = zr_func(t)

        f_susp = ks * (zs - zu) + cs * (vs - vu)
        f_tire = kt * (zu - zr)

        az_s = -f_susp * inv_ms
        az_u = (f_susp - f_tire) * inv_mu
        return np.array([vs, az_s, vu, az_u], dtype=np.float64)

    return rhs


def compute_body_acceleration(params: QuarterCarParams, states: np.ndarray) -> np.ndarray:
    """Вычисляет вертикальное ускорение кузова d^2(z_s)/dt^2 по траектории состояний."""
    zs = states[:, 0]
    vs = states[:, 1]
    zu = states[:, 2]
    vu = states[:, 3]
    return (-params.k_s * (zs - zu) - params.c_s * (vs - vu)) / params.m_s


def check_tire_contact(
    params: QuarterCarParams,
    states: np.ndarray,
    zr_values: np.ndarray,
) -> tuple[bool, float]:
    """
    Проверяет условие непрерывного контакта шины с дорогой: N(t) >= 0.
    Возвращает (is_valid, min_normal_force).
    """
    zu = states[:, 2]
    static_load = (params.m_s + params.m_u) * params.g
    normal_force = static_load + params.k_t * (zr_values - zu)
    min_n = float(np.min(normal_force))
    return (min_n >= 0.0), min_n


def analytical_frf_acceleration(params: QuarterCarParams, freqs_hz: np.ndarray) -> np.ndarray:
    """
    Аналитическая передаточная функция 'профиль дороги z_r -> ускорение кузова a_s'
    для гармонического воздействия z_r(t) = exp(i * omega * t).
    """
    w = 2.0 * np.pi * freqs_hz
    ms, mu = params.m_s, params.m_u
    ks, cs, kt = params.k_s, params.c_s, params.k_t

    num = -(w ** 2) * kt * (ks + 1j * w * cs)
    den = (
        ms * mu * (w ** 4)
        - 1j * (w ** 3) * cs * (ms + mu)
        - (w ** 2) * (ms * (ks + kt) + mu * ks)
        + 1j * w * cs * kt
        + ks * kt
    )
    return num / den


def mechanical_energy(params: QuarterCarParams, states: np.ndarray, zr_values: np.ndarray) -> np.ndarray:
    """Полная механическая энергия системы (кинетическая + потенциальная упругая)."""
    zs, vs, zu, vu = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    kinetic = 0.5 * params.m_s * (vs ** 2) + 0.5 * params.m_u * (vu ** 2)
    potential = 0.5 * params.k_s * ((zs - zu) ** 2) + 0.5 * params.k_t * ((zu - zr_values) ** 2)
    return kinetic + potential


def damper_power(params: QuarterCarParams, states: np.ndarray) -> np.ndarray:
    """Мгновенная мощность диссипации энергии в амортизаторе c_s * (v_s - v_u)^2."""
    vs, vu = states[:, 1], states[:, 3]
    return params.c_s * ((vs - vu) ** 2)