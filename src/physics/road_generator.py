from dataclasses import dataclass
from typing import Literal
import numpy as np
from src.numerics.dft import idft


ISO_8608_GD_N0 = {
    "A": 16e-6,
    "B": 64e-6,
    "C": 256e-6,
    "D": 1024e-6,
}


@dataclass(frozen=True)
class DefectSpec:
    kind: Literal["pothole_cos", "pothole_trap", "speed_bump"]
    center_x: float       # Координата центра дефекта, м
    depth: float          # Глубина ямы (> 0 вниз) или высота лежачего полицейского (> 0 вверх), м
    ramp_len: float       # Длина сглаженного въезда/выезда, м (0.3 - 1.0 м)
    flat_len: float       # Длина плоского дна/вершины, м (0.0 - 1.0 м)


def generate_iso8608_microprofile(
    length_m: float,
    n_points: int,
    road_class: str = "B",
    rng: np.random.Generator | None = None,
    use_custom_idft: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Синтез случайного микропрофиля дороги по стандарту ISO 8608:
    G(n) = G(n0) * (n / n0)^(-2), n0 = 0.1 цикл/м.
    """
    if rng is None:
        rng = np.random.default_rng()

    gd_n0 = ISO_8608_GD_N0[road_class]
    n0 = 0.1
    dx = length_m / n_points
    x = np.arange(n_points) * dx

    dn = 1.0 / length_m
    half_n = n_points // 2
    freqs = np.arange(1, half_n) * dn

    # Односторонняя спектральная плотность мощности
    psd = gd_n0 * ((freqs / n0) ** -2.0)
    amplitudes = np.sqrt(2.0 * psd * dn)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))

    spectrum = np.zeros(n_points, dtype=np.complex128)
    # Масштабируем на n_points / 2 для корректной амплитуды при обратном ДПФ
    pos_coeffs = 0.5 * n_points * amplitudes * np.exp(1j * phases)
    spectrum[1:half_n] = pos_coeffs
    spectrum[n_points - half_n + 1 :] = np.conj(pos_coeffs[::-1])

    if use_custom_idft:
        zr = np.real(idft(spectrum))
    else:
        zr = np.real(np.fft.ifft(spectrum))

    return x, zr


def evaluate_defect(x: np.ndarray, defect: DefectSpec) -> np.ndarray:
    """Вычисляет профиль отдельного локального дефекта на сетке координат x."""
    dz = np.zeros_like(x, dtype=np.float64)
    half_flat = 0.5 * defect.flat_len
    half_total = half_flat + defect.ramp_len

    dist = np.abs(x - defect.center_x)
    sign = -1.0 if defect.kind in ("pothole_cos", "pothole_trap") else 1.0

    # Плоская центральная зона
    in_flat = dist <= half_flat
    dz[in_flat] = sign * defect.depth

    # Переходные края (въезд/выезд)
    in_ramp = (dist > half_flat) & (dist <= half_total)
    s = (dist[in_ramp] - half_flat) / defect.ramp_len  # s in (0, 1]

    if defect.kind in ("pothole_cos", "speed_bump"):
        # Гладкий косинусный переход (C^1 непрерывность)
        dz[in_ramp] = sign * defect.depth * 0.5 * (1.0 + np.cos(np.pi * s))
    elif defect.kind == "pothole_trap":
        # Трапециевидный профиль с линейными скосами
        dz[in_ramp] = sign * defect.depth * (1.0 - s)

    return dz


def build_road_profile(
    length_m: float = 200.0,
    n_points: int = 2000,
    road_class: str = "B",
    defects: list[DefectSpec] | None = None,
    rng: np.random.Generator | None = None,
    use_custom_idft: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Собирает итоговый профиль дороги: фон ISO 8608 + заданные дефекты."""
    x, zr = generate_iso8608_microprofile(
        length_m=length_m,
        n_points=n_points,
        road_class=road_class,
        rng=rng,
        use_custom_idft=use_custom_idft,
    )
    if defects:
        for d in defects:
            zr = zr + evaluate_defect(x, d)
    return x, zr