import numpy as np
from src.physics.quarter_car import QuarterCarParams, analytical_frf_acceleration
from src.numerics.dft import dft, idft


def solve_frequency_domain(
    acc_meas: np.ndarray,
    dt: float,
    params: QuarterCarParams,
    alpha_freq: float = 1e-5,
    alpha0_freq: float = 1e-2,
    pad_zeros: bool = False,
    use_custom_dft: bool = False,
) -> np.ndarray:
    """
    Восстановление профиля дороги в частотной области:
    Z_hat(f) = conj(H(f)) * A(f) / (|H(f)|^2 + alpha_freq * (2*pi*f)^4 + alpha0_freq).
    При pad_zeros=False неявно используется циклическая свёртка (периодичность записи).
    """
    n_orig = len(acc_meas)
    if pad_zeros:
        pad_len = n_orig // 2
        signal = np.pad(acc_meas, (pad_len, pad_len), mode="constant")
    else:
        pad_len = 0
        signal = acc_meas.astype(np.float64)

    n = len(signal)
    freqs = np.fft.fftfreq(n, d=dt)
    H_f = analytical_frf_acceleration(params, np.abs(freqs))
    # Восстанавливаем знак мнимой части для отрицательных частот: H(-f) = conj(H(f))
    H_f = np.where(freqs >= 0, H_f, np.conj(H_f))

    if use_custom_dft:
        A_f = dft(signal)
    else:
        A_f = np.fft.fft(signal)

    w = 2.0 * np.pi * freqs
    reg_term = alpha_freq * (w**4) + alpha0_freq
    Z_f = (np.conj(H_f) * A_f) / (np.abs(H_f) ** 2 + reg_term)

    if use_custom_dft:
        zr_rec = np.real(idft(Z_f))
    else:
        zr_rec = np.real(np.fft.ifft(Z_f))

    if pad_zeros:
        return zr_rec[pad_len : pad_len + n_orig]
    return zr_rec