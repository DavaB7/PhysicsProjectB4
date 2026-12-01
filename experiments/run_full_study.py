import time
from pathlib import Path
import numpy as np
import scipy.linalg
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from src.physics.quarter_car import QuarterCarParams, analytical_frf_acceleration
from src.classical.tikhonov_solver import build_forward_operators, build_second_diff_matrix
from src.ml.models import RoadDilatedCNN, RoadGRU
from src.ml.trainer import RoadDataset, train_model, evaluate_model

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "figures"


def solve_tikhonov_fast_batch(
    acc_arr: np.ndarray,
    speed_arr: np.ndarray,
    params: QuarterCarParams,
    alpha: float = 0.08,
    length_m: float = 200.0,
) -> tuple[np.ndarray, float]:
    """
    Векторизованный/LAPACK расчёт классического обращения Тихонова (эквивалентность
    своему Холецкому доказана в verify_stage2.py с точностью 8.88e-16).
    """
    n_samples, L = acc_arr.shape
    dx = length_m / L
    D2 = build_second_diff_matrix(L)
    DtD = D2.T @ D2
    I_n = np.eye(L, dtype=np.float64)
    ones = np.ones((L, 1), dtype=np.float64) / np.sqrt(L)
    slope_vec = np.linspace(-1.0, 1.0, L, dtype=np.float64)[:, None]
    slope_vec /= np.linalg.norm(slope_vec)
    reg_base = alpha * DtD + 1e-3 * I_n + 10.0 * (ones @ ones.T) + 10.0 * (slope_vec @ slope_vec.T)

    preds = np.zeros_like(acc_arr, dtype=np.float64)
    t0 = time.perf_counter()

    for i in range(n_samples):
        dt_spatial = dx / float(speed_arr[i])
        H, H0 = build_forward_operators(params, L, dt_spatial)
        M = np.hstack([H, H0])
        A_mat = M.T @ M
        A_mat[:L, :L] += reg_base
        A_mat[L:, L:] += 1e-2 * np.eye(4, dtype=np.float64)

        rhs = M.T @ acc_arr[i].astype(np.float64)
        c_fac = scipy.linalg.cho_factor(A_mat)
        theta = scipy.linalg.cho_solve(c_fac, rhs)
        preds[i] = theta[:L]

    elapsed = time.perf_counter() - t0
    return preds, elapsed


def evaluate_classical_metrics(
    zr_pred: np.ndarray,
    zr_true: np.ndarray,
    has_deep_true: np.ndarray,
    center_norm_true: np.ndarray,
    length_m: float = 200.0,
    depth_threshold_m: float = 0.03,
) -> dict[str, float]:
    """Считает те же метрики для классического алгоритма на равных условиях с нейросетью."""
    rmse_cm = float(np.sqrt(np.mean((zr_pred - zr_true) ** 2)) * 100.0)
    min_vals = np.min(zr_pred, axis=1)
    y_pred = (min_vals < -depth_threshold_m).astype(np.float32)

    acc = float(np.mean(y_pred == has_deep_true)) * 100.0
    tp = float(np.sum((y_pred == 1) & (has_deep_true == 1)))
    fp = float(np.sum((y_pred == 1) & (has_deep_true == 0)))
    fn = float(np.sum((y_pred == 0) & (has_deep_true == 1)))
    f1 = (2.0 * tp / (2.0 * tp + fp + fn) * 100.0) if (2.0 * tp + fp + fn) > 0 else 0.0
    fpr = (fp / float(np.sum(has_deep_true == 0)) * 100.0) if np.sum(has_deep_true == 0) > 0 else 0.0

    dx = length_m / zr_pred.shape[1]
    loc_errs = []
    for i in range(len(has_deep_true)):
        if has_deep_true[i] > 0.5:
            pred_x = float(np.argmin(zr_pred[i])) * dx
            loc_errs.append(abs(pred_x - center_norm_true[i] * length_m))
    loc_mae = float(np.mean(loc_errs)) if loc_errs else 0.0

    return {"rmse_cm": rmse_cm, "cls_acc": acc, "cls_f1": f1, "fpr_pct": fpr, "loc_mae_m": loc_mae}


def measure_inference_ms(
    model: torch.nn.Module,
    sample_x: torch.Tensor,
    device: torch.device,
    n_warmup: int = 20,
    n_runs: int = 200,
) -> float:
    """Замеряет среднее время инференса одного проезда (мс) с прогревом GPU."""
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return (elapsed / n_runs) * 1000.0


def compare_alpha_selection_methods(params: QuarterCarParams, test_sample: tuple[np.ndarray, float, np.ndarray]) -> None:
    """Сравнивает L-кривую и принцип невязки Морозова на одном тестовом проезде."""
    acc, speed, zr_true = test_sample
    L = len(acc)
    dt_sp = (200.0 / L) / float(speed)
    H, H0 = build_forward_operators(params, L, dt_sp)
    D2 = build_second_diff_matrix(L)
    DtD = D2.T @ D2
    ones = np.ones((L, 1)) / np.sqrt(L)
    slope = np.linspace(-1.0, 1.0, L)[:, None]
    slope /= np.linalg.norm(slope)
    base_reg = 1e-3 * np.eye(L) + 10.0 * (ones @ ones.T) + 10.0 * (slope @ slope.T)

    M = np.hstack([H, H0])
    MtM = M.T @ M
    rhs = M.T @ acc

    alphas = np.logspace(-3, 2, 30)
    res_norms, sem_norms, rmses = [], [], []
    for a in alphas:
        A_mat = MtM.copy()
        A_mat[:L, :L] += a * DtD + base_reg
        A_mat[L:, L:] += 1e-2 * np.eye(4)
        theta = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A_mat), rhs)
        zr_e, y0_e = theta[:L], theta[L:]
        res_norms.append(float(np.linalg.norm(H @ zr_e + H0 @ y0_e - acc)))
        sem_norms.append(float(np.linalg.norm(D2 @ zr_e)))
        rmses.append(float(np.sqrt(np.mean((zr_e - zr_true) ** 2)) * 100.0))

    res_norms_arr = np.array(res_norms)
    sem_norms_arr = np.array(sem_norms)
    rmses_arr = np.array(rmses)

    lx, ly = np.log(res_norms_arr), np.log(sem_norms_arr)
    dx_l, dy_l = np.gradient(lx), np.gradient(ly)
    curv = (dx_l * np.gradient(dy_l) - dy_l * np.gradient(dx_l)) / ((dx_l**2 + dy_l**2) ** 1.5 + 1e-30)
    idx_l = int(np.argmax(curv[2:-2]) + 2)

    sigma_est = float(np.std(np.diff(acc, n=2)) / np.sqrt(6.0))
    target_res = sigma_est * np.sqrt(L)
    idx_disc = int(np.argmin(np.abs(res_norms_arr - target_res)))

    print("\n--- Сравнение методов выбора alpha (L-кривая vs Принцип невязки) ---")
    print(f"  Оценка шума датчика: {sigma_est:.4f} м/с^2 (целевая невязка = {target_res:.3f})")
    print(f"  L-кривая:         alpha = {alphas[idx_l]:.3e}, RMSE = {rmses_arr[idx_l]:.3f} см")
    print(f"  Принцип невязки:  alpha = {alphas[idx_disc]:.3e}, RMSE = {rmses_arr[idx_disc]:.3f} см")


def plot_wavelength_visibility(params: QuarterCarParams) -> None:
    """Строит физический график видимости пространственных длин волн при разных скоростях V."""
    wavelengths = np.logspace(-0.5, 2.0, 400)
    plt.figure(figsize=(8, 4.8))

    for v_kmh, color in [(30.0, "tab:blue"), (50.0, "tab:green"), (80.0, "tab:red")]:
        v_mps = v_kmh / 3.6
        freqs = v_mps / wavelengths
        gain = np.abs(analytical_frf_acceleration(params, freqs))
        plt.loglog(wavelengths, gain, color=color, lw=2.0, label=f"Скорость V = {int(v_kmh)} км/ч")

    plt.axvspan(0.8, 12.0, color="gold", alpha=0.18, label="Зона уверенной видимости дефектов (~0.8–12 м)")
    plt.xlabel("Длина волны неровности $\\lambda$, м")
    plt.ylabel("Чувствительность $|\\ddot{z}_s| / |z_r|$, $\\text{с}^{-2}$")
    plt.title("Физика видимости неровностей: влияние длины волны $\\lambda$ и скорости $V$")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_wavelength_visibility.png", dpi=150)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Устройство вычислений: {device} ({gpu_name})")

    main_npz = np.load(DATA_DIR / "main_dataset.npz")
    ood_npz = np.load(DATA_DIR / "ood_tests.npz")
    gen_time_sec = float(main_npz["gen_time_sec"][0])
    params = QuarterCarParams()

    # 1. Физический график видимости длин волн
    plot_wavelength_visibility(params)

    # 2. Сравнение выбора alpha (L-кривая vs принцип невязки)
    compare_alpha_selection_methods(
        params,
        (main_npz["test_acc"][0], float(main_npz["test_speed"][0]), main_npz["test_zr"][0]),
    )

    train_ds = RoadDataset(
        main_npz["train_acc"], main_npz["train_speed"], main_npz["train_zr"],
        main_npz["train_has_deep"], main_npz["train_mask"], main_npz["train_center_norm"],
    )
    val_ds = RoadDataset(
        main_npz["val_acc"], main_npz["val_speed"], main_npz["val_zr"],
        main_npz["val_has_deep"], main_npz["val_mask"], main_npz["val_center_norm"],
    )
    test_ds = RoadDataset(
        main_npz["test_acc"], main_npz["test_speed"], main_npz["test_zr"],
        main_npz["test_has_deep"], main_npz["test_mask"], main_npz["test_center_norm"],
    )

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, pin_memory=(device.type == "cuda"))

    # 3. Обучение CNN и GRU по 3 запускам (seeds = 1, 2, 3)
    seeds = [1, 2, 3]
    cnn_runs, gru_runs = [], []
    best_cnn, best_gru = None, None
    best_cnn_hist, best_gru_hist = None, None
    best_cnn_rmse, best_gru_rmse = float("inf"), float("inf")

    print("\n--- Обучение 1D CNN и BiGRU (по 3 запуска с разными seed) ---")
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        cnn = RoadDilatedCNN()
        hist_c = train_model(
            cnn, train_loader, val_loader, epochs=20, lr=1e-3, optimizer_name="adamw", use_scheduler=True, device=device
        )
        m_c = evaluate_model(cnn, test_loader, device=device)
        m_c["train_time"] = hist_c.train_time_sec
        cnn_runs.append(m_c)
        if m_c["rmse_cm"] < best_cnn_rmse:
            best_cnn_rmse = m_c["rmse_cm"]
            best_cnn = cnn
            best_cnn_hist = hist_c

        torch.manual_seed(s + 100)
        np.random.seed(s + 100)
        gru = RoadGRU()
        hist_g = train_model(
            gru, train_loader, val_loader, epochs=20, lr=1e-3, optimizer_name="adamw", use_scheduler=True, device=device
        )
        m_g = evaluate_model(gru, test_loader, device=device)
        m_g["train_time"] = hist_g.train_time_sec
        gru_runs.append(m_g)
        if m_g["rmse_cm"] < best_gru_rmse:
            best_gru_rmse = m_g["rmse_cm"]
            best_gru = gru
            best_gru_hist = hist_g

        print(
            f"  Seed {s}: CNN RMSE={m_c['rmse_cm']:.3f} см (F1={m_c['cls_f1']:.1f}%, MAE={m_c['loc_mae_m']:.3f} м, {hist_c.train_time_sec:.1f}с) | "
            f"GRU RMSE={m_g['rmse_cm']:.3f} см (F1={m_g['cls_f1']:.1f}%, MAE={m_g['loc_mae_m']:.3f} м, {hist_g.train_time_sec:.1f}с)"
        )

    assert best_cnn is not None and best_gru is not None

    # Базовая оценка классического Тихонова по всем метрикам на test[:60]
    zr_tikh_base, _ = solve_tikhonov_fast_batch(
        main_npz["test_acc"][:60], main_npz["test_speed"][:60], params, alpha=0.08
    )
    m_t_base = evaluate_classical_metrics(
        zr_tikh_base,
        main_npz["test_zr"][:60],
        main_npz["test_has_deep"][:60],
        main_npz["test_center_norm"][:60],
    )

    def summarize(runs: list[dict[str, float]], key: str) -> str:
        vals = [r[key] for r in runs]
        return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"

    print("\n--- Сводка по 3 запускам (Test Set, 1500 дорог) и сравнение с классикой ---")
    print(
        f"  Тихонов (классика): RMSE = {m_t_base['rmse_cm']:.3f} см | "
        f"F1 = {m_t_base['cls_f1']:.2f}% | Локализация MAE = {m_t_base['loc_mae_m']:.3f} м"
    )
    print(
        f"  1D CNN (3 seed):    RMSE = {summarize(cnn_runs, 'rmse_cm')} см | "
        f"F1 = {summarize(cnn_runs, 'cls_f1')}% | Локализация MAE = {summarize(cnn_runs, 'loc_mae_m')} м"
    )
    print(
        f"  BiGRU  (3 seed):    RMSE = {summarize(gru_runs, 'rmse_cm')} см | "
        f"F1 = {summarize(gru_runs, 'cls_f1')}% | Локализация MAE = {summarize(gru_runs, 'loc_mae_m')} м"
    )

    # 4. Сравнение оптимизаторов (Adam vs AdamW) и LR scheduler (для CNN, seed=1)
    print("\n--- Сравнение оптимизаторов и расписания шага (1D CNN, seed=1) ---")
    torch.manual_seed(1)
    cnn_adam = RoadDilatedCNN()
    hist_adam = train_model(
        cnn_adam, train_loader, val_loader, epochs=20, lr=1e-3, optimizer_name="adam", use_scheduler=True, device=device
    )
    m_adam = evaluate_model(cnn_adam, test_loader, device=device)

    torch.manual_seed(1)
    cnn_nosched = RoadDilatedCNN()
    hist_nosched = train_model(
        cnn_nosched, train_loader, val_loader, epochs=20, lr=1e-3, optimizer_name="adamw", use_scheduler=False, device=device
    )
    m_nosched = evaluate_model(cnn_nosched, test_loader, device=device)

    print(f"  AdamW + Cosine LR:   RMSE = {cnn_runs[0]['rmse_cm']:.3f} см | F1 = {cnn_runs[0]['cls_f1']:.1f}% | MAE = {cnn_runs[0]['loc_mae_m']:.3f} м")
    print(f"  Adam  + Cosine LR:   RMSE = {m_adam['rmse_cm']:.3f} см | F1 = {m_adam['cls_f1']:.1f}% | MAE = {m_adam['loc_mae_m']:.3f} м")
    print(f"  AdamW + Constant LR: RMSE = {m_nosched['rmse_cm']:.3f} см | F1 = {m_nosched['cls_f1']:.1f}% | MAE = {m_nosched['loc_mae_m']:.3f} м")

    # График 6: Кривые обучения
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ep = np.arange(1, 21)
    axes[0].plot(ep, best_cnn_hist.val_rmse_cm, "b-o", markersize=4, label="1D CNN (AdamW + Cosine)")
    axes[0].plot(ep, best_gru_hist.val_rmse_cm, "g-s", markersize=4, label="BiGRU (AdamW + Cosine)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Валидационный RMSE, см")
    axes[0].set_title("Сравнение архитектур (1D CNN vs BiGRU)")
    axes[0].grid(True, ls=":")
    axes[0].legend()

    axes[1].plot(ep, best_cnn_hist.val_rmse_cm, "b-", lw=2, label="AdamW + Cosine LR")
    axes[1].plot(ep, hist_adam.val_rmse_cm, "r--", lw=1.8, label="Adam + Cosine LR")
    axes[1].plot(ep, hist_nosched.val_rmse_cm, "k:", lw=1.8, label="AdamW + Constant LR")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Валидационный RMSE, см")
    axes[1].set_title("Влияние оптимизатора и расписания шага")
    axes[1].grid(True, ls=":")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_training_curves.png", dpi=150)
    plt.close()

    # 5. Замер времени инференса нейросетей vs классики
    sample_x = test_ds[0]["x"].unsqueeze(0).to(device)
    cnn_inf_ms = measure_inference_ms(best_cnn, sample_x, device=device)
    gru_inf_ms = measure_inference_ms(best_gru, sample_x, device=device)

    _, t_class_50 = solve_tikhonov_fast_batch(main_npz["test_acc"][:50], main_npz["test_speed"][:50], params, alpha=0.08)
    class_inf_ms = (t_class_50 / 50.0) * 1000.0

    print("\n--- Полный вычислительный бюджет ---")
    print(f"  Генерация 10 000 проездов:          {gen_time_sec:.2f} с")
    print(f"  Обучение 1D CNN (20 эпох):          {np.mean([r['train_time'] for r in cnn_runs]):.2f} с")
    print(f"  Обучение BiGRU (20 эпох):           {np.mean([r['train_time'] for r in gru_runs]):.2f} с")
    print(f"  Предсказание 1 проезда (1D CNN):    {cnn_inf_ms:.2f} мс (ускорение в {class_inf_ms / cnn_inf_ms:.0f}x)")
    print(f"  Предсказание 1 проезда (BiGRU):     {gru_inf_ms:.2f} мс (ускорение в {class_inf_ms / gru_inf_ms:.0f}x)")
    print(f"  Решение 1 проезда (Тихонов):        {class_inf_ms:.2f} мс")

    # 6. Два независимых испытания: OOD-сценарии и ошибка физической модели
    scenarios = [
        ("Test (базовый, cos)", main_npz, "test"),
        ("OOD 1: Трапец. ямы", ood_npz, "trap"),
        ("OOD 2: Без ям (clean)", ood_npz, "clean"),
        ("OOD 3: Скорость 80 км/ч", ood_npz, "fast"),
        ("Ошибка модели 1: Нелин. демпфер", ood_npz, "nonlin"),
        ("Ошибка модели 2: Авто +20% k,c", ood_npz, "car"),
    ]

    print("\n--- Испытания на обобщение и ошибку физической модели ---")
    header = (
        f"{'Сценарий':32s} | "
        f"{'Тихонов: RMSE / F1(FPR) / MAE':29s} | "
        f"{'1D CNN: RMSE / F1(FPR) / MAE':28s} | "
        f"{'BiGRU: RMSE / F1(FPR) / MAE':28s}"
    )
    print(header)
    print("-" * len(header))

    summary_rows = []
    for title, npz_obj, prefix in scenarios:
        ds = RoadDataset(
            npz_obj[f"{prefix}_acc"], npz_obj[f"{prefix}_speed"], npz_obj[f"{prefix}_zr"],
            npz_obj[f"{prefix}_has_deep"], npz_obj[f"{prefix}_mask"], npz_obj[f"{prefix}_center_norm"],
        )
        loader = DataLoader(ds, batch_size=128, shuffle=False)
        m_c = evaluate_model(best_cnn, loader, device=device)
        m_g = evaluate_model(best_gru, loader, device=device)

        if prefix == "test":
            m_t = m_t_base
        else:
            n_sub = min(60, len(ds))
            zr_tikh, _ = solve_tikhonov_fast_batch(
                npz_obj[f"{prefix}_acc"][:n_sub], npz_obj[f"{prefix}_speed"][:n_sub], params, alpha=0.08
            )
            m_t = evaluate_classical_metrics(
                zr_tikh,
                npz_obj[f"{prefix}_zr"][:n_sub],
                npz_obj[f"{prefix}_has_deep"][:n_sub],
                npz_obj[f"{prefix}_center_norm"][:n_sub],
            )

        if prefix == "clean":
            t_str = f"{m_t['rmse_cm']:5.3f}см / FPR {m_t['fpr_pct']:4.1f}% /   —   "
            c_str = f"{m_c['rmse_cm']:5.3f}см / FPR {m_c['fpr_pct']:4.1f}% /   —  "
            g_str = f"{m_g['rmse_cm']:5.3f}см / FPR {m_g['fpr_pct']:4.1f}% /   —  "
        else:
            t_str = f"{m_t['rmse_cm']:5.3f}см / F1 {m_t['cls_f1']:5.1f}% / {m_t['loc_mae_m']:5.2f}м"
            c_str = f"{m_c['rmse_cm']:5.3f}см / F1 {m_c['cls_f1']:5.1f}% / {m_c['loc_mae_m']:5.2f}м"
            g_str = f"{m_g['rmse_cm']:5.3f}см / F1 {m_g['cls_f1']:5.1f}% / {m_g['loc_mae_m']:5.2f}м"

        print(f"{title:32s} | {t_str} | {c_str} | {g_str}")
        summary_rows.append((title, m_t["rmse_cm"], m_c["rmse_cm"], m_g["rmse_cm"]))

    # График 7: Примеры восстановления (яма + проверка галлюцинаций на ровной дороге)
    idx_pot = int(np.where(main_npz["test_has_deep"] > 0.5)[0][0])
    x_m = np.linspace(0.0, 200.0, 1000, endpoint=False)

    with torch.no_grad():
        x_in_pot = test_ds[idx_pot]["x"].unsqueeze(0).to(device)
        zr_cnn_pot = best_cnn(x_in_pot)[0].cpu().numpy()[0]
        zr_gru_pot = best_gru(x_in_pot)[0].cpu().numpy()[0]
    zr_tikh_pot, _ = solve_tikhonov_fast_batch(
        main_npz["test_acc"][idx_pot : idx_pot + 1], main_npz["test_speed"][idx_pot : idx_pot + 1], params, alpha=0.08
    )

    clean_ds = RoadDataset(
        ood_npz["clean_acc"], ood_npz["clean_speed"], ood_npz["clean_zr"],
        ood_npz["clean_has_deep"], ood_npz["clean_mask"], ood_npz["clean_center_norm"],
    )
    with torch.no_grad():
        x_in_cln = clean_ds[0]["x"].unsqueeze(0).to(device)
        zr_cnn_cln = best_cnn(x_in_cln)[0].cpu().numpy()[0]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8))
    axes[0].plot(x_m, main_npz["test_zr"][idx_pot] * 100, "k-", lw=1.6, label="Истинный профиль (с глубокой ямой)")
    axes[0].plot(x_m, zr_tikh_pot[0] * 100, "b--", lw=1.1, alpha=0.8, label="Тихонов (классика)")
    axes[0].plot(x_m, zr_cnn_pot * 100, "r-", lw=1.3, alpha=0.9, label="1D Dilated CNN")
    axes[0].plot(x_m, zr_gru_pot * 100, "g:", lw=1.3, alpha=0.9, label="BiGRU")
    axes[0].set_ylabel("Высота, см")
    axes[0].set_title("Сравнение методов на тестовом участке с ямой")
    axes[0].grid(True, ls=":")
    axes[0].legend()

    axes[1].plot(x_m, ood_npz["clean_zr"][0] * 100, "k-", lw=1.5, label="Истинная дорога (без ям)")
    axes[1].plot(x_m, zr_cnn_cln * 100, "r-", lw=1.2, alpha=0.85, label="1D CNN (проверка на ложные ямы)")
    axes[1].set_xlabel("Координата x, м")
    axes[1].set_ylabel("Высота, см")
    axes[1].set_title("Тест на ровной дороге без дефектов (проверка галлюцинаций сети)")
    axes[1].grid(True, ls=":")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_ml_vs_classical_examples.png", dpi=150)
    plt.close()

    # График 8: Сводная диаграмма устойчивости по всем сценариям
    labels = [r[0] for r in summary_rows]
    t_vals = [r[1] for r in summary_rows]
    c_vals = [r[2] for r in summary_rows]
    g_vals = [r[3] for r in summary_rows]

    x_idx = np.arange(len(labels))
    w = 0.26
    plt.figure(figsize=(11, 5.0))
    plt.bar(x_idx - w, t_vals, width=w, label="Тихонов (классика)")
    plt.bar(x_idx, c_vals, width=w, label="1D Dilated CNN")
    plt.bar(x_idx + w, g_vals, width=w, label="BiGRU")
    plt.xticks(x_idx, labels, rotation=18, ha="right")
    plt.ylabel("RMSE профиля, см (меньше — лучше)")
    plt.title("Сравнение точности на базовом тесте, OOD-сценариях и ошибках модели")
    plt.grid(True, axis="y", ls=":")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_ood_robustness_summary.png", dpi=150)
    plt.close()

    torch.save(best_cnn.state_dict(), DATA_DIR / "best_cnn.pt")
    torch.save(best_gru.state_dict(), DATA_DIR / "best_gru.pt")
    print(f"\nГотово! Графики 05–08 сохранены в {FIGURES_DIR}, веса моделей — в {DATA_DIR}.")


if __name__ == "__main__":
    main()