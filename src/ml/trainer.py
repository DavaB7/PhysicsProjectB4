from dataclasses import dataclass
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class RoadDataset(Dataset):
    """Оборачивает массивы проездов в тензоры PyTorch формата (2, L)."""

    def __init__(self, acc: np.ndarray, speed: np.ndarray, zr: np.ndarray, has_deep: np.ndarray, mask: np.ndarray, center_norm: np.ndarray):
        self.acc = torch.from_numpy(acc).float()
        self.speed = torch.from_numpy(speed).float()
        self.zr = torch.from_numpy(zr).float()
        self.has_deep = torch.from_numpy(has_deep).float()
        self.mask = torch.from_numpy(mask).float()
        self.center_norm = torch.from_numpy(center_norm).float()

    def __len__(self) -> int:
        return self.acc.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        L = self.acc.shape[1]
        speed_ch = torch.full((L,), float(self.speed[idx]) / 20.0, dtype=torch.float32)
        x = torch.stack([self.acc[idx], speed_ch], dim=0)  # (2, L)
        return {
            "x": x,
            "zr": self.zr[idx],
            "has_deep": self.has_deep[idx],
            "mask": self.mask[idx],
            "center_norm": self.center_norm[idx],
            "speed": self.speed[idx],
        }


def compute_multitask_loss(
    zr_pred: torch.Tensor,
    cls_logit: torch.Tensor,
    mask_logit: torch.Tensor,
    zr_true: torch.Tensor,
    has_deep_true: torch.Tensor,
    mask_true: torch.Tensor,
) -> torch.Tensor:
    """
    Комбинированная функция потерь:
    - MSE по профилю дороги (в метрах, масштабируем на 1000 для баланса градиентов),
    - BCE для бинарной классификации наличия ямы глубже 3 см,
    - BCE для пространственной маски локализации ямы.
    """
    loss_reg = nn.functional.mse_loss(zr_pred * 100.0, zr_true * 100.0)
    loss_cls = nn.functional.binary_cross_entropy_with_logits(cls_logit, has_deep_true)
    loss_mask = nn.functional.binary_cross_entropy_with_logits(mask_logit, mask_true)
    return loss_reg + 0.5 * loss_cls + 1.0 * loss_mask


@dataclass
class TrainHistory:
    train_losses: list[float]
    val_rmse_cm: list[float]
    train_time_sec: float


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 18,
    lr: float = 1.5e-3,
    optimizer_name: str = "adamw",
    use_scheduler: bool = True,
    device: torch.device | None = None,
) -> TrainHistory:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if optimizer_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    elif optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        if use_scheduler
        else None
    )

    train_losses: list[float] = []
    val_rmse_cm: list[float] = []
    best_val = float("inf")
    best_state = None

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            zr_t = batch["zr"].to(device, non_blocking=True)
            cls_t = batch["has_deep"].to(device, non_blocking=True)
            mask_t = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            zr_p, cls_p, mask_p = model(x)
            loss = compute_multitask_loss(zr_p, cls_p, mask_p, zr_t, cls_t, mask_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        train_losses.append(running_loss / max(1, n_batches))
        val_metrics = evaluate_model(model, val_loader, device=device)
        val_rmse_cm.append(val_metrics["rmse_cm"])

        if val_metrics["rmse_cm"] < best_val:
            best_val = val_metrics["rmse_cm"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainHistory(train_losses=train_losses, val_rmse_cm=val_rmse_cm, train_time_sec=train_time)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | None = None,
    length_m: float = 200.0,
) -> dict[str, float]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    sq_errs = []
    cls_preds = []
    cls_targets = []
    loc_errs_m = []
    false_pothole_depths_cm = []

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        zr_t = batch["zr"].numpy()
        cls_t = batch["has_deep"].numpy()
        center_t = batch["center_norm"].numpy() * length_m

        zr_p, cls_logit, mask_logit = model(x)
        zr_p_np = zr_p.cpu().numpy()
        cls_prob = torch.sigmoid(cls_logit).cpu().numpy()
        mask_prob = torch.sigmoid(mask_logit).cpu().numpy()

        mse_per_sample = np.mean((zr_p_np - zr_t) ** 2, axis=1)
        sq_errs.append(mse_per_sample)
        cls_preds.append((cls_prob >= 0.5).astype(np.float32))
        cls_targets.append(cls_t)

        # Ошибка локализации центра ямы для положительных примеров
        L = mask_prob.shape[1]
        dx = length_m / L
        for i in range(len(cls_t)):
            if cls_t[i] > 0.5:
                pred_x = float(np.argmax(mask_prob[i])) * dx
                loc_errs_m.append(abs(pred_x - center_t[i]))
            else:
                # Максимальный "провал" вниз, который сеть нарисовала на участке без глубоких ям
                false_pothole_depths_cm.append(float(-np.min(zr_p_np[i])) * 100.0)

    all_mse = np.concatenate(sq_errs)
    rmse_cm = float(np.sqrt(np.mean(all_mse)) * 100.0)

    y_pred = np.concatenate(cls_preds)
    y_true = np.concatenate(cls_targets)
    acc = float(np.mean(y_pred == y_true))

    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
    fpr = (fp / float(np.sum(y_true == 0))) if np.sum(y_true == 0) > 0 else 0.0

    loc_mae = float(np.mean(loc_errs_m)) if loc_errs_m else 0.0
    max_false_dip_cm = float(np.mean(false_pothole_depths_cm)) if false_pothole_depths_cm else 0.0

    return {
        "rmse_cm": rmse_cm,
        "cls_acc": acc * 100.0,
        "cls_f1": f1 * 100.0,
        "fpr_pct": fpr * 100.0,
        "loc_mae_m": loc_mae,
        "false_dip_cm": max_false_dip_cm,
    }