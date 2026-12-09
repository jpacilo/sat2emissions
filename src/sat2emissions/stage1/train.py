"""A plain PyTorch training loop with the champion's settings (no Lightning).

AdamW, learning rate 1e-4, weight decay 1e-4, batch 32, ReduceLROnPlateau (x0.1 after 5
flat epochs) and early stopping on validation loss (patience 20, min delta 1e-3); the
weights of the best validation epoch are kept. Validation and test metrics are computed
over the whole set at once, never averaged over batches.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from sat2emissions.config import (
    BATCH_SIZE,
    CLS_WEIGHT,
    HUBER_DELTA,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    REG_WEIGHT,
    WEIGHT_DECAY,
)
from sat2emissions.stage1.model import multitask_loss


@dataclass
class TrainConfig:
    lr: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    batch_size: int = BATCH_SIZE
    max_epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    min_delta: float = 1e-3
    cls_weight: float = CLS_WEIGHT
    reg_weight: float = REG_WEIGHT
    delta: float = HUBER_DELTA
    augment: bool = False  # random flips and 90-degree turns (off in the champion)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _augment(x: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    if torch.rand(1).item() < 0.5:
        x = x.flip(-2)
    return torch.rot90(x, int(torch.randint(4, (1,)).item()), dims=(-2, -1))


@torch.no_grad()
def predict(model, x: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    dev = next(model.parameters()).device
    model.eval()
    p_on, p_cf = [], []
    for s in range(0, len(x), batch_size):
        logit, cf = model(torch.from_numpy(x[s : s + batch_size]).to(dev))
        p_on.append(torch.sigmoid(logit).cpu().numpy())
        p_cf.append(cf.cpu().numpy())
    return np.concatenate(p_on), np.concatenate(p_cf)


@torch.no_grad()
def evaluate_loss(model, x, y_on, y_cf, cfg: TrainConfig, pos_weight: float) -> float:
    dev = next(model.parameters()).device
    model.eval()
    total, n = 0.0, 0
    for s in range(0, len(x), 256):
        xb = torch.from_numpy(x[s : s + 256]).to(dev)
        logit, cf = model(xb)
        loss, _, _ = multitask_loss(
            logit,
            cf,
            torch.from_numpy(y_on[s : s + 256]).to(dev),
            torch.from_numpy(y_cf[s : s + 256]).to(dev),
            pos_weight,
            cfg.cls_weight,
            cfg.reg_weight,
            cfg.delta,
        )
        total += loss.item() * len(xb)
        n += len(xb)
    return total / n


def fit(
    model, x_tr, on_tr, cf_tr, x_va, on_va, cf_va, cfg: TrainConfig, log=None, max_steps: int | None = None
) -> dict:
    """Train in place; restore the best-validation weights. Returns the history."""
    dev = device()
    model.to(dev)
    pos_weight = float((on_tr == 0).sum() / max((on_tr == 1).sum(), 1))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5)
    on_tr, cf_tr, on_va, cf_va = (a.astype(np.float32) for a in (on_tr, cf_tr, on_va, cf_va))
    best, best_state, wait, hist, steps = np.inf, None, 0, [], 0
    rng = np.random.default_rng(0)
    for epoch in range(cfg.max_epochs):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(x_tr))
        for s in range(0, len(order), cfg.batch_size):
            b = order[s : s + cfg.batch_size]
            xb = torch.from_numpy(x_tr[b]).to(dev)
            if cfg.augment:
                xb = _augment(xb)
            logit, cf = model(xb)
            loss, _, _ = multitask_loss(
                logit,
                cf,
                torch.from_numpy(on_tr[b]).to(dev),
                torch.from_numpy(cf_tr[b]).to(dev),
                pos_weight,
                cfg.cls_weight,
                cfg.reg_weight,
                cfg.delta,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            if max_steps and steps >= max_steps:
                return {"steps": steps, "seconds": time.time() - t0}
        val = evaluate_loss(model, x_va, on_va, cf_va, cfg, pos_weight)
        sched.step(val)
        hist.append(
            {"epoch": epoch, "val_loss": val, "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
        )
        if log:
            log.info(
                "epoch %3d  val_loss %.4f  lr %.0e  %.1fs",
                epoch,
                val,
                opt.param_groups[0]["lr"],
                time.time() - t0,
            )
        if val < best - cfg.min_delta:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return {
        "config": asdict(cfg),
        "pos_weight": pos_weight,
        "best_val_loss": best,
        "epochs": len(hist),
        "history": hist,
    }
