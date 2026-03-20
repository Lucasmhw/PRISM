#!/usr/bin/env python3
"""Checkpoint helpers for the PRISM notebook/model family."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import torch


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def save_checkpoint(
    save_dir: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    global_step: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    scaler_stats: Optional[Dict[str, np.ndarray]] = None,
    extra_state: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
    filename: Optional[str] = None,
) -> str:
    ensure_dir(save_dir)
    if filename is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"epoch_{epoch if epoch is not None else 'na'}_{stamp}.pt"

    ckpt_path = os.path.join(save_dir, filename)
    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None,
        "config": config,
        "metrics": metrics,
        "scaler_stats": scaler_stats,
        "extra_state": extra_state,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    torch.save(payload, ckpt_path)

    manifest_path = os.path.join(save_dir, "manifest.json")
    manifest = []
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    record = {
        "file": filename,
        "epoch": epoch,
        "global_step": global_step,
        "is_best": bool(is_best),
        "saved_at": payload["saved_at"],
        "metrics": _to_serializable(metrics),
        "config_excerpt": _to_serializable(config),
    }
    manifest.append(record)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if is_best:
        best_path = os.path.join(save_dir, "best.pt")
        torch.save(payload, best_path)

    return ckpt_path


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(payload["model_state_dict"], strict=strict)

    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return payload


def save_scaler_stats_npz(save_dir: str, scaler_min: np.ndarray, scaler_max: np.ndarray) -> str:
    ensure_dir(save_dir)
    out = os.path.join(save_dir, "scaler_stats.npz")
    np.savez_compressed(out, scaler_min=scaler_min, scaler_max=scaler_max)
    return out


if __name__ == "__main__":
    print("Import save_checkpoint/load_checkpoint from this file inside your training script.")
