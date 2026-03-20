# PRISM checkpoints

This package includes `checkpoint_utils.py` for saving and loading checkpoints during PRISM-style training.

## What is saved
Each `.pt` checkpoint can store:
- `model_state_dict`
- `optimizer_state_dict`
- `scheduler_state_dict` (optional)
- `epoch`
- `global_step`
- `config`
- `metrics`
- `scaler_stats`
- `extra_state`
- `saved_at`

## Recommended directory structure
```text
checkpoints/
├── best.pt
├── manifest.json
├── epoch_1_YYYYMMDD_HHMMSS.pt
├── epoch_5_YYYYMMDD_HHMMSS.pt
└── scaler_stats.npz
```

## Minimal usage
```python
from checkpoint_utils import save_checkpoint, load_checkpoint

# save
save_checkpoint(
    save_dir="./checkpoints",
    model=model,
    optimizer=optim,
    epoch=ep + 1,
    global_step=global_step,
    config=CONFIG,
    metrics={"train_mse": epoch_mse, "test_mse": avg_mse, "test_mae": avg_mae},
    scaler_stats={"min": scaler.min, "max": scaler.max},
    is_best=(avg_mse < best_mse),
)

# load
payload = load_checkpoint("./checkpoints/best.pt", model, optimizer=optim)
start_epoch = payload.get("epoch", 0)
```

## Suggested save points
- save every epoch if runs are short
- save every `k` epochs for long runs
- always save `best.pt` using validation/test criterion such as lowest normalized MSE

## Manifest file
`manifest.json` records saved checkpoints, epochs, flags such as `is_best`, and metric snapshots so you can track experiments without opening every `.pt` file.
