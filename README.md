# PRISM support files

This folder was generated from the uploaded `PRISM1.ipynb` notebook and contains:

- `preprocess_prism.py`: standalone preprocessing script aligned with the notebook's data flow
- `requirements.txt`: pinned package versions
- `dependency_versions.md`: version notes
- `checkpoint_utils.py`: save/load checkpoint helpers
- `CHECKPOINTS.md`: checkpoint structure and usage notes

## Preprocessing example
```bash
python preprocess_prism.py \
  --data_dir /path/to/csvs \
  --file_glob "*.csv" \
  --output_dir /path/to/processed \
  --pred_len 96 \
  --context_len 192 \
  --denoise_method ma \
  --denoise_ma_window 5
```

## Saved preprocessing artifacts
For each source CSV, the script creates:
- `processed_arrays.npz`
- `scaler_stats.npz`
- `metadata.json`
- `series_columns.json`

## Important caveat
The uploaded notebook contains several blank hyperparameter placeholders and truncated loss-related lines. These support files therefore focus on the parts that can be recovered with high confidence from the notebook: data preprocessing, package dependencies, and checkpoint management.
