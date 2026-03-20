# PRISM dependency versions

These versions were chosen to match the uploaded notebook's API usage and a modern compatible stack.

## Recommended environment
- Python: **3.12.7**
- numpy: **2.3.5**
- pandas: **2.2.3**
- matplotlib: **3.10.8**
- torch: **2.10.0**

## Notes
- The notebook only imports standard-library modules plus `numpy`, `pandas`, `matplotlib`, and `torch`.
- If you train on GPU, install the matching CUDA build of PyTorch from the official PyTorch selector while keeping the same major/minor torch version.
- If you prefer stricter reproducibility, create a virtual environment and install exactly from `requirements.txt`.
