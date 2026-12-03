# CUDA environment and package list

Use one isolated environment for the B40 production run and the RTX 5090
two-epoch smoke run. Both GPUs are Blackwell-family hardware, so use a PyTorch
wheel built with CUDA 12.8 or newer. The bundle defaults to the conservative
CUDA 12.8 environment below; it does not require a system CUDA toolkit because
the PyTorch wheel carries its CUDA runtime.

## Required system environment

- Linux x86_64.
- NVIDIA B40 or RTX 5090 visible through `nvidia-smi`.
- A sufficiently recent NVIDIA driver for the installed CUDA 12.8 PyTorch
  wheel.
- Python 3.12 with `venv` support.
- `unzip`, `tar`, and enough space in the assigned user/project directories.
- No root or `sudo` access is required.

## Python environment: `har-phase32-cu128`

| Package | Version | Purpose |
| --- | --- | --- |
| Python | 3.12 | Supports the pinned scientific stack and CUDA wheel |
| PyTorch | 2.7.1, CUDA 12.8 wheel | Blackwell GPU training and inference |
| NumPy | 2.5.0 | Array and NPZ artifacts |
| pandas | 3.0.3 | Stream-reporting utilities |
| SciPy | 1.18.0 | Scientific metrics support |
| scikit-learn | 1.9.0 | Evaluation metrics |
| Matplotlib | 3.11.0 | Imported by evaluation utilities |
| JupyterLab | >=4.4,<5 | Optional notebook interface |
| ipykernel | >=6.29,<8 | CUDA notebook kernel |

The Phase 32 path does not require torchvision, torchaudio, transformers,
OpenCV, or video codecs.

PyTorch 2.7 was the first stable release with packaged CUDA 12.8 Blackwell
support. NVIDIA lists CUDA 12.8 as the first toolkit support for Blackwell.
See the [PyTorch 2.7 release](https://pytorch.org/blog/pytorch-2-7/) and the
[NVIDIA CUDA architecture matrix](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html).

## Installation

After extracting the outer ZIP, run from the assigned project directory:

```sh
cd /lustre/nvwulf/home/fangao/zach/har_hpc
bash setup_environment.sh
```

The script creates `/lustre/nvwulf/home/fangao/zach/har_hpc/.venv`, installs
the CUDA 12.8 PyTorch wheel and the packages above, and then runs a CUDA
verification. To use a different Python 3.12 executable:

```sh
HAR_HPC_BASE_PYTHON=/path/to/python3.12 bash setup_environment.sh
```

After installation, the environment check must report the expected GPU and a
CUDA architecture list containing the device architecture:

```sh
/lustre/nvwulf/home/fangao/zach/har_hpc/.venv/bin/python \
  /lustre/nvwulf/home/fangao/zach/har_hpc/repo/scripts/check_cuda_environment.py
```

Launch the notebook from the project environment without registering a global
user kernel:

```sh
/lustre/nvwulf/home/fangao/zach/har_hpc/.venv/bin/jupyter lab \
  /lustre/nvwulf/home/fangao/zach/main.ipynb
```
