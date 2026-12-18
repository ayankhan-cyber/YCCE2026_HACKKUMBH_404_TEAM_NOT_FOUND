# ED-03 Braille Buddy — AI/ML Environment Setup (Member 3)

## Target Environment
- **Branch**: `member-3-model`
- **OS**: Windows x64
- **Python**: `3.14.11` (`C:\Users\Dell\AppData\Local\Python\pythoncore-3.14-64\python.exe`)
- **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU (Blackwell `sm_120`, 8151 MiB VRAM)
- **Driver**: `592.02` (driver-reported CUDA `13.1`; local CUDA toolkit `nvcc` is not required because PyTorch bundles CUDA `13.0` runtime libraries)
- **PyTorch Wheel Index**: `https://download.pytorch.org/whl/cu130` (`torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, includes `sm_120` kernels)

## Reproduce Environment From Scratch
1. Create the isolated virtual environment inside the repository root:
   ```powershell
   C:\Users\Dell\AppData\Local\Python\pythoncore-3.14-64\python.exe -m venv .venv
   ```
2. Install pinned dependencies (using `uv` or `pip`):
   ```powershell
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```
   Or with `pip`:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Activation
- **PowerShell**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Command Prompt (`cmd.exe`)**:
  ```bat
  .\.venv\Scripts\activate.bat
  ```

## Verification Commands
1. Check dependency integrity:
   ```powershell
   .\.venv\Scripts\python.exe -m pip check
   ```
2. Verify package imports and CUDA execution on RTX 5050 (`sm_120`):
   ```powershell
   @'
   import gc, torch, torchvision, numpy, cv2, PIL, scipy, sklearn, matplotlib, tqdm, pytest, albumentations
   print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "Available:", torch.cuda.is_available())
   print("Device:", torch.cuda.get_device_name(0), "Cap:", torch.cuda.get_device_capability(0))
   print("Arches:", torch.cuda.get_arch_list())
   a = torch.randn((1024, 1024), device="cuda:0")
   b = torch.randn((1024, 1024), device="cuda:0")
   c = torch.matmul(a, b)
   torch.cuda.synchronize()
   print("Matmul sum:", float(c.sum().item()))
   del a, b, c
   gc.collect()
   torch.cuda.empty_cache()
   '@ | .\.venv\Scripts\python.exe -
   ```
