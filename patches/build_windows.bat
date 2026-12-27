@echo off
REM Run in an "x64 Native Tools Command Prompt", with your ComfyUI venv activated,
REM from inside custom_nodes\ComfyUI-Direct3D-V3 (patch already applied).
if "%VIRTUAL_ENV%"=="" (echo Activate the venv first & exit /b 1)
set "ROCM_HOME=%VIRTUAL_ENV%\Lib\site-packages\_rocm_sdk_devel"
set "ROCM_PATH=%ROCM_HOME%"
set "HIP_PATH=%ROCM_HOME%"
set "PATH=%ROCM_HOME%\bin;%ROCM_HOME%\lib\llvm\bin;%PATH%"
set "CXX=%ROCM_HOME%\lib\llvm\bin\clang-cl.exe"
set "HIP_DEVICE_LIB_PATH=%ROCM_HOME%\lib\llvm\amdgcn\bitcode"
set PYTORCH_ROCM_ARCH=gfx1201
set TORCH_CUDA_ARCH_LIST=8.0
set DISTUTILS_USE_SDK=1
python third_party\build_wheels.py || exit /b 1
python install.py || exit /b 1
python -c "import torch, cudavoxelize, fillhole_cpp; print(\"EXTENSIONS OK\")"
