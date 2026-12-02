@echo off
where cl >nul 2>nul
if errorlevel 1 (
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    ) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    )
)

where nvcc >nul 2>nul
if errorlevel 1 (
    echo [ERROR] nvcc not found in PATH. Install NVIDIA CUDA Toolkit or run on Google Colab.
    exit /b 1
)

nvcc -O3 spmv_csr.cu -lcusparse -o spmv_csr.exe
if errorlevel 1 (
    echo [ERROR] Compilation failed.
    exit /b 1
)

echo [OK] Built spmv_csr.exe. Running benchmarks...
spmv_csr.exe
