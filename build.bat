@echo off
setlocal
cd /d "%~dp0"

if not exist build mkdir build

echo Building CUDA diagnostics...
nvcc -O2 -arch=sm_89 cuda\device_test.cu -o build\device_test.exe
if errorlevel 1 goto failed

echo Building baseline benchmark...
nvcc -O3 -arch=sm_89 -Xcompiler "/O2" cuda\vector_search.cu -o build\vector_search.exe
if errorlevel 1 goto failed

echo Building advanced benchmark...
nvcc -O3 -arch=sm_89 -Xcompiler "/O2" cuda\vector_search_v2.cu -o build\vector_search_v2.exe
if errorlevel 1 goto failed

echo Building CUDA V1 DLL...
nvcc -O3 -arch=sm_89 -shared -Xcompiler "/O2" cuda\search_engine.cu -o build\search_engine.dll
if errorlevel 1 goto failed

echo Building CUDA V2 DLL...
nvcc -O3 -arch=sm_89 -shared -Xcompiler "/O2" cuda\search_engine_v2.cu -o build\search_engine_v2.dll
if errorlevel 1 goto failed

echo.
echo ALL CUDA TARGETS BUILT SUCCESSFULLY
exit /b 0

:failed
echo CUDA BUILD FAILED
exit /b 1