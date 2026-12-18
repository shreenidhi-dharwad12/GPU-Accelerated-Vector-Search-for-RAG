@echo off
setlocal
cd /d "%~dp0"

if not exist benchmarks mkdir benchmarks

for %%N in (1000 10000 100000 1000000) do (
    echo Running benchmark for %%N vectors...
    build\vector_search_v2.exe %%N > benchmarks\benchmark_v2_%%N.txt 2>&1
    if errorlevel 1 goto failed
    type benchmarks\benchmark_v2_%%N.txt
)

echo.
echo ALL BENCHMARKS COMPLETED
exit /b 0

:failed
echo BENCHMARK VALIDATION FAILED
exit /b 1