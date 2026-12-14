@echo off
setlocal
if "%~3"=="" (
    echo Usage: QwenDashboard.cmd trunk.gguf table.gguf tokenizer_directory
    exit /b 2
)
set OPENBLAS_NUM_THREADS=1
set PYTHONUTF8=1
set "python=python"
if exist "%~dp0env\Scripts\python.exe" set "python=%~dp0env\Scripts\python.exe"
echo Open http://127.0.0.1:8766 when the server is ready
"%python%" "%~dp0server.py" --qwen "%~f1" "%~f2" "%~f3" --port 8766 --threads 4
