@echo off
cd /d %~dp0
set PY=%~dp0ComfyUI_windows_portable\python_embeded\python.exe
if not exist "%PY%" (
  echo ComfyUI is not installed yet. Run install.bat first.
  pause
  exit /b
)
"%PY%" -s "%~dp0monsterforge_pc.py"
pause
