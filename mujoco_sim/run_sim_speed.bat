@echo off
chcp 936
cd /d "%~dp0"
echo 选择仿真速度（数值越小动作越慢）：
echo   1 = 快   (--speed 0.20)
echo   2 = 标准 (--speed 0.10)
echo   3 = 慢   (--speed 0.04)
set /p choice=请输入 1 / 2 / 3 后回车：
if "%choice%"=="1" set speed=0.20
if "%choice%"=="2" set speed=0.10
if "%choice%"=="3" set speed=0.04
if not defined speed (
    echo 输入无效，按标准速度运行。
    set speed=0.10
)
..\mujoco_sim_venv\Scripts\python.exe run_sim.py --speed %speed% %*
pause
