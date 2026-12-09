@echo off
cd /d "%~dp0"
..\mujoco_sim_venv\Scripts\python.exe run_sim.py --headless %*
pause
