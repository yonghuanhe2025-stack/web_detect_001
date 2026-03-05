@echo off
cd /d %~dp0

call C:\ProgramData\Miniconda3\Scripts\activate.bat web_detect

echo ===== START =====
python main.py

echo ===== END =====
pause