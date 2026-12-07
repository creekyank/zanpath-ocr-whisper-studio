@echo off
cd /d %~dp0
python zanpath_ocr_whisper_pro.py
if errorlevel 1 pause
