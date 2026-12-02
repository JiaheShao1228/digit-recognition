@echo off
cd /d "%~dp0"
py -3.11 -c "import cv2, tkinter, PIL, pygrabber, rapidocr_onnxruntime" >nul 2>&1
if errorlevel 1 (
    py -3.11 -m pip install -r requirements.txt
    if errorlevel 1 (pause & exit /b 1)
)
py -3.11 ocr_camera.py
if errorlevel 1 pause
