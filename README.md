# Windows 数字识别

用摄像头或屏幕上的已有预览实时识别数字。支持单行和多行，以及小数点和千位分隔符。程序使用 Tkinter、OpenCV 和 RapidOCR。

## 演示视频

[观看 Windows 数字识别演示（MP4）](./demo-web.mp4)

## 运行

在 Windows 上安装 Python 3.11，双击“启动数字识别.cmd”。也可以从项目目录运行：

    py -3.11 -m pip install -r requirements.txt
    py -3.11 ocr_camera.py

在窗口内选择“直接打开 USB 摄像头”或“读取现有预览”，然后把识别区域对准数字。程序入口是 ocr_camera.py。
