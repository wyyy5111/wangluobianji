@echo off
chcp 65001 >nul
echo ============================================================
echo 启动NewsAI_Analyzer API服务
echo ============================================================
cd /d "%~dp0"
python main.py api
pause