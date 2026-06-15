@echo off
chcp 65001 >nul
echo ========================================
echo   PET帕金森病辅助诊断系统 - 一键启动脚本 (Windows)
echo ========================================
echo.

echo [1/4] 检查 Python...
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ 未找到 Python，请先安装 Python 3.9+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo ✅ Python OK
python --version

echo.
echo [2/4] 启动后端 (端口 8000)...
cd /d "%~dp0backend"

if not exist venv (
    echo   创建虚拟环境...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo   安装依赖...
pip install -r requirements.txt

echo   执行数据库迁移...
python manage.py makemigrations pet_analysis --noinput 2>nul
python manage.py migrate --noinput

echo   初始化参考数据...
python manage.py shell -c "from pet_analysis.kinetic.reference_data import initialize_reference_database; initialize_reference_database()"

echo.
echo   正在启动 Django 后端...
start "PET Backend" cmd /k "cd /d %~dp0backend && call venv\Scripts\activate.bat && python manage.py runserver 0.0.0.0:8000"

echo.
echo [3/4] 启动 Celery Worker...
echo   请确保已安装 Redis (默认 localhost:6379)
start "PET Celery Worker" cmd /k "cd /d %~dp0backend && call venv\Scripts\activate.bat && celery -A pet_project worker -l info -P gevent --concurrency=4"

echo.
echo [4/4] 启动前端 (端口 3000)...
cd /d "%~dp0frontend"

where node >nul 2>&1
if %errorlevel% neq 0 (
    echo ⚠️  未找到 Node.js，请安装后手动运行前端
    echo 下载地址: https://nodejs.org/
) else (
    echo   检查 node_modules...
    if not exist node_modules (
        echo   安装 npm 依赖 (首次可能需要几分钟)...
        call npm install
    )
    echo   正在启动 React 前端...
    start "PET Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"
)

echo.
echo ========================================
echo   🚀 系统启动完成！
echo ========================================
echo.
echo   前端地址:  http://localhost:3000
echo   后端API:   http://localhost:8000/api/health/
echo   Admin后台: http://localhost:8000/admin/
echo   API文档:   http://localhost:8000/api/
echo.
echo   ⚠️  请确保以下服务正在运行:
echo   1. PostgreSQL (默认 localhost:5432)
echo   2. Redis      (默认 localhost:6379)
echo.
echo   💡 快速演示:
echo   打开前端 → 上传分析 → 勾选"使用系统生成的测试数据"
echo.
pause
