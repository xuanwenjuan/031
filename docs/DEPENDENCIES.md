# 依赖说明

## 后端 Python 依赖

| 包名 | 版本 | 用途 |
|------|------|------|
| **Django** | 4.2+ | Web框架核心 |
| **djangorestframework (DRF)** | 3.14+ | RESTful API 框架 |
| **django-cors-headers** | 4.2+ | 跨域支持（前后端分离） |
| **Celery** | 5.3+ | 分布式异步任务队列 |
| **Redis** | 5.0+ | Celery Broker + 结果后端 |
| **psycopg2-binary** | 2.9+ | PostgreSQL 数据库驱动 |
| **nibabel** | 5.1+ | 医学影像格式 NIfTI 读写 |
| **numpy / scipy** | >= 1.24 | 科学计算、数值积分、矩阵运算 |
| **torch (PyTorch)** | 2.0+ | 自动微分加速雅可比矩阵计算 |
| **matplotlib** | 3.7+ | TAC拟合曲线、Z-score可视化 |
| **reportlab** | 4.0+ | PDF报告生成 |
| **django-filter** | 23.2+ | API过滤器 |

## 前端 Node.js 依赖

| 包名 | 版本 | 用途 |
|------|------|------|
| **React** | 18.2+ | UI框架核心 |
| **antd** | 5.12+ | Ant Design 企业级UI组件库 |
| **react-router-dom** | 6.20+ | 单页路由 |
| **axios** | 1.6+ | HTTP API 调用 |
| **recharts** | 2.10+ | TAC曲线、Z-score图表 |
| **dayjs** | 1.11+ | 日期时间处理 |
| **zustand** | 4.4+ | 轻量级状态管理 |
| **Vite** | 5.0+ | 快速构建工具 |
