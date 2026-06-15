# 帕金森病 PET 放射性示踪剂动力学辅助诊断系统

基于 Django + DRF + Celery 后端，React 前端的 PET 动力学建模辅助诊断 API 系统。

## 🎯 功能特性

- ✅ **4D NIfTI PET数据处理**：自动读取动态PET扫描序列（支持合成数据用于演示）
- ✅ **纹状体TAC曲线自动提取**：自动识别纹状体（左右尾状核、壳核）与小脑参考区域
- ✅ **两组织房室模型 (2TCM)**：完整实现K₁, k₂, k₃, k₄ + BPND参数估计
- ✅ **PyTorch自动微分加速**：利用 autograd 计算雅可比矩阵，加速 Levenberg-Marquardt 非线性拟合
- ✅ **多起点全局优化**：8起点随机初始化策略避免局部最优
- ✅ **参考人群Z-score分析**：按年龄、性别匹配正常人群数据
- ✅ **PDF诊断报告生成**：含TAC拟合曲线图、参数表、Z-score可视化
- ✅ **React可视化前端**：数据概览、上传分析、任务监控、结果展示、报告下载
- ✅ **Celery异步任务队列**：支持大规模并发处理

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        React 前端 (3000)                     │
│  Dashboard | Upload | Task List | Task Detail | Patient Mgmt │
└─────────────────────────────┬───────────────────────────────┘
                              │ HTTP/REST API
┌─────────────────────────────▼───────────────────────────────┐
│                    Django + DRF 后端 (8000)                  │
│  PETTask API | KineticResult API | 报告下载 | 诊断摘要      │
└────────┬───────────────────────────┬────────────────────────┘
         │                           │
   ┌─────▼─────┐              ┌──────▼──────┐
   │ PostgreSQL│              │   Celery    │────→ Redis Broker
   │  (5432)   │              │ Task Worker │
   └───────────┘              └──────┬──────┘
                                     │
                    ┌────────────────┼────────────────┐
                    ▼                ▼                ▼
              PET处理模块      2TCM拟合模块      PDF报告模块
          (NIfTI→TAC提取)  (PyTorch + LM算法)   (曲线+参数+Z-score)
```

---

## 📂 项目结构

```
031/
├── backend/                          # Django 后端
│   ├── manage.py
│   ├── requirements.txt
│   ├── pet_project/                  # Django项目配置
│   │   ├── settings.py               # 数据库/Redis/Celery配置
│   │   ├── celery.py                 # Celery配置
│   │   ├── urls.py
│   │   └── wsgi.py
│   └── pet_analysis/                 # 核心应用
│       ├── models.py                 # PatientInfo/PETTask/KineticResult
│       ├── serializers.py            # DRF序列化器
│       ├── views.py                  # API视图
│       ├── urls.py                   # API路由
│       ├── tasks.py                  # Celery异步任务
│       ├── admin.py
│       ├── processing/
│       │   └── pet_processing.py     # NIfTI读取 + TAC提取
│       ├── kinetic/
│       │   ├── kinetic_model.py      # 2TCM + LM拟合 + PyTorch
│       │   └── reference_data.py     # 参考人群数据 + Z-score
│       └── reports/
│           └── pdf_generator.py      # PDF报告 + 图表生成
│
└── frontend/                         # React 前端
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx                   # 主布局 + 路由
        ├── services/
        │   └── api.js                # Axios API封装
        ├── store/
        │   └── appStore.js           # Zustand状态管理
        ├── styles/
        │   └── global.css            # 全局样式
        └── pages/
            ├── DashboardPage.jsx     # 数据概览
            ├── UploadPage.jsx        # 分步上传分析
            ├── TaskListPage.jsx      # 任务列表
            ├── TaskDetailPage.jsx    # 任务详情 + 结果可视化
            └── PatientListPage.jsx   # 患者管理
```

---

## 🚀 快速开始

### 1. 环境要求

- Python ≥ 3.9
- Node.js ≥ 18
- PostgreSQL ≥ 13
- Redis ≥ 6
- (推荐) CUDA 11.8+ (PyTorch GPU加速)

### 2. 一键启动 (Windows)

```bash
# ========== 后端 ==========
cd backend

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 初始化数据库 (先确保PostgreSQL已启动并创建数据库)
# CREATE DATABASE pet_diagnosis;
python manage.py makemigrations pet_analysis
python manage.py migrate

# 创建超级用户
python manage.py createsuperuser

# 初始化参考人群数据库
python manage.py shell -c "from pet_analysis.kinetic.reference_data import initialize_reference_database; initialize_reference_database()"

# 启动Django服务 (终端1)
python manage.py runserver 0.0.0.0:8000

# 启动Celery Worker (终端2)
celery -A pet_project worker -l info -P gevent --concurrency=4

# 启动Celery Beat (可选, 终端3)
celery -A pet_project beat -l info


# ========== 前端 ==========
cd frontend

# 安装依赖
npm install

# 启动开发服务器
npm run dev
# 访问 http://localhost:3000
```

### 3. 使用 Docker Compose (推荐)

```bash
# 启动全部服务
docker-compose up -d

# 查看日志
docker-compose logs -f backend worker frontend
```

---

## 📊 核心算法原理

### 两组织房室模型 (2TCM)

PET动力学建模的标准模型，描述示踪剂在脑组织中的转运：

**微分方程组：**
```
dC₁/dt = K₁·Cp - (k₂+k₃)·C₁ + k₄·C₂
dC₂/dt = k₃·C₁ - k₄·C₂
Ct(t) = (1-Vb)·(C₁+C₂) + Vb·Cp(t)
```

| 参数 | 生理意义 | 典型值范围 |
|------|---------|-----------|
| **K₁** | 血浆→脑组织转运速率 | 0.05 - 0.3 mL/cm³/min |
| **k₂** | 脑组织→血浆转运速率 | 0.02 - 0.2 1/min |
| **k₃** | 特异性结合速率常数 | 0.005 - 0.1 1/min |
| **k₄** | 受体解离速率常数 | 0.0005 - 0.02 1/min |
| **BPND** | 结合潜力 = k₃/k₄ | FDOPA: 2.0 - 4.0 |

### Levenberg-Marquardt 拟合算法

- 非线性最小二乘的经典算法（梯度下降 + 高斯牛顿的混合）
- **关键创新**：使用 **PyTorch autograd** 自动计算雅可比矩阵 J
- 避免了手动推导复杂模型的偏导数，开发效率提升显著
- 可直接在 GPU 上执行矩阵运算，大规模参数拟合速度提升 10-50x

```
J = ∂f(θ)/∂θ   # PyTorch autograd 自动计算
Δθ = (JᵀJ + λ·diag(JᵀJ))⁻¹ · Jᵀ·r
λ 自适应调节（下降成功→减小，失败→增大）
```

### Z-score 分析

```
Z = (参数值 - 同龄同性别参考均值) / 参考标准差
```

| Z-score范围 | 临床意义 |
|------------|---------|
| Z > -1.0   | ✅ 正常范围 |
| -2.0 < Z ≤ -1.0 | ⚠️ 轻度降低，建议随访 |
| -2.5 < Z ≤ -2.0 | 🟠 中度降低，提示多巴胺功能受损 |
| Z ≤ -2.5   | 🔴 显著降低，高度提示帕金森病 |

---

## 🔌 API 接口文档

### 1. 健康检查
```
GET /api/health/
→ { status: "ok", service: "PET Parkinson Diagnosis API" }
```

### 2. 创建PET分析任务
```
POST /api/tasks/
Content-Type: multipart/form-data

参数:
  nifti_file: FILE (.nii/.nii.gz)    # 4D PET图像
  generate_synthetic: bool = false   # true则使用合成数据(无需上传)
  tracer_type: FDOPA|CFT|DTBZ|...    # 示踪剂类型
  patient_id / patient_name          # 患者信息
  patient_age / patient_gender       # 用于Z-score匹配

返回: 201 Created
{
  "message": "任务已创建并提交处理",
  "task_id": "uuid...",
  "task": { ...PETTask对象... }
}
```

### 3. 查询任务列表
```
GET /api/tasks/?status=COMPLETED&tracer_type=FDOPA&page=1&page_size=10
→ { count, results: [PETTask...] }
```

### 4. 查询单个任务
```
GET /api/tasks/{task_id}/
→ PETTaskDetail (含嵌套KineticResult)
```

### 5. 诊断摘要 (含临床建议)
```
GET /api/results/{result_id}/diagnostic-summary/
→ {
    summary: {
      overall_assessment: "...",
      parameters: { K1, k2, k3, k4, BPND, R² },
      tac_data: { time_points, striatum_tac, fitted_tac, ... },
      z_scores: { bpnd_zscore, k1_zscore, ... },
      clinical_recommendations: [...]
    }
  }
```

### 6. 下载PDF报告
```
GET /api/tasks/{task_id}/download-report/
→ application/pdf 附件下载
```

### 7. 重试任务
```
POST /api/tasks/{task_id}/retry/
```

### 8. 系统统计
```
GET /api/tasks/stats/
→ { total_tasks, tasks_today, by_status, by_tracer, average_bpnd, average_r_squared }
```

### 9. 初始化参考数据
```
POST /api/init-reference/
```

---

## 📝 使用示例

### Python API 调用示例
```python
import requests

BASE = "http://localhost:8000/api"

# 方式1: 使用合成数据快速演示
resp = requests.post(f"{BASE}/tasks/", data={
    "generate_synthetic": True,
    "tracer_type": "FDOPA",
    "patient_age": 65,
    "patient_gender": "M",
    "patient_id": "TEST001",
    "patient_name": "测试患者",
})
task_id = resp.json()["task_id"]
print(f"任务ID: {task_id}")

# 轮询等待完成
import time
for i in range(60):
    task = requests.get(f"{BASE}/tasks/{task_id}/").json()
    print(f"[{i*3}s] 状态: {task['status_display']}")
    if task["status"] == "COMPLETED":
        result = task["kinetic_result"]
        print(f"""
✅ 分析完成!
━━━━━━━━━━━━━━━━━━━━━
  BPND  = {result['bpnd']:.4f}    (Z = {result.get('bpnd_zscore', 'N/A')})
  R²    = {result['r_squared']:.4f}
  K₁    = {result['k1']:.4f}
  k₂    = {result['k2']:.4f}
  k₃    = {result['k3']:.5f}
  k₄    = {result['k4']:.5f}
━━━━━━━━━━━━━━━━━━━━━""")
        break
    elif task["status"] == "FAILED":
        print(f"❌ 失败: {task['error_message']}")
        break
    time.sleep(3)

# 下载PDF报告
with open("pet_report.pdf", "wb") as f:
    r = requests.get(f"{BASE}/tasks/{task_id}/download-report/", stream=True)
    for chunk in r.iter_content(chunk_size=8192):
        f.write(chunk)
print("报告已保存: pet_report.pdf")
```

---

## 🧪 演示步骤

1. 启动后端、Worker、前端（见快速开始）
2. 打开 http://localhost:3000
3. 点击左侧"上传分析"
4. **勾选"使用系统生成的测试数据"** → 下一步
5. 填写患者信息（年龄65，性别男，示踪剂FDOPA）→ 下一步
6. 提交分析
7. 查看任务详情，等待30-60秒
8. 查看可视化结果：TAC拟合曲线、参数、Z-score、临床建议
9. 点击"下载PDF报告"保存完整报告

---

## 🔧 配置说明

### 环境变量 (backend/.env)
```env
DJANGO_DEBUG=True
DJANGO_SECRET_KEY=your-secret-key
POSTGRES_DB=pet_diagnosis
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0
```

### 自定义参考人群数据
编辑 `backend/pet_analysis/kinetic/reference_data.py` 中的 `REFERENCE_DATASETS` 字典，或通过 Admin 后台直接管理 `ReferencePopulation` 表。

---

## 📄 License

仅用于学术研究和临床辅助诊断参考，不替代专业医学诊断。
