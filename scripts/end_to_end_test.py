#!/usr/bin/env python3
"""
PET帕金森病辅助诊断系统 - 端到端测试脚本
运行前请确保: PostgreSQL, Redis, Django, Celery Worker 已启动
"""

import sys
import os
import io
import time
import json
import requests
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

BACKEND_BASE = os.environ.get('BACKEND_URL', 'http://localhost:8000')
API_BASE = f"{BACKEND_BASE}/api"


def test_health():
    """测试健康检查接口"""
    print("\n" + "="*60)
    print("📋 测试1: 健康检查接口")
    print("="*60)
    try:
        r = requests.get(f"{API_BASE}/health/", timeout=5)
        r.raise_for_status()
        data = r.json()
        print(f"  ✅ 状态: {data['status']}")
        print(f"  ✅ 服务: {data['service']}")
        print(f"  ✅ 功能: {', '.join(data['features'])}")
        return True
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        print("  💡 请确保 Django 服务已启动: python manage.py runserver 8000")
        return False


def test_create_task():
    """测试创建分析任务（使用合成数据）"""
    print("\n" + "="*60)
    print("📋 测试2: 创建PET分析任务 (合成数据)")
    print("="*60)
    try:
        files = {'nifti_file': ('placeholder.nii.gz', b'placeholder', 'application/octet-stream')}
        data = {
            'generate_synthetic': True,
            'tracer_type': 'FDOPA',
            'patient_age': 65,
            'patient_gender': 'M',
            'patient_id': f'E2E_{int(time.time())}',
            'patient_name': '端到端测试患者',
        }
        r = requests.post(f"{API_BASE}/tasks/", files=files, data=data, timeout=30)
        r.raise_for_status()
        resp = r.json()
        task_id = resp['task_id']
        print(f"  ✅ 任务创建成功: {task_id}")
        print(f"  ✅ 消息: {resp['message']}")
        return task_id
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  详细错误: {e.response.text}")
        return None


def poll_task(task_id, timeout=300):
    """轮询任务直到完成"""
    print("\n" + "="*60)
    print("📋 测试3: 轮询任务执行状态 (超时5分钟)")
    print("="*60)
    start_time = time.time()
    last_status = None

    while time.time() - start_time < timeout:
        try:
            r = requests.get(f"{API_BASE}/tasks/{task_id}/", timeout=5)
            r.raise_for_status()
            task = r.json()
            status = task['status']

            if status != last_status:
                elapsed = int(time.time() - start_time)
                print(f"  [{elapsed:3d}s] 状态: {task['status_display']}")
                last_status = status

            if status == 'COMPLETED':
                print(f"  ✅ 任务完成! 总耗时: {int(time.time() - start_time)}秒")
                return task
            elif status == 'FAILED':
                print(f"  ❌ 任务失败!")
                print(f"  错误信息: {task.get('error_message', 'N/A')[:500]}")
                return None

            time.sleep(3)
        except Exception as e:
            print(f"  ⚠️  查询异常 (重试中): {e}")
            time.sleep(5)

    print(f"  ❌ 任务超时 (>{timeout}秒未完成)")
    return None


def validate_results(task):
    """验证分析结果完整性"""
    print("\n" + "="*60)
    print("📋 测试4: 验证动力学参数拟合结果")
    print("="*60)

    result = task.get('kinetic_result')
    if not result:
        print("  ❌ 没有 kinetic_result 数据")
        return False

    errors = []

    required_params = ['k1', 'k2', 'k3', 'k4', 'bpnd', 'r_squared']
    for p in required_params:
        v = result.get(p)
        if v is None:
            errors.append(f"缺失参数 {p}")
            continue
        if not isinstance(v, (int, float)):
            errors.append(f"参数 {p} 不是数值: {v}")

    print(f"\n  🎯 核心动力学参数:")
    print(f"  ┌─────────────────────────────────────┐")
    for p, unit in [('k1', 'mL/cm³/min'), ('k2', '1/min'),
                     ('k3', '1/min'), ('k4', '1/min'),
                     ('bpnd', ''), ('r_squared', '')]:
        v = result.get(p)
        if isinstance(v, (int, float)):
            marker = '✅'
            if p == 'r_squared' and v < 0.8:
                marker = '⚠️'
                errors.append(f"R²过低: {v:.4f} < 0.8")
            if p == 'bpnd' and (v < 0.1 or v > 10):
                marker = '⚠️'
            print(f"  │  {p.upper():8s} = {v:10.5f} {unit:12s} {marker} │")
        else:
            print(f"  │  {p.upper():8s} = {str(v):>10s} {unit:12s} ❌ │")
    print(f"  └─────────────────────────────────────┘")

    z = result.get('bpnd_zscore')
    if z is not None:
        print(f"\n  📊 BPND Z-score: {z:.3f}")
        if z > -1.0:
            print("  ✅ Z-score 在正常范围内")
        elif z > -2.0:
            print("  ⚠️  轻度降低 (演示数据使用了模拟PD参数)")
        else:
            print("  🔴 显著降低")
    else:
        errors.append("BPND Z-score 未计算")

    fd = result.get('fitting_data_json', {})
    for k in ['time_points', 'striatum_tac', 'fitted_tac', 'reference_tac']:
        if k not in fd:
            errors.append(f"缺失 fitting_data_json.{k}")

    if fd:
        n_frames = len(fd.get('time_points', []))
        print(f"  📈 TAC数据帧数: {n_frames}")

    if errors:
        print(f"\n  ⚠️  发现 {len(errors)} 个问题:")
        for e in errors:
            print(f"    - {e}")
        return False
    return True


def test_diagnostic_summary(task):
    """测试诊断摘要API"""
    print("\n" + "="*60)
    print("📋 测试5: 诊断摘要API")
    print("="*60)

    result_id = task['kinetic_result']['id']
    try:
        r = requests.get(f"{API_BASE}/results/{result_id}/diagnostic-summary/", timeout=10)
        r.raise_for_status()
        data = r.json()
        summary = data['summary']

        print(f"  ✅ 总体评估: {summary['overall_assessment']}")
        print(f"  ✅ BPND等级: {summary['bpnd_level']}")
        print(f"  ✅ 拟合质量: {summary['r2_quality']}")
        print(f"  ✅ 临床建议: {len(summary['clinical_recommendations'])} 条")
        for i, rec in enumerate(summary['clinical_recommendations'], 1):
            print(f"     {i}. [{rec['level'].upper()}] {rec['content'][:60]}...")
        return True
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        return False


def test_download_report(task_id):
    """测试PDF报告下载"""
    print("\n" + "="*60)
    print("📋 测试6: PDF诊断报告下载")
    print("="*60)
    try:
        r = requests.get(f"{API_BASE}/tasks/{task_id}/download-report/", timeout=60, stream=True)
        r.raise_for_status()

        content_type = r.headers.get('Content-Type', '')
        if 'pdf' not in content_type.lower():
            print(f"  ⚠️  Content-Type 不是PDF: {content_type}")

        size = 0
        save_path = Path(__file__).parent / f"test_report_{task_id[:8]}.pdf"
        with open(save_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    size += len(chunk)

        if size < 10_000:
            print(f"  ❌ PDF过小: {size} 字节 (可能有问题)")
            return False

        print(f"  ✅ PDF下载成功")
        print(f"  ✅ 文件大小: {size/1024:.1f} KB")
        print(f"  ✅ 保存路径: {save_path}")
        return True
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        return False


def test_stats_api():
    """测试统计接口"""
    print("\n" + "="*60)
    print("📋 测试7: 系统统计API")
    print("="*60)
    try:
        r = requests.get(f"{API_BASE}/tasks/stats/", timeout=5)
        r.raise_for_status()
        d = r.json()
        print(f"  ✅ 总任务数: {d['total_tasks']}")
        print(f"  ✅ 今日任务: {d['tasks_today']}")
        print(f"  ✅ 已完成/失败/处理中: {d['completed']}/{d['failed']}/{d['processing']}")
        print(f"  ✅ 平均BPND: {d.get('average_bpnd', 'N/A')}")
        print(f"  ✅ 平均R²: {d.get('average_r_squared', 'N/A')}")
        return True
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        return False


def main():
    print("\n" + "#"*60)
    print("#" + " "*10 + "PET诊断系统端到端测试" + " "*18 + "#")
    print("#"*60)

    results = {}

    results['health'] = test_health()

    task_id = test_create_task()
    if not task_id:
        print("\n❌ 无法创建任务，终止测试")
        return 1
    results['create_task'] = True

    task = poll_task(task_id)
    if not task:
        results['poll_task'] = False
    else:
        results['poll_task'] = True
        results['validate'] = validate_results(task)
        results['diagnostic'] = test_diagnostic_summary(task)

    results['report'] = test_download_report(task_id)
    results['stats'] = test_stats_api()

    print("\n" + "="*60)
    print("🏁 测试总结")
    print("="*60)
    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, ok in results.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}: {name}")

    print(f"\n  总通过率: {passed}/{total} ({passed*100//total}%)")

    if passed == total:
        print("\n🎉  全部测试通过！系统运行正常！")
        return 0
    else:
        print(f"\n⚠️  {total - passed} 个测试失败，请检查服务状态")
        return 1


if __name__ == '__main__':
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("\n\n⚠️  测试被用户中断")
        exit_code = 130

    print("\n按回车键退出...")
    input()
    sys.exit(exit_code)
