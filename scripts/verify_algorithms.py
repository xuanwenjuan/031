#!/usr/bin/env python3
"""
快速验证核心算法模块 - 无需启动Django/Celery

直接测试:
1. PET TAC曲线提取
2. 2TCM模型拟合 (PyTorch + LM)
3. Z-score计算
4. PDF报告生成
"""

import os
import sys
import io
import tempfile
import traceback
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent
BACKEND_DIR = PROJECT_ROOT / 'backend'
sys.path.insert(0, str(BACKEND_DIR))


def test_pet_processing():
    print("\n" + "="*60)
    print("🧪 测试1: PET图像处理 + 合成数据生成")
    print("="*60)
    from pet_analysis.processing.pet_processing import PETProcessor, TACData

    try:
        with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as tmp:
            tmp_path = tmp.name

        save_path, tac_data = PETProcessor.generate_synthetic_pet(
            save_path=tmp_path,
            num_frames=16,
            shape=(32, 32, 32),
            noise_level=0.05,
            seed=42,
        )

        print(f"  ✅ 合成数据已生成: {Path(save_path).name}")
        print(f"  ✅ 帧数: {len(tac_data.time_points)}")
        print(f"  ✅ 时间范围: {tac_data.time_points[0]:.2f} - {tac_data.time_points[-1]:.2f} 分钟")
        print(f"  ✅ 纹状体体素数: {tac_data.voxel_count_striatum}")
        print(f"  ✅ 参考区域体素数: {tac_data.voxel_count_reference}")
        print(f"  ✅ 纹状体峰值: {max(tac_data.striatum_tac):.2f} Bq/cm³")
        print(f"  ✅ 参考峰值: {max(tac_data.reference_tac):.2f} Bq/cm³")

        processor = PETProcessor()
        processor.load_nifti(save_path)
        loaded_tac = processor.extract_tacs()

        assert len(loaded_tac.time_points) == len(tac_data.time_points), "帧数不匹配"
        assert loaded_tac.voxel_count_striatum > 0, "纹状体体素数为0"
        print("  ✅ NIfTI读取 + TAC提取 验证成功")

        os.unlink(save_path)
        return True, tac_data
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        traceback.print_exc()
        return False, None


def test_kinetic_modeling(tac_data):
    print("\n" + "="*60)
    print("🧪 测试2: 2TCM 动力学建模 (PyTorch + LM算法)")
    print("="*60)
    from pet_analysis.kinetic.kinetic_model import fit_2tcm_model, TwoCompartmentModel
    from pet_analysis.kinetic.reference_data import get_reference_statistics

    if tac_data is None:
        print("  ⏭️  跳过 (缺少TAC数据)")
        return False

    try:
        import torch
        print(f"  📦 PyTorch版本: {torch.__version__}")
        print(f"  📦 CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  📦 GPU设备: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  ❌ PyTorch未安装，无法继续")
        return False

    try:
        print(f"  🚀 开始拟合 (多起点策略)...")
        import time
        start = time.time()

        result = fit_2tcm_model(
            time_points=tac_data.time_points,
            striatum_tac=tac_data.striatum_tac,
            reference_tac=tac_data.reference_tac,
            frame_durations=tac_data.frame_durations,
            use_multistart=True,
            n_starts=6,
        )

        elapsed = time.time() - start

        TRUE_K1, TRUE_k2, TRUE_k3, TRUE_k4, TRUE_BPND = 0.12, 0.08, 0.04, 0.006, 0.04/0.006

        print(f"\n  🎯 拟合结果 (耗时 {elapsed:.1f}s, {result.n_iterations}次迭代):")
        print(f"  ┌─────────┬──────────┬──────────┬──────────┬─────────┐")
        print(f"  │ 参数    │ 估计值   │ 真实值   │ 误差     │ 标准误  │")
        print(f"  ├─────────┼──────────┼──────────┼──────────┼─────────┤")
        for name, est, true in [
            ('K₁',     result.k1, TRUE_K1),
            ('k₂',     result.k2, TRUE_k2),
            ('k₃',     result.k3, TRUE_k3),
            ('k₄',     result.k4, TRUE_k4),
            ('BPND',   result.bpnd, TRUE_BPND),
        ]:
            err = abs(est - true) / true * 100 if true > 0 else 0
            stderr = {
                'K₁': result.k1_stderr, 'k₂': result.k2_stderr,
                'k₃': result.k3_stderr, 'k₄': result.k4_stderr,
                'BPND': result.bpnd_stderr,
            }[name]
            marker = '✅' if err < 15 else '⚠️' if err < 30 else '❌'
            stderr_str = f"{stderr:.5f}" if isinstance(stderr, (int, float)) else 'N/A'
            print(f"  │ {name:7s} │ {est:8.4f} │ {true:8.4f} │ {err:6.1f}%  │ {stderr_str:7s} {marker}")
        print(f"  └─────────┴──────────┴──────────┴──────────┴─────────┘")

        print(f"\n  📊 拟合优度 R² = {result.r_squared:.6f} {'✅' if result.r_squared > 0.95 else '⚠️ 偏低'}")
        print(f"  🔄 收敛状态: {'✅ 已收敛' if result.converged else '⚠️ 未完全收敛'}")
        print(f"  📏 残差范数: {result.residual_norm:.4e}")

        ref_stats = get_reference_statistics('FDOPA', age=65, gender='M')
        from pet_analysis.kinetic.kinetic_model import compute_z_scores
        params = {
            'bpnd': result.bpnd, 'k1': result.k1, 'k2': result.k2,
            'k3': result.k3, 'k4': result.k4,
        }
        z_scores = compute_z_scores(params, ref_stats)
        print(f"\n  📈 Z-score (参考人群65岁男性):")
        for k, v in z_scores.items():
            if v is not None:
                print(f"     {k:15s} = {v:7.3f}")

        return result.r_squared > 0.85
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        traceback.print_exc()
        return False


def test_pdf_generation(tac_data):
    print("\n" + "="*60)
    print("🧪 测试3: PDF报告生成")
    print("="*60)
    from pet_analysis.kinetic.kinetic_model import fit_2tcm_model
    from pet_analysis.kinetic.reference_data import get_reference_statistics, compute_z_scores, get_zscore_interpretation
    from pet_analysis.reports.pdf_generator import generate_pdf_report

    try:
        result = fit_2tcm_model(
            time_points=tac_data.time_points,
            striatum_tac=tac_data.striatum_tac,
            reference_tac=tac_data.reference_tac,
            frame_durations=tac_data.frame_durations,
            use_multistart=False,
        )

        ref_stats = get_reference_statistics('FDOPA', age=65, gender='M')
        params = {
            'bpnd': result.bpnd, 'k1': result.k1, 'k2': result.k2,
            'k3': result.k3, 'k4': result.k4,
        }
        z_scores = compute_z_scores(params, ref_stats)
        interpretation = get_zscore_interpretation(z_scores.get('bpnd_zscore'))

        output_dir = PROJECT_ROOT / 'test_outputs'
        output_dir.mkdir(exist_ok=True)
        report_path = output_dir / f'test_report_{os.getpid()}.pdf'
        plots_dir = output_dir / 'plots'

        patient_info = {
            'patient_id': 'ALG_TEST_001',
            'name': '算法测试患者',
            'age': 65,
            'gender_display': '男',
        }
        task_info = {
            'task_id': '00000000-0000-0000-0000-000000000001',
            'created_at': '2024-01-15 10:30:00',
            'tracer_display': '18F-FDOPA (多巴胺合成示踪剂)',
            'status_display': '已完成',
        }
        reference_info = {
            'description': 'FDOPA参考人群 (50-70岁, 男性)',
            'sample_size': 45,
        }

        saved_path = generate_pdf_report(
            output_path=str(report_path),
            patient_info=patient_info,
            task_info=task_info,
            fitting_result=result.to_dict(),
            z_scores=z_scores,
            time_points=tac_data.time_points,
            tac_observed=tac_data.striatum_tac,
            reference_tac=tac_data.reference_tac,
            reference_info=reference_info,
            interpretation=interpretation,
            plots_dir=str(plots_dir),
        )

        size = os.path.getsize(saved_path)
        print(f"  ✅ PDF生成成功: {Path(saved_path).name}")
        print(f"  ✅ 文件大小: {size/1024:.1f} KB")
        print(f"  ✅ 包含: TAC拟合图 + Z-score图 + 参数表 + 方法说明")

        if size < 10_000:
            print(f"  ⚠️  PDF文件偏小，可能有生成问题")
            return False

        return True
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        traceback.print_exc()
        return False


def main():
    print("\n" + "#"*60)
    print("#" + " "*12 + "核心算法模块验证" + " "*26 + "#")
    print("#" + " "*8 + "(无需Django/Celery/数据库)" + " "*20 + "#")
    print("#"*60)

    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'pet_project.settings')

    results = {}

    ok, tac_data = test_pet_processing()
    results['pet_processing'] = ok

    if ok:
        results['kinetic_modeling'] = test_kinetic_modeling(tac_data)
        results['pdf_generation'] = test_pdf_generation(tac_data)
    else:
        results['kinetic_modeling'] = False
        results['pdf_generation'] = False

    print("\n" + "="*60)
    print("🏁 算法验证总结")
    print("="*60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for name, ok in results.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}: {name}")

    print(f"\n  通过率: {passed}/{total} ({passed*100//total if total else 0}%)")

    output_dir = PROJECT_ROOT / 'test_outputs'
    if output_dir.exists():
        pdfs = list(output_dir.glob('*.pdf'))
        if pdfs:
            print(f"\n  📄 生成的测试报告目录: {output_dir}")
            for p in pdfs:
                print(f"     - {p.name} ({p.stat().st_size/1024:.0f} KB)")

    if passed == total:
        print("\n🎉  核心算法全部验证通过！")
        print("   可以继续执行:")
        print("   1. docker-compose up -d  (推荐)")
        print("   2. 或 start_windows.bat  (本地启动)")
        return 0
    else:
        print("\n⚠️  部分模块失败，请检查:")
        print("   - pip install -r backend/requirements.txt")
        print("   - PyTorch 是否正确安装 (CPU或GPU版本)")
        return 1


if __name__ == '__main__':
    sys.exit(main())
