import os
import logging
import tempfile
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional

from celery import shared_task
from django.conf import settings
from django.core.files import File
from django.db import transaction

from .models import PETTask, KineticResult, PatientInfo, ReferencePopulation
from .processing.pet_processing import process_pet_file, TACData
from .kinetic.kinetic_model import fit_2tcm_model, KineticFittingResult, compute_z_scores
from .kinetic.reference_data import (
    get_reference_statistics,
    get_zscore_interpretation,
    initialize_reference_database,
)
from .reports.pdf_generator import generate_pdf_report

logger = logging.getLogger(__name__)


@shared_task(name='pet_analysis.initialize_reference_db', bind=True, ignore_result=True)
def task_initialize_reference_db(self):
    try:
        initialize_reference_database()
        logger.info("参考数据库初始化完成")
    except Exception as e:
        logger.error(f"初始化参考数据库失败: {e}")


@shared_task(name='pet_analysis.process_pet_task', bind=True, max_retries=2,
             soft_time_limit=600, time_limit=900)
def task_process_pet_analysis(self, task_id: str) -> Dict[str, Any]:
    task_id_str = str(task_id)
    logger.info(f"开始处理PET任务: {task_id_str}, Celery ID: {self.request.id}")

    task: Optional[PETTask] = None
    try:
        with transaction.atomic():
            task = PETTask.objects.select_for_update().get(id=task_id_str)
            task.status = 'PROCESSING'
            task.celery_task_id = self.request.id
            task.started_at = datetime.now()
            task.save(update_fields=['status', 'celery_task_id', 'started_at'])
    except PETTask.DoesNotExist:
        logger.error(f"任务不存在: {task_id_str}")
        return {'status': 'error', 'message': '任务不存在'}
    except Exception as e:
        logger.error(f"更新任务状态失败: {e}")
        return {'status': 'error', 'message': str(e)}

    try:
        result = _execute_pet_pipeline(task)
        return result
    except Exception as e:
        logger.exception(f"处理任务 {task_id_str} 时发生异常: {e}")
        import traceback
        error_detail = traceback.format_exc()
        _mark_task_failed(task, str(e), error_detail)
        return {'status': 'error', 'message': str(e), 'detail': error_detail}


def _execute_pet_pipeline(task: PETTask) -> Dict[str, Any]:
    task_id_str = str(task.id)
    logger.info(f"[{task_id_str}] 步骤1: 加载并处理NIfTI数据")

    nifti_path = task.nifti_file.path
    if not os.path.exists(nifti_path):
        raise FileNotFoundError(f"NIfTI文件不存在: {nifti_path}")

    tac_data: TACData = process_pet_file(nifti_path)
    logger.info(f"[{task_id_str}] 完成TAC提取: 帧数={len(tac_data.time_points)}, "
                f"纹状体体素={tac_data.voxel_count_striatum}, "
                f"参考体素={tac_data.voxel_count_reference}")

    logger.info(f"[{task_id_str}] 步骤2: 执行2TCM动力学模型拟合")
    try:
        fitting_result: KineticFittingResult = fit_2tcm_model(
            time_points=tac_data.time_points,
            striatum_tac=tac_data.striatum_tac,
            reference_tac=tac_data.reference_tac,
            frame_durations=tac_data.frame_durations,
            use_multistart=True,
            n_starts=8,
        )
    except Exception as e:
        logger.warning(f"[{task_id_str}] 多起点拟合失败，退化为单起点: {e}")
        fitting_result = fit_2tcm_model(
            time_points=tac_data.time_points,
            striatum_tac=tac_data.striatum_tac,
            reference_tac=tac_data.reference_tac,
            frame_durations=tac_data.frame_durations,
            use_multistart=False,
        )

    logger.info(f"[{task_id_str}] 拟合完成: K1={fitting_result.k1:.4f}, "
                f"k2={fitting_result.k2:.4f}, k3={fitting_result.k3:.5f}, "
                f"k4={fitting_result.k4:.5f}, BPND={fitting_result.bpnd:.3f}, "
                f"R²={fitting_result.r_squared:.4f}, 迭代={fitting_result.n_iterations}, "
                f"收敛={fitting_result.converged}")

    logger.info(f"[{task_id_str}] 步骤3: 获取参考人群并计算Z-score")
    patient: Optional[PatientInfo] = task.patient
    patient_age = patient.age if patient else None
    patient_gender = patient.gender if patient else None

    reference_stats = get_reference_statistics(
        tracer_type=task.tracer_type,
        age=patient_age,
        gender=patient_gender,
    )

    patient_params = {
        'bpnd': fitting_result.bpnd,
        'k1': fitting_result.k1,
        'k2': fitting_result.k2,
        'k3': fitting_result.k3,
        'k4': fitting_result.k4,
    }
    z_scores = compute_z_scores(patient_params, reference_stats)
    logger.info(f"[{task_id_str}] Z-score计算完成: BPND_Z={z_scores.get('bpnd_zscore'):.2f}, "
                f"K1_Z={z_scores.get('k1_zscore'):.2f}")

    interpretation = get_zscore_interpretation(z_scores.get('bpnd_zscore'))
    logger.info(f"[{task_id_str}] 临床解读: {interpretation}")

    logger.info(f"[{task_id_str}] 步骤4: 生成PDF报告")
    report_dir = os.path.join(settings.MEDIA_ROOT, 'reports',
                              datetime.now().strftime('%Y/%m/%d'))
    os.makedirs(report_dir, exist_ok=True)
    plots_dir = os.path.join(report_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    report_filename = f"PET_Report_{task_id_str[:8]}_{datetime.now().strftime('%H%M%S')}.pdf"
    report_full_path = os.path.join(report_dir, report_filename)

    patient_info_dict = _get_patient_info_dict(patient)
    task_info_dict = _get_task_info_dict(task)

    sample_size = 100
    try:
        ref_gender = 'M' if patient_gender == 'M' else ('F' if patient_gender == 'F' else 'B')
        ref_age_min = 50 if patient_age is None or patient_age >= 50 else (
            40 if patient_age >= 40 else 30)
        ref_age_max = 70 if patient_age is None or patient_age >= 50 else (
            50 if patient_age >= 40 else 40)
        ref_pop = ReferencePopulation.objects.filter(
            tracer_type=task.tracer_type,
            gender__in=[ref_gender, 'B'],
            age_min__lte=patient_age or 55,
            age_max__gte=patient_age or 55,
        ).first()
        if ref_pop:
            sample_size = ref_pop.sample_size
    except Exception as e:
        logger.warning(f"查询参考人群记录失败: {e}")

    reference_info = {
        'description': f"{task.tracer_type} 参考人群 "
                       f"({ref_age_min}-{ref_age_max}岁, "
                       f"{'男性' if (patient_gender or 'U') == 'M' else '女性' if patient_gender == 'F' else '综合'})",
        'sample_size': sample_size,
    }

    report_path = generate_pdf_report(
        output_path=report_full_path,
        patient_info=patient_info_dict,
        task_info=task_info_dict,
        fitting_result=fitting_result.to_dict(),
        z_scores=z_scores,
        time_points=tac_data.time_points,
        tac_observed=tac_data.striatum_tac,
        reference_tac=tac_data.reference_tac,
        reference_info=reference_info,
        interpretation=interpretation,
        plots_dir=plots_dir,
    )

    logger.info(f"[{task_id_str}] 步骤5: 保存结果到数据库")
    with transaction.atomic():
        kinetic_result = KineticResult.objects.create(
            task=task,
            k1=fitting_result.k1,
            k2=fitting_result.k2,
            k3=fitting_result.k3,
            k4=fitting_result.k4,
            bpnd=fitting_result.bpnd,
            r_squared=fitting_result.r_squared,
            k1_stderr=fitting_result.k1_stderr,
            k2_stderr=fitting_result.k2_stderr,
            k3_stderr=fitting_result.k3_stderr,
            k4_stderr=fitting_result.k4_stderr,
            bpnd_zscore=z_scores.get('bpnd_zscore'),
            k1_zscore=z_scores.get('k1_zscore'),
            k3_zscore=z_scores.get('k3_zscore'),
            fitting_data_json={
                'time_points': tac_data.time_points.tolist(),
                'striatum_tac': tac_data.striatum_tac.tolist(),
                'reference_tac': tac_data.reference_tac.tolist(),
                'frame_durations': tac_data.frame_durations.tolist(),
                'fitted_tac': fitting_result.fitted_tac.tolist(),
                'input_function': fitting_result.input_function.tolist(),
                'voxel_counts': {
                    'striatum': tac_data.voxel_count_striatum,
                    'reference': tac_data.voxel_count_reference,
                },
                'image_shape': list(tac_data.image_shape),
            },
            model_params_json={
                'n_iterations': fitting_result.n_iterations,
                'converged': fitting_result.converged,
                'residual_norm': fitting_result.residual_norm,
                'bpnd_stderr': fitting_result.bpnd_stderr,
                'method': 'Levenberg-Marquardt + PyTorch autograd',
                'multistart': True,
            },
        )

        relative_report_path = os.path.relpath(report_path, settings.MEDIA_ROOT)
        with open(report_path, 'rb') as f:
            kinetic_result.pdf_report.save(relative_report_path, File(f), save=True)

        task.status = 'COMPLETED'
        task.completed_at = datetime.now()
        task.save(update_fields=['status', 'completed_at'])

    logger.info(f"[{task_id_str}] 任务成功完成! 结果ID={kinetic_result.id}")
    return {
        'status': 'success',
        'task_id': task_id_str,
        'result_id': str(kinetic_result.id),
        'bpnd': fitting_result.bpnd,
        'r_squared': fitting_result.r_squared,
        'bpnd_zscore': z_scores.get('bpnd_zscore'),
        'report_path': report_path,
    }


def _mark_task_failed(task: PETTask, error_msg: str, error_detail: str = "") -> None:
    try:
        task.status = 'FAILED'
        task.error_message = error_msg[:4000]
        if error_detail:
            task.error_message = (task.error_message or "") + "\n---\n" + error_detail[:4000]
        task.completed_at = datetime.now()
        task.save(update_fields=['status', 'error_message', 'completed_at'])
        logger.error(f"任务 {task.id} 标记为失败: {error_msg}")
    except Exception as e:
        logger.error(f"更新任务失败状态时出错: {e}")


def _get_patient_info_dict(patient: Optional[PatientInfo]) -> Dict[str, Any]:
    if not patient:
        return {
            'patient_id': '-',
            'name': '匿名',
            'age': '-',
            'gender_display': '未知',
        }
    gender_map = {'M': '男', 'F': '女', 'U': '未知'}
    return {
        'patient_id': patient.patient_id or '-',
        'name': patient.name or '匿名',
        'age': patient.age if patient.age else '-',
        'gender_display': gender_map.get(patient.gender, '未知'),
    }


def _get_task_info_dict(task: PETTask) -> Dict[str, Any]:
    tracer_display = {
        'FDOPA': '18F-FDOPA (多巴胺合成示踪剂)',
        'CFT': '11C-CFT (多巴胺转运体示踪剂)',
        'DTBZ': '11C-DTBZ (囊泡单胺转运体示踪剂)',
        'RACLOPRIDE': '11C-Raclopride (D2受体示踪剂)',
        'OTHER': '其他',
    }
    status_display = dict(PETTask.STATUS_CHOICES)
    return {
        'task_id': str(task.id),
        'created_at': task.created_at.strftime('%Y-%m-%d %H:%M:%S') if task.created_at else '-',
        'tracer_display': tracer_display.get(task.tracer_type, task.tracer_type),
        'status_display': status_display.get(task.status, task.status),
    }
