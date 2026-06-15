import os
import time
import logging
import tempfile
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List

from celery import shared_task, chain, group
from django.conf import settings
from django.core.files import File
from django.db import transaction

from .models import PETTask, KineticResult, PatientInfo, ReferencePopulation, RegionResult, BatchTask
from .processing.pet_processing import process_pet_file, TACData
from .kinetic.kinetic_model import (
    fit_2tcm_model,
    fit_srtm_model,
    compare_models,
    compute_z_scores,
    KineticFittingResult,
    MultiRegionAnalyzer,
)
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
        result = _execute_pet_pipeline(task, self)
        _update_batch_task_progress(task)
        return result
    except Exception as e:
        logger.exception(f"处理任务 {task_id_str} 时发生异常: {e}")
        import traceback
        error_detail = traceback.format_exc()
        _mark_task_failed(task, str(e), error_detail)
        _update_batch_task_progress(task, failed=True)
        return {'status': 'error', 'message': str(e), 'detail': error_detail}


def _update_batch_task_progress(task: PETTask, failed: bool = False):
    if not task.batch_task_id:
        return
    try:
        with transaction.atomic():
            batch = BatchTask.objects.select_for_update().get(id=task.batch_task_id)
            if failed:
                batch.failed_tasks += 1
            else:
                batch.completed_tasks += 1

            if batch.completed_tasks + batch.failed_tasks >= batch.total_tasks:
                if batch.failed_tasks == 0:
                    batch.status = 'COMPLETED'
                elif batch.completed_tasks == 0:
                    batch.status = 'FAILED'
                else:
                    batch.status = 'PARTIAL'
                batch.completed_at = datetime.now()
                _generate_batch_comparison_data(batch)

            batch.save()
            logger.info(f"批量任务 {batch.id} 进度: {batch.completed_tasks}/{batch.total_tasks} "
                        f"(失败: {batch.failed_tasks})")
    except Exception as e:
        logger.warning(f"更新批量任务进度失败: {e}")


def _generate_batch_comparison_data(batch: BatchTask):
    try:
        tasks = PETTask.objects.filter(batch_task=batch, status='COMPLETED').select_related('kinetic_result')
        if not tasks:
            return

        heatmap_data = []
        comparison_data = []

        for task in tasks:
            if hasattr(task, 'kinetic_result') and task.kinetic_result:
                kr = task.kinetic_result
                task_info = {
                    'task_id': str(task.id),
                    'patient_name': task.patient.name if task.patient else '匿名',
                    'patient_id': task.patient.patient_id if task.patient else '',
                    'bpnd': kr.bpnd,
                    'r_squared': kr.r_squared,
                    'recommended_model': kr.recommended_model,
                }
                comparison_data.append(task_info)

        if hasattr(tasks[0], 'region_results'):
            regions = list(tasks[0].region_results.values_list('region_name', flat=True).distinct())
            for region in regions:
                region_row = {'region': region}
                for task in tasks:
                    region_res = task.region_results.filter(region_name=region).first()
                    if region_res:
                        region_row[str(task.id)] = region_res.bpnd
                heatmap_data.append(region_row)

        batch.heatmap_data = {'data': heatmap_data, 'tasks': [
            {'id': str(t.id), 'label': t.patient.name if t.patient else str(t.id)[:8]}
            for t in tasks
        ]}
        batch.comparison_table = {'data': comparison_data}
        batch.save()
    except Exception as e:
        logger.warning(f"生成批量任务对比数据失败: {e}")


def _execute_pet_pipeline(task: PETTask, celery_task=None) -> Dict[str, Any]:
    task_id_str = str(task.id)
    logger.info(f"[{task_id_str}] 步骤1: 加载并处理NIfTI数据")

    last_db_update = {'time': 0, 'progress': -1.0}

    def update_progress(current: float, message: str = ''):
        if celery_task:
            try:
                celery_task.update_state(
                    state='PROGRESS',
                    meta={
                        'current': int(current * 100),
                        'total': 100,
                        'status': message or '处理中...',
                        'step': 'processing',
                    }
                )
            except Exception as e:
                logger.debug(f"更新Celery进度失败: {e}")

        now = time.time()
        progress_pct = int(current * 100)
        if now - last_db_update['time'] > 2.0 or progress_pct - last_db_update['progress'] >= 5 or current >= 1.0:
            try:
                PETTask.objects.filter(id=task.id).update(
                    progress=current,
                    progress_message=message,
                )
                last_db_update['time'] = now
                last_db_update['progress'] = progress_pct
            except Exception as e:
                logger.debug(f"更新任务进度到数据库失败: {e}")

    nifti_path = task.nifti_file.path
    if not os.path.exists(nifti_path):
        raise FileNotFoundError(f"NIfTI文件不存在: {nifti_path}")

    multi_region = task.multi_region or task.batch_task_id is not None
    update_progress(0.05, '加载NIfTI文件...')

    tac_data: TACData = process_pet_file(nifti_path, multi_region=multi_region,
                                           progress_callback=update_progress)
    logger.info(f"[{task_id_str}] 完成TAC提取: 帧数={len(tac_data.time_points)}, "
                f"纹状体体素={tac_data.voxel_count_striatum}, "
                f"参考体素={tac_data.voxel_count_reference}")

    model_type = task.model_type
    logger.info(f"[{task_id_str}] 步骤2: 动力学模型拟合 (模式: {model_type})")
    update_progress(0.3, f'动力学模型拟合 ({model_type})...')

    fitting_result_2tcm = None
    fitting_result_srtm = None
    comparison_result = None
    recommended_model = None
    primary_result = None

    if model_type in ['2TCM', 'BOTH', 'AUTO']:
        try:
            update_progress(0.32, '拟合2TCM模型...')
            fitting_result_2tcm = fit_2tcm_model(
                time_points=tac_data.time_points,
                striatum_tac=tac_data.striatum_tac,
                reference_tac=tac_data.reference_tac,
                frame_durations=tac_data.frame_durations,
                use_multistart=True,
                n_starts=5,
            )
            logger.info(f"[{task_id_str}] 2TCM拟合完成: K1={fitting_result_2tcm.k1:.4f}, "
                        f"BPND={fitting_result_2tcm.bpnd:.3f}, R²={fitting_result_2tcm.r_squared:.4f}")
        except Exception as e:
            logger.warning(f"[{task_id_str}] 2TCM拟合失败: {e}")

    if model_type in ['SRTM', 'BOTH', 'AUTO']:
        try:
            update_progress(0.4, '拟合SRTM模型...')
            fitting_result_srtm = fit_srtm_model(
                time_points=tac_data.time_points,
                target_tac=tac_data.striatum_tac,
                reference_tac=tac_data.reference_tac,
                frame_durations=tac_data.frame_durations,
                use_multistart=True,
                n_starts=5,
            )
            logger.info(f"[{task_id_str}] SRTM拟合完成: R1={fitting_result_srtm.r1:.4f}, "
                        f"BPND={fitting_result_srtm.bpnd:.3f}, R²={fitting_result_srtm.r_squared:.4f}")
        except Exception as e:
            logger.warning(f"[{task_id_str}] SRTM拟合失败: {e}")

    if model_type in ['AUTO', 'BOTH'] and fitting_result_2tcm and fitting_result_srtm:
        try:
            comparison_result = compare_models(
                time_points=tac_data.time_points,
                target_tac=tac_data.striatum_tac,
                reference_tac=tac_data.reference_tac,
                frame_durations=tac_data.frame_durations,
                criterion='aicc',
                use_multistart=True,
            )
            recommended_model = comparison_result.get('recommended')
            logger.info(f"[{task_id_str}] 模型比较完成: 推荐={recommended_model}, "
                        f"ΔAICc={comparison_result.get('delta', {}).get('2TCM', 0):.2f}/"
                        f"{comparison_result.get('delta', {}).get('SRTM', 0):.2f}")
        except Exception as e:
            logger.warning(f"[{task_id_str}] 模型比较失败: {e}")

    if model_type == 'AUTO':
        primary_result = fitting_result_srtm if recommended_model == 'SRTM' else fitting_result_2tcm
        if primary_result is None:
            primary_result = fitting_result_srtm or fitting_result_2tcm
    elif model_type == 'SRTM':
        primary_result = fitting_result_srtm
    elif model_type == '2TCM':
        primary_result = fitting_result_2tcm
    else:
        primary_result = fitting_result_srtm or fitting_result_2tcm

    if primary_result is None:
        raise RuntimeError("所有模型均拟合失败")

    logger.info(f"[{task_id_str}] 步骤3: 获取参考人群并计算Z-score")
    patient: Optional[PatientInfo] = task.patient
    patient_age = patient.age if patient else None
    patient_gender = patient.gender if patient else None

    reference_stats = get_reference_statistics(
        tracer_type=task.tracer_type,
        age=patient_age,
        gender=patient_gender,
    )

    update_progress(0.5, '计算Z-score和临床解读...')

    patient_params = {
        'bpnd': primary_result.bpnd,
        'k1': primary_result.k1,
        'k2': primary_result.k2,
        'k3': primary_result.k3,
        'k4': primary_result.k4,
    }
    z_scores = compute_z_scores(patient_params, reference_stats)
    logger.info(f"[{task_id_str}] Z-score计算完成: BPND_Z={z_scores.get('bpnd_zscore'):.2f}")

    interpretation = get_zscore_interpretation(z_scores.get('bpnd_zscore'))
    logger.info(f"[{task_id_str}] 临床解读: {interpretation}")

    region_results = []
    multi_region_data = {}
    heatmap_data = {}
    if multi_region and tac_data.region_tacs:
        update_progress(0.55, '多脑区并行分析...')
        logger.info(f"[{task_id_str}] 步骤3b: 多脑区并行分析")
        try:
            analyzer = MultiRegionAnalyzer(
                time_points=tac_data.time_points,
                reference_tac=tac_data.reference_tac,
                frame_durations=tac_data.frame_durations,
            )
            for region_name, region_tac in tac_data.region_tacs.items():
                if region_name == 'cerebellum':
                    continue
                analyzer.add_region_tac(region_name, region_tac)

            model_types_to_run = []
            if model_type in ['SRTM', 'BOTH', 'AUTO']:
                model_types_to_run.append('SRTM')
            if model_type in ['2TCM', 'BOTH', 'AUTO']:
                model_types_to_run.append('2TCM')
            if not model_types_to_run:
                model_types_to_run = ['SRTM']

            analyzer.analyze_all_regions(model_types=model_types_to_run, use_multistart=True)

            update_progress(0.7, '生成多脑区分析结果...')

            srtm_table = analyzer.get_bpnd_table('SRTM') if 'SRTM' in model_types_to_run else None
            tcm_table = analyzer.get_bpnd_table('2TCM') if '2TCM' in model_types_to_run else None
            comparison_table = analyzer.get_comparison_table() if len(model_types_to_run) >= 2 else None

            heatmap_srtm = analyzer.generate_heatmap_data('SRTM', 'bpnd') if 'SRTM' in model_types_to_run else None
            heatmap_tcm = analyzer.generate_heatmap_data('2TCM', 'bpnd') if '2TCM' in model_types_to_run else None

            multi_region_data = {
                'regions': list(analyzer.results.keys()),
                'srtm_table': srtm_table,
                'tcm_table': tcm_table,
                'comparison_table': comparison_table,
            }
            heatmap_data = {
                'SRTM': heatmap_srtm,
                '2TCM': heatmap_tcm,
            }

            for region_name, region_res_dict in analyzer.results.items():
                for mt, res in region_res_dict.items():
                    region_results.append({
                        'region_name': region_name,
                        'model_type': mt,
                        'result': res,
                        'region_label': analyzer.BRAIN_REGIONS.get(region_name, {}).get('label', region_name),
                    })

            logger.info(f"[{task_id_str}] 多脑区分析完成: {len(analyzer.results)} 个脑区")
        except Exception as e:
            logger.warning(f"[{task_id_str}] 多脑区分析失败: {e}")
            import traceback
            traceback.print_exc()

    update_progress(0.75, '生成PDF报告...')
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
    ref_age_min, ref_age_max = 50, 70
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
        fitting_result=primary_result.to_dict(),
        z_scores=z_scores,
        time_points=tac_data.time_points,
        tac_observed=tac_data.striatum_tac,
        reference_tac=tac_data.reference_tac,
        reference_info=reference_info,
        interpretation=interpretation,
        plots_dir=plots_dir,
        model_comparison=comparison_result,
        multi_region_data=multi_region_data,
        heatmap_data=heatmap_data,
        fitting_result_2tcm=fitting_result_2tcm.to_dict() if fitting_result_2tcm else None,
        fitting_result_srtm=fitting_result_srtm.to_dict() if fitting_result_srtm else None,
    )

    logger.info(f"[{task_id_str}] 步骤5: 保存结果到数据库")
    with transaction.atomic():
        kinetic_result = KineticResult.objects.create(
            task=task,
            model_type=model_type,
            recommended_model=recommended_model or primary_result.model_type,
            k1=primary_result.k1,
            k2=primary_result.k2,
            k3=primary_result.k3,
            k4=primary_result.k4,
            bpnd=primary_result.bpnd,
            r_squared=primary_result.r_squared,
            k1_stderr=primary_result.k1_stderr,
            k2_stderr=primary_result.k2_stderr,
            k3_stderr=primary_result.k3_stderr,
            k4_stderr=primary_result.k4_stderr,
            bpnd_zscore=z_scores.get('bpnd_zscore'),
            k1_zscore=z_scores.get('k1_zscore'),
            k3_zscore=z_scores.get('k3_zscore'),
            r1=getattr(primary_result, 'r1', None),
            k2a=getattr(primary_result, 'k2a', None),
            r1_stderr=getattr(primary_result, 'r1_stderr', None),
            k2a_stderr=getattr(primary_result, 'k2a_stderr', None),
            aic=primary_result.aic,
            aicc=primary_result.aicc,
            bic=primary_result.bic,
            fitting_data_json={
                'time_points': tac_data.time_points.tolist(),
                'striatum_tac': tac_data.striatum_tac.tolist(),
                'reference_tac': tac_data.reference_tac.tolist(),
                'frame_durations': tac_data.frame_durations.tolist(),
                'fitted_tac': primary_result.fitted_tac.tolist(),
                'input_function': primary_result.input_function.tolist(),
                'voxel_counts': {
                    'striatum': tac_data.voxel_count_striatum,
                    'reference': tac_data.voxel_count_reference,
                },
                'image_shape': list(tac_data.image_shape),
            },
            model_params_json={
                'n_iterations': primary_result.n_iterations,
                'converged': primary_result.converged,
                'residual_norm': primary_result.residual_norm,
                'bpnd_stderr': primary_result.bpnd_stderr,
                'method': 'Levenberg-Marquardt (scipy.optimize)',
                'multistart': True,
                'primary_model': primary_result.model_type,
            },
            model_comparison_json=comparison_result or {},
            multi_region_json=multi_region_data,
            heatmap_data_json=heatmap_data,
        )

        for reg_res in region_results:
            res: KineticFittingResult = reg_res['result']
            RegionResult.objects.create(
                task=task,
                region_name=reg_res['region_name'],
                region_label=reg_res['region_label'],
                model_type=reg_res['model_type'],
                k1=res.k1,
                k2=res.k2,
                k3=res.k3,
                k4=res.k4,
                bpnd=res.bpnd,
                r_squared=res.r_squared,
                r1=getattr(res, 'r1', None),
                k2a=getattr(res, 'k2a', None),
                bpnd_stderr=res.bpnd_stderr,
                aic=res.aic,
                aicc=res.aicc,
                bic=res.bic,
                bpnd_zscore=None,
                tac_json=tac_data.region_tacs.get(reg_res['region_name'], []).tolist() if tac_data.region_tacs else [],
                fitted_tac_json=res.fitted_tac.tolist(),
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
        'bpnd': primary_result.bpnd,
        'r_squared': primary_result.r_squared,
        'bpnd_zscore': z_scores.get('bpnd_zscore'),
        'recommended_model': recommended_model,
        'report_path': report_path,
    }


@shared_task(name='pet_analysis.process_batch_task', bind=True, soft_time_limit=3600, time_limit=7200)
def task_process_batch(self, batch_id: str) -> Dict[str, Any]:
    batch_id_str = str(batch_id)
    logger.info(f"开始处理批量任务: {batch_id_str}")

    try:
        with transaction.atomic():
            batch = BatchTask.objects.select_for_update().get(id=batch_id_str)
            batch.status = 'PROCESSING'
            batch.save(update_fields=['status'])
    except BatchTask.DoesNotExist:
        logger.error(f"批量任务不存在: {batch_id_str}")
        return {'status': 'error', 'message': '批量任务不存在'}

    try:
        tasks = PETTask.objects.filter(batch_task=batch).order_by('created_at')
        task_ids = [str(t.id) for t in tasks]
        logger.info(f"批量任务 {batch_id_str} 包含 {len(task_ids)} 个子任务")

        task_group = group(
            task_process_pet_analysis.s(task_id) for task_id in task_ids
        )
        task_group.apply_async()

        return {
            'status': 'submitted',
            'batch_id': batch_id_str,
            'num_tasks': len(task_ids),
        }
    except Exception as e:
        logger.exception(f"批量任务处理失败: {e}")
        batch.status = 'FAILED'
        batch.save(update_fields=['status'])
        return {'status': 'error', 'message': str(e)}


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
    model_display = dict(PETTask.MODEL_CHOICES)
    return {
        'task_id': str(task.id),
        'created_at': task.created_at.strftime('%Y-%m-%d %H:%M:%S') if task.created_at else '-',
        'tracer_display': tracer_display.get(task.tracer_type, task.tracer_type),
        'status_display': status_display.get(task.status, task.status),
        'model_display': model_display.get(task.model_type, task.model_type),
    }
