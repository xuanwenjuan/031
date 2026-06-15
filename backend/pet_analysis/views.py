import os
import logging
import tempfile
import uuid
from typing import Any

from django.db import transaction
from django.db.models import Prefetch, Q, Count, Avg
from django.http import HttpResponse, FileResponse, Http404
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.conf import settings

from rest_framework import viewsets, status, mixins
from rest_framework.decorators import action, api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser
from rest_framework.filters import SearchFilter, OrderingFilter
from django_filters.rest_framework import DjangoFilterBackend

from .models import PatientInfo, PETTask, KineticResult, ReferencePopulation, RegionResult, BatchTask
from .serializers import (
    PatientInfoSerializer,
    PETTaskUploadSerializer,
    PETTaskDetailSerializer,
    PETTaskListSerializer,
    KineticResultSerializer,
    ReferencePopulationSerializer,
    ZScoreInterpretationSerializer,
    BatchUploadSerializer,
    BatchTaskSerializer,
    BatchTaskDetailSerializer,
    RegionResultSerializer,
)
from .tasks import task_process_pet_analysis, task_initialize_reference_db, task_process_batch
from .processing.pet_processing import PETProcessor
from .kinetic.reference_data import (
    get_reference_statistics,
    get_zscore_interpretation,
    initialize_reference_database,
)
from .kinetic.kinetic_model import compute_z_scores

logger = logging.getLogger(__name__)


class PatientInfoViewSet(viewsets.ModelViewSet):
    queryset = PatientInfo.objects.all()
    serializer_class = PatientInfoSerializer
    permission_classes = [AllowAny]
    filter_backends = [DjangoFilterBackend, SearchFilter, OrderingFilter]
    search_fields = ['patient_id', 'name']
    filterset_fields = ['gender', 'age']
    ordering_fields = ['created_at', 'age', 'name']
    ordering = ['-created_at']


class PETTaskViewSet(viewsets.ModelViewSet):
    queryset = PETTask.objects.all()
    permission_classes = [AllowAny]
    parser_classes = [MultiPartParser, FormParser, JSONParser]
    filter_backends = [DjangoFilterBackend, SearchFilter, OrderingFilter]
    filterset_fields = ['status', 'tracer_type']
    ordering_fields = ['created_at', 'started_at', 'completed_at', 'status']
    ordering = ['-created_at']

    def get_queryset(self):
        qs = PETTask.objects.select_related('patient').prefetch_related(
            Prefetch('kinetic_result')
        ).annotate(
            has_result=Count('kinetic_result')
        )
        return qs

    def get_serializer_class(self):
        if self.action == 'create':
            return PETTaskUploadSerializer
        if self.action == 'list':
            return PETTaskListSerializer
        return PETTaskDetailSerializer

    def get_serializer_context(self):
        context = super().get_serializer_context()
        context['request'] = self.request
        return context

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        validated_data = serializer.validated_data

        with transaction.atomic():
            patient = None
            if any([validated_data.get('patient_id'),
                    validated_data.get('patient_name'),
                    validated_data.get('patient_age')]):
                patient = PatientInfo.objects.create(
                    patient_id=validated_data.get('patient_id', '') or '',
                    name=validated_data.get('patient_name', '') or '',
                    age=validated_data.get('patient_age'),
                    gender=validated_data.get('patient_gender', 'U'),
                )

            task = PETTask.objects.create(
                patient=patient,
                tracer_type=validated_data.get('tracer_type', 'FDOPA'),
                model_type=validated_data.get('model_type', 'AUTO'),
                multi_region=validated_data.get('multi_region', False),
                status='UPLOADED',
            )

            batch_task_id = validated_data.get('batch_task_id')
            if batch_task_id:
                try:
                    batch_task = BatchTask.objects.get(id=batch_task_id)
                    task.batch_task = batch_task
                except BatchTask.DoesNotExist:
                    logger.warning(f"批量任务不存在: {batch_task_id}")

            nifti_file = validated_data.get('nifti_file')
            generate_synthetic = validated_data.get('generate_synthetic', False)

            if generate_synthetic or (nifti_file is None and not request.FILES.get('nifti_file')):
                logger.info(f"为任务 {task.id} 生成合成PET数据")
                try:
                    save_dir = os.path.join(settings.MEDIA_ROOT, 'nifti',
                                            timezone.now().strftime('%Y/%m/%d'))
                    os.makedirs(save_dir, exist_ok=True)
                    synthetic_path = os.path.join(save_dir, f'synthetic_{task.id.hex[:8]}.nii.gz')

                    seed = abs(hash(str(task.id))) % (2 ** 31)
                    PETProcessor.generate_synthetic_pet(
                        save_path=synthetic_path,
                        seed=seed,
                    )

                    from django.core.files import File as DjangoFile
                    relative_path = os.path.relpath(synthetic_path, settings.MEDIA_ROOT)
                    with open(synthetic_path, 'rb') as f:
                        task.nifti_file.save(relative_path, DjangoFile(f), save=True)
                except Exception as e:
                    logger.error(f"生成合成数据失败: {e}")
                    task.status = 'FAILED'
                    task.error_message = f"生成合成数据失败: {str(e)}"
                    task.save()
                    return Response(
                        {'error': f'生成合成数据失败: {str(e)}'},
                        status=status.HTTP_500_INTERNAL_SERVER_ERROR
                    )
            elif nifti_file is not None:
                task.nifti_file = nifti_file
                task.save()
            else:
                return Response(
                    {'error': '请上传NIfTI文件或设置generate_synthetic=True'},
                    status=status.HTTP_400_BAD_REQUEST
                )

        headers = self.get_success_headers(serializer.data)

        try:
            celery_result = task_process_pet_analysis.delay(str(task.id))
            logger.info(f"已提交Celery任务: task={task.id}, celery_id={celery_result.id}")
        except Exception as e:
            logger.warning(f"Celery提交失败，将任务标记为等待: {e}")
            task.status = 'PENDING'
            task.save()

        detail_serializer = PETTaskDetailSerializer(task, context={'request': request})
        return Response(
            {
                'message': '任务已创建并提交处理',
                'task_id': str(task.id),
                'celery_task_id': task.celery_task_id or '(待处理)',
                'task': detail_serializer.data,
            },
            status=status.HTTP_201_CREATED,
            headers=headers
        )

    @action(detail=True, methods=['post'], url_path='retry')
    def retry_task(self, request, pk=None):
        task = self.get_object()
        if task.status in ['PROCESSING', 'PENDING']:
            return Response(
                {'error': f'任务正在{task.get_status_display()}，无法重试'},
                status=status.HTTP_400_BAD_REQUEST
            )

        task.status = 'PENDING'
        task.error_message = ''
        task.started_at = None
        task.completed_at = None

        try:
            KineticResult.objects.filter(task=task).delete()
        except Exception as e:
            logger.warning(f"删除旧结果失败: {e}")

        task.save()

        try:
            celery_result = task_process_pet_analysis.delay(str(task.id))
            logger.info(f"重试Celery任务: task={task.id}, celery_id={celery_result.id}")
        except Exception as e:
            logger.error(f"重试Celery提交失败: {e}")
            return Response(
                {'error': f'提交任务失败: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

        detail_serializer = PETTaskDetailSerializer(task, context={'request': request})
        return Response({
            'message': '任务已重新提交',
            'task': detail_serializer.data,
        })

    @action(detail=False, methods=['get'], url_path='stats')
    def get_stats(self, request):
        total = PETTask.objects.count()
        by_status = PETTask.objects.values('status').annotate(count=Count('id'))
        by_tracer = PETTask.objects.values('tracer_type').annotate(count=Count('id'))

        completed = PETTask.objects.filter(status='COMPLETED')
        avg_bpnd = completed.aggregate(avg=Avg('kinetic_result__bpnd'))['avg']
        avg_r2 = completed.aggregate(avg=Avg('kinetic_result__r_squared'))['avg']

        today = timezone.now().date()
        today_count = PETTask.objects.filter(created_at__date=today).count()

        return Response({
            'total_tasks': total,
            'tasks_today': today_count,
            'by_status': list(by_status),
            'by_tracer': list(by_tracer),
            'completed': completed.count(),
            'failed': PETTask.objects.filter(status='FAILED').count(),
            'processing': PETTask.objects.filter(status='PROCESSING').count(),
            'average_bpnd': round(avg_bpnd, 4) if avg_bpnd else None,
            'average_r_squared': round(avg_r2, 4) if avg_r2 else None,
        })

    @action(detail=True, methods=['get'], url_path='download-report')
    def download_report(self, request, pk=None):
        task = self.get_object()
        try:
            result = KineticResult.objects.get(task=task)
        except KineticResult.DoesNotExist:
            return Response(
                {'error': '分析结果尚未生成，请稍后'},
                status=status.HTTP_404_NOT_FOUND
            )

        if not result.pdf_report:
            return Response(
                {'error': 'PDF报告文件不存在'},
                status=status.HTTP_404_NOT_FOUND
            )

        try:
            file_path = result.pdf_report.path
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"文件不存在: {file_path}")

            filename = f"PET_Report_{task.id.hex[:8]}.pdf"
            response = FileResponse(
                open(file_path, 'rb'),
                content_type='application/pdf',
                as_attachment=True,
                filename=filename,
            )
            return response
        except Exception as e:
            logger.error(f"下载报告失败: {e}")
            return Response(
                {'error': f'下载失败: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class KineticResultViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = KineticResult.objects.select_related('task', 'task__patient').all()
    serializer_class = KineticResultSerializer
    permission_classes = [AllowAny]
    filter_backends = [DjangoFilterBackend, OrderingFilter]
    filterset_fields = {
        'bpnd': ['gte', 'lte'],
        'r_squared': ['gte'],
        'bpnd_zscore': ['lte'],
    }
    ordering_fields = ['created_at', 'bpnd', 'r_squared', 'bpnd_zscore']
    ordering = ['-created_at']

    def get_serializer_context(self):
        context = super().get_serializer_context()
        context['request'] = self.request
        return context

    @action(detail=True, methods=['get'], url_path='diagnostic-summary')
    def diagnostic_summary(self, request, pk=None):
        result = self.get_object()

        z_scores = {
            'bpnd_zscore': result.bpnd_zscore,
            'k1_zscore': result.k1_zscore,
            'k3_zscore': result.k3_zscore,
        }

        interpretation = get_zscore_interpretation(result.bpnd_zscore)

        bpnd_level = '正常'
        if result.bpnd_zscore is not None:
            if result.bpnd_zscore > -1.0:
                bpnd_level = '正常范围内'
            elif result.bpnd_zscore > -2.0:
                bpnd_level = '轻度降低'
            elif result.bpnd_zscore > -2.5:
                bpnd_level = '中度降低'
            else:
                bpnd_level = '显著降低'

        r2_quality = '优秀'
        if result.r_squared:
            if result.r_squared >= 0.95:
                r2_quality = '优秀'
            elif result.r_squared >= 0.90:
                r2_quality = '良好'
            elif result.r_squared >= 0.80:
                r2_quality = '可接受'
            else:
                r2_quality = '较差'

        fitting_data = result.fitting_data_json or {}

        summary = {
            'overall_assessment': interpretation,
            'bpnd_level': bpnd_level,
            'r2_quality': r2_quality,
            'z_scores': z_scores,
            'parameters': {
                'K1': {'value': result.k1, 'stderr': result.k1_stderr, 'unit': 'mL/cm³/min'},
                'k2': {'value': result.k2, 'stderr': result.k2_stderr, 'unit': '1/min'},
                'k3': {'value': result.k3, 'stderr': result.k3_stderr, 'unit': '1/min'},
                'k4': {'value': result.k4, 'stderr': result.k4_stderr, 'unit': '1/min'},
                'BPND': {'value': result.bpnd, 'stderr': result.model_params_json.get('bpnd_stderr')
                         if isinstance(result.model_params_json, dict) else None, 'unit': '-'},
                'R²': {'value': result.r_squared, 'stderr': None, 'unit': '-'},
            },
            'tac_data': {
                'num_frames': len(fitting_data.get('time_points', [])),
                'time_points': fitting_data.get('time_points'),
                'striatum_tac': fitting_data.get('striatum_tac'),
                'reference_tac': fitting_data.get('reference_tac'),
                'fitted_tac': fitting_data.get('fitted_tac'),
            },
            'clinical_recommendations': _get_clinical_recommendations(result),
        }

        return Response({
            'result_id': str(result.id),
            'task_id': str(result.task_id),
            'summary': summary,
        })


def _get_clinical_recommendations(result: KineticResult) -> list:
    recs = []
    z = result.bpnd_zscore
    r2 = result.r_squared or 0

    if r2 < 0.80:
        recs.append({
            'level': 'warning',
            'content': '拟合优度较低(R²<0.80)，建议检查PET数据质量或重新选择ROI区域。'
        })

    if z is None:
        recs.append({
            'level': 'info',
            'content': '无足够参考数据生成Z-score，建议补充患者年龄性别信息。'
        })
    elif z > -1.0:
        recs.append({
            'level': 'success',
            'content': '多巴胺能系统功能未见明显异常，建议结合临床症状综合判断。'
        })
    elif z > -2.0:
        recs.append({
            'level': 'warning',
            'content': '纹状体多巴胺能功能轻度下降，建议6-12个月后复查PET并密切观察临床症状。'
        })
    elif z > -2.5:
        recs.append({
            'level': 'danger',
            'content': '多巴胺能功能中度受损，高度提示帕金森病等神经退行性疾病可能，建议进一步行DAT显像及神经内科专科评估。'
        })
    else:
        recs.append({
            'level': 'danger',
            'content': '纹状体多巴胺能功能严重受损，强烈提示帕金森病或其他帕金森综合征，请尽快转诊神经科专科进行全面评估。'
        })

    return recs


class ReferencePopulationViewSet(viewsets.ModelViewSet):
    queryset = ReferencePopulation.objects.all()
    serializer_class = ReferencePopulationSerializer
    permission_classes = [AllowAny]
    filter_backends = [DjangoFilterBackend]
    filterset_fields = ['tracer_type', 'gender']


class BatchTaskViewSet(viewsets.ModelViewSet):
    queryset = BatchTask.objects.all()
    permission_classes = [AllowAny]
    parser_classes = [MultiPartParser, FormParser, JSONParser]
    filter_backends = [DjangoFilterBackend, SearchFilter, OrderingFilter]
    filterset_fields = ['status', 'tracer_type', 'model_type']
    search_fields = ['name', 'description']
    ordering_fields = ['created_at', 'completed_at', 'total_tasks']
    ordering = ['-created_at']

    def get_serializer_class(self):
        if self.action == 'create':
            return BatchUploadSerializer
        if self.action == 'list':
            return BatchTaskSerializer
        return BatchTaskDetailSerializer

    def get_serializer_context(self):
        context = super().get_serializer_context()
        context['request'] = self.request
        return context

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        validated_data = serializer.validated_data

        batch_name = validated_data.get('batch_name', f'批量任务_{timezone.now().strftime("%Y%m%d_%H%M%S")}')

        with transaction.atomic():
            batch_task = BatchTask.objects.create(
                name=batch_name,
                description=validated_data.get('description', ''),
                tracer_type=validated_data.get('tracer_type', 'FDOPA'),
                model_type=validated_data.get('model_type', 'AUTO'),
                multi_region=validated_data.get('multi_region', True),
                status='PENDING',
            )

            nifti_files = validated_data.get('nifti_files', [])
            generate_count = validated_data.get('generate_synthetic_count')

            task_ids = []

            if generate_count and generate_count > 0:
                for i in range(generate_count):
                    try:
                        save_dir = os.path.join(settings.MEDIA_ROOT, 'nifti',
                                                timezone.now().strftime('%Y/%m/%d'))
                        os.makedirs(save_dir, exist_ok=True)
                        synthetic_path = os.path.join(
                            save_dir,
                            f'batch_{batch_task.id.hex[:8]}_{i}.nii.gz'
                        )

                        seed = abs(hash(f"{batch_task.id}_{i}")) % (2 ** 31)
                        PETProcessor.generate_synthetic_pet(
                            save_path=synthetic_path,
                            seed=seed,
                        )

                        from django.core.files import File as DjangoFile
                        relative_path = os.path.relpath(synthetic_path, settings.MEDIA_ROOT)

                        task = PETTask.objects.create(
                            tracer_type=batch_task.tracer_type,
                            model_type=batch_task.model_type,
                            multi_region=batch_task.multi_region,
                            batch_task=batch_task,
                            status='UPLOADED',
                        )

                        with open(synthetic_path, 'rb') as f:
                            task.nifti_file.save(relative_path, DjangoFile(f), save=True)

                        task_ids.append(str(task.id))
                    except Exception as e:
                        logger.error(f"生成合成数据失败 (索引{i}): {e}")

            elif nifti_files:
                for idx, nifti_file in enumerate(nifti_files):
                    try:
                        task = PETTask.objects.create(
                            tracer_type=batch_task.tracer_type,
                            model_type=batch_task.model_type,
                            multi_region=batch_task.multi_region,
                            batch_task=batch_task,
                            status='UPLOADED',
                            nifti_file=nifti_file,
                        )
                        task_ids.append(str(task.id))
                    except Exception as e:
                        logger.error(f"创建任务失败 (索引{idx}): {e}")

            batch_task.total_tasks = len(task_ids)
            batch_task.save()

        headers = self.get_success_headers(serializer.data)

        try:
            celery_result = task_process_batch.delay(str(batch_task.id))
            logger.info(f"已提交批量Celery任务: batch={batch_task.id}, celery_id={celery_result.id}")
        except Exception as e:
            logger.warning(f"批量任务Celery提交失败: {e}")
            batch_task.status = 'PENDING'
            batch_task.save()

        detail_serializer = BatchTaskDetailSerializer(batch_task, context={'request': request})
        return Response(
            {
                'message': '批量任务已创建',
                'batch_id': str(batch_task.id),
                'task_count': len(task_ids),
                'task_ids': task_ids,
                'batch': detail_serializer.data,
            },
            status=status.HTTP_201_CREATED,
            headers=headers
        )

    @action(detail=True, methods=['post'], url_path='retry')
    def retry_batch(self, request, pk=None):
        batch = self.get_object()
        if batch.status in ['PROCESSING', 'PENDING']:
            return Response(
                {'error': f'批量任务正在{batch.get_status_display()}，无法重试'},
                status=status.HTTP_400_BAD_REQUEST
            )

        failed_tasks = PETTask.objects.filter(batch_task=batch, status='FAILED')
        if not failed_tasks.exists():
            return Response(
                {'error': '没有失败的任务需要重试'},
                status=status.HTTP_400_BAD_REQUEST
            )

        for task in failed_tasks:
            task.status = 'PENDING'
            task.error_message = ''
            task.started_at = None
            task.completed_at = None
            try:
                KineticResult.objects.filter(task=task).delete()
                RegionResult.objects.filter(task=task).delete()
            except Exception as e:
                logger.warning(f"删除旧结果失败: {e}")
            task.save()

        batch.status = 'PENDING'
        batch.failed_tasks = 0
        batch.save()

        try:
            task_process_batch.delay(str(batch.id))
        except Exception as e:
            logger.error(f"重试批量任务失败: {e}")
            return Response(
                {'error': f'提交失败: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

        detail_serializer = BatchTaskDetailSerializer(batch, context={'request': request})
        return Response({
            'message': f'已重新提交 {failed_tasks.count()} 个失败任务',
            'batch': detail_serializer.data,
        })


class RegionResultViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = RegionResult.objects.select_related('task').all()
    serializer_class = RegionResultSerializer
    permission_classes = [AllowAny]
    filter_backends = [DjangoFilterBackend, OrderingFilter]
    filterset_fields = ['task', 'region_name', 'model_type', 'bpnd_zscore']
    ordering_fields = ['region_name', 'bpnd', 'bpnd_zscore']
    ordering = ['region_name']


@api_view(['POST'])
@permission_classes([AllowAny])
def initialize_reference_data(request):
    try:
        count_before = ReferencePopulation.objects.count()
        initialize_reference_database()
        count_after = ReferencePopulation.objects.count()
        return Response({
            'message': '参考数据初始化完成',
            'records_added': count_after - count_before,
            'total_records': count_after,
        })
    except Exception as e:
        logger.error(f"初始化参考数据失败: {e}")
        return Response(
            {'error': f'初始化失败: {str(e)}'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['POST'])
@permission_classes([AllowAny])
def generate_synthetic_preview(request):
    try:
        seed = request.data.get('seed', 42)
        num_frames = request.data.get('num_frames', 16)
        noise_level = request.data.get('noise_level', 0.05)

        with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            saved_path, tac_data = PETProcessor.generate_synthetic_pet(
                save_path=tmp_path,
                num_frames=int(num_frames),
                seed=int(seed),
                noise_level=float(noise_level),
            )

            return Response({
                'message': '合成数据预览生成成功',
                'tac_data': tac_data.to_dict(),
                'true_parameters': {
                    'K1': 0.12, 'k2': 0.08, 'k3': 0.04, 'k4': 0.006,
                    'Vb': 0.05, 'BPND': 0.04 / 0.006,
                }
            })
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except:
                pass
    except Exception as e:
        logger.error(f"生成合成预览失败: {e}")
        return Response(
            {'error': f'生成失败: {str(e)}'},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
@permission_classes([AllowAny])
def api_health(request):
    return Response({
        'status': 'ok',
        'service': 'PET Parkinson Diagnosis API',
        'version': '2.0.0',
        'timestamp': timezone.now().isoformat(),
        'features': [
            '4D NIfTI PET processing',
            '2TCM kinetic modeling (Levenberg-Marquardt)',
            'SRTM simplified reference tissue model',
            'AICc model comparison and auto-selection',
            'Multi-region brain analysis (12 regions)',
            'Z-score analysis',
            'Batch processing mode',
            'BPND heatmap visualization',
            'PDF report generation',
        ],
    })
