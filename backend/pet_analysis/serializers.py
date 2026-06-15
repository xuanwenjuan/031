import os
import uuid
from rest_framework import serializers
from django.core.files.uploadedfile import UploadedFile

from .models import PatientInfo, PETTask, KineticResult, ReferencePopulation, RegionResult, BatchTask


class PatientInfoSerializer(serializers.ModelSerializer):
    class Meta:
        model = PatientInfo
        fields = ['id', 'patient_id', 'name', 'age', 'gender', 'created_at']
        read_only_fields = ['id', 'created_at']


class PatientInfoSimpleSerializer(serializers.ModelSerializer):
    gender_display = serializers.CharField(source='get_gender_display', read_only=True)

    class Meta:
        model = PatientInfo
        fields = ['id', 'patient_id', 'name', 'age', 'gender', 'gender_display']


class RegionResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = RegionResult
        fields = [
            'id', 'region_name', 'region_label', 'model_type',
            'k1', 'k2', 'k3', 'k4', 'bpnd', 'r_squared',
            'r1', 'k2a', 'bpnd_stderr',
            'aic', 'aicc', 'bic', 'bpnd_zscore',
            'tac_json', 'fitted_tac_json',
        ]
        read_only_fields = fields


class KineticResultSerializer(serializers.ModelSerializer):
    region_results = RegionResultSerializer(many=True, read_only=True, source='task.region_results')
    model_type_display = serializers.CharField(source='get_model_type_display', read_only=True)
    recommended_model_display = serializers.CharField(source='get_recommended_model_display', read_only=True)

    class Meta:
        model = KineticResult
        fields = [
            'id', 'model_type', 'model_type_display', 'recommended_model', 'recommended_model_display',
            'k1', 'k2', 'k3', 'k4', 'bpnd', 'r_squared',
            'k1_stderr', 'k2_stderr', 'k3_stderr', 'k4_stderr',
            'bpnd_zscore', 'k1_zscore', 'k3_zscore',
            'r1', 'k2a', 'r1_stderr', 'k2a_stderr',
            'aic', 'aicc', 'bic',
            'fitting_data_json', 'model_params_json',
            'model_comparison_json', 'multi_region_json', 'heatmap_data_json',
            'pdf_report_url', 'region_results',
        ]
        read_only_fields = fields

    pdf_report_url = serializers.SerializerMethodField()

    def get_pdf_report_url(self, obj: KineticResult) -> str:
        if obj.pdf_report and hasattr(obj.pdf_report, 'url'):
            request = self.context.get('request')
            if request:
                return request.build_absolute_uri(obj.pdf_report.url)
            return obj.pdf_report.url
        return ''


class PETTaskUploadSerializer(serializers.Serializer):
    nifti_file = serializers.FileField(required=False)
    tracer_type = serializers.ChoiceField(
        choices=PETTask.TRACER_CHOICES,
        default='FDOPA',
        required=False,
    )
    model_type = serializers.ChoiceField(
        choices=PETTask.MODEL_CHOICES,
        default='AUTO',
        required=False,
    )
    multi_region = serializers.BooleanField(required=False, default=False)
    patient_id = serializers.CharField(required=False, allow_blank=True, max_length=64)
    patient_name = serializers.CharField(required=False, allow_blank=True, max_length=128)
    patient_age = serializers.IntegerField(required=False, allow_null=True)
    patient_gender = serializers.ChoiceField(
        choices=[('M', '男'), ('F', '女'), ('U', '未知')],
        required=False,
        default='U',
    )
    generate_synthetic = serializers.BooleanField(required=False, default=False)
    batch_task_id = serializers.CharField(required=False, allow_blank=True, max_length=64)

    MAX_FILE_SIZE = 500 * 1024 * 1024
    ALLOWED_EXTENSIONS = {'.nii', '.nii.gz', '.hdr'}

    def validate_nifti_file(self, value: UploadedFile) -> UploadedFile:
        if self.initial_data.get('generate_synthetic'):
            return value
        if value is None:
            return value
        if value.size > self.MAX_FILE_SIZE:
            raise serializers.ValidationError(
                f"文件大小超过限制 ({self.MAX_FILE_SIZE // 1024 // 1024}MB)"
            )
        name = value.name.lower()
        if not any(name.endswith(ext) for ext in self.ALLOWED_EXTENSIONS):
            raise serializers.ValidationError(
                f"不支持的文件格式，请上传: {', '.join(self.ALLOWED_EXTENSIONS)}"
            )
        return value

    def validate_patient_age(self, value):
        if value is not None and (value < 0 or value > 150):
            raise serializers.ValidationError("年龄必须在0-150之间")
        return value


class BatchUploadSerializer(serializers.Serializer):
    nifti_files = serializers.ListField(
        child=serializers.FileField(),
        required=False,
    )
    tracer_type = serializers.ChoiceField(
        choices=PETTask.TRACER_CHOICES,
        default='FDOPA',
        required=False,
    )
    model_type = serializers.ChoiceField(
        choices=PETTask.MODEL_CHOICES,
        default='AUTO',
        required=False,
    )
    multi_region = serializers.BooleanField(required=False, default=True)
    batch_name = serializers.CharField(required=False, allow_blank=True, max_length=256)
    description = serializers.CharField(required=False, allow_blank=True)
    generate_synthetic_count = serializers.IntegerField(required=False, min_value=1, max_value=20)

    def validate_nifti_files(self, value):
        if not value:
            return value
        for f in value:
            if f.size > PETTaskUploadSerializer.MAX_FILE_SIZE:
                raise serializers.ValidationError(
                    f"文件 {f.name} 超过大小限制 ({PETTaskUploadSerializer.MAX_FILE_SIZE // 1024 // 1024}MB)"
                )
            name = f.name.lower()
            if not any(name.endswith(ext) for ext in PETTaskUploadSerializer.ALLOWED_EXTENSIONS):
                raise serializers.ValidationError(
                    f"不支持的文件格式: {f.name}"
                )
        return value


class BatchTaskSerializer(serializers.ModelSerializer):
    status_display = serializers.CharField(source='get_status_display', read_only=True)
    tracer_display = serializers.CharField(source='get_tracer_type_display', read_only=True)
    model_type_display = serializers.CharField(source='get_model_type_display', read_only=True)
    task_count = serializers.IntegerField(read_only=True)

    class Meta:
        model = BatchTask
        fields = [
            'id', 'name', 'description', 'status', 'status_display',
            'tracer_type', 'tracer_display', 'model_type', 'model_type_display',
            'multi_region', 'total_tasks', 'completed_tasks', 'failed_tasks',
            'created_at', 'completed_at',
            'heatmap_data', 'comparison_table',
        ]
        read_only_fields = fields


class BatchTaskDetailSerializer(BatchTaskSerializer):
    tasks = serializers.SerializerMethodField()

    class Meta(BatchTaskSerializer.Meta):
        fields = BatchTaskSerializer.Meta.fields + ['tasks']

    def get_tasks(self, obj):
        from .models import PETTask
        tasks = PETTask.objects.filter(batch_task=obj).order_by('created_at')
        return PETTaskListSerializer(tasks, many=True, context=self.context).data


class PETTaskDetailSerializer(serializers.ModelSerializer):
    patient = PatientInfoSimpleSerializer(read_only=True)
    status_display = serializers.CharField(source='get_status_display', read_only=True)
    tracer_display = serializers.CharField(source='get_tracer_type_display', read_only=True)
    model_type_display = serializers.CharField(source='get_model_type_display', read_only=True)
    kinetic_result = KineticResultSerializer(read_only=True)
    nifti_file_url = serializers.SerializerMethodField()
    region_results = RegionResultSerializer(many=True, read_only=True)
    progress_percent = serializers.SerializerMethodField()

    class Meta:
        model = PETTask
        fields = [
            'id', 'patient', 'tracer_type', 'tracer_display',
            'model_type', 'model_type_display', 'multi_region',
            'status', 'status_display', 'error_message',
            'progress', 'progress_percent', 'progress_message',
            'nifti_file_url',
            'created_at', 'started_at', 'completed_at',
            'kinetic_result', 'region_results',
        ]
        read_only_fields = fields

    def get_nifti_file_url(self, obj: PETTask) -> str:
        if obj.nifti_file and hasattr(obj.nifti_file, 'url'):
            request = self.context.get('request')
            if request:
                return request.build_absolute_uri(obj.nifti_file.url)
            return obj.nifti_file.url
        return ''

    def get_progress_percent(self, obj: PETTask) -> int:
        if obj.status == 'COMPLETED':
            return 100
        if obj.status == 'FAILED':
            return 0
        return int((obj.progress or 0) * 100)


class PETTaskListSerializer(serializers.ModelSerializer):
    status_display = serializers.CharField(source='get_status_display', read_only=True)
    tracer_display = serializers.CharField(source='get_tracer_type_display', read_only=True)
    model_type_display = serializers.CharField(source='get_model_type_display', read_only=True)
    patient_name = serializers.CharField(source='patient.name', read_only=True, default='-')
    patient_id_display = serializers.CharField(source='patient.patient_id', read_only=True, default='-')
    has_result = serializers.BooleanField(read_only=True)
    bpnd = serializers.FloatField(source='kinetic_result.bpnd', read_only=True)
    r_squared = serializers.FloatField(source='kinetic_result.r_squared', read_only=True)
    recommended_model = serializers.CharField(source='kinetic_result.recommended_model', read_only=True)
    progress_percent = serializers.SerializerMethodField()

    class Meta:
        model = PETTask
        fields = [
            'id', 'patient_name', 'patient_id_display',
            'tracer_type', 'tracer_display',
            'model_type', 'model_type_display',
            'status', 'status_display',
            'progress', 'progress_percent', 'progress_message',
            'created_at', 'started_at', 'completed_at',
            'has_result', 'bpnd', 'r_squared', 'recommended_model',
        ]
        read_only_fields = fields

    def get_progress_percent(self, obj: PETTask) -> int:
        if obj.status == 'COMPLETED':
            return 100
        if obj.status == 'FAILED':
            return 0
        return int((obj.progress or 0) * 100)


class ReferencePopulationSerializer(serializers.ModelSerializer):
    gender_display = serializers.CharField(source='get_gender_display', read_only=True)
    tracer_display = serializers.CharField(source='get_tracer_type_display', read_only=True)

    class Meta:
        model = ReferencePopulation
        fields = '__all__'
        read_only_fields = ['id', 'created_at']


class ZScoreInterpretationSerializer(serializers.Serializer):
    bpnd = serializers.FloatField(required=False, allow_null=True)
    bpnd_zscore = serializers.FloatField(required=False, allow_null=True)
    interpretation = serializers.CharField(required=False, allow_blank=True)


class DiagnosticSummarySerializer(serializers.Serializer):
    task = PETTaskDetailSerializer(read_only=True)
    summary = serializers.DictField(read_only=True)


class ModelComparisonSerializer(serializers.Serializer):
    recommended = serializers.CharField()
    criterion = serializers.CharField()
    reason = serializers.CharField()
    delta = serializers.DictField()
    akaike_weights = serializers.DictField()
    values = serializers.DictField()
