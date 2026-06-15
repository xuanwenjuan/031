from django.db import models
import uuid


class PatientInfo(models.Model):
    GENDER_CHOICES = [
        ('M', '男'),
        ('F', '女'),
        ('U', '未知'),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    patient_id = models.CharField(max_length=64, verbose_name='患者编号', blank=True)
    name = models.CharField(max_length=128, verbose_name='姓名', blank=True)
    age = models.IntegerField(verbose_name='年龄', null=True, blank=True)
    gender = models.CharField(max_length=1, choices=GENDER_CHOICES, default='U', verbose_name='性别')
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间')

    class Meta:
        db_table = 'patient_info'
        ordering = ['-created_at']
        verbose_name = '患者信息'
        verbose_name_plural = '患者信息'

    def __str__(self):
        return f"{self.patient_id or self.id} - {self.name or '匿名'}"


class PETTask(models.Model):
    STATUS_CHOICES = [
        ('PENDING', '等待中'),
        ('UPLOADED', '已上传'),
        ('PROCESSING', '处理中'),
        ('COMPLETED', '已完成'),
        ('FAILED', '失败'),
    ]

    TRACER_CHOICES = [
        ('FDOPA', '18F-DOPA'),
        ('CFT', '11C-CFT'),
        ('DTBZ', '11C-DTBZ'),
        ('RACLOPRIDE', '11C-Raclopride'),
        ('OTHER', '其他'),
    ]

    MODEL_CHOICES = [
        ('AUTO', '自动选择 (AICc推荐)'),
        ('2TCM', '两组织房室模型 (2TCM)'),
        ('SRTM', '简化参考组织模型 (SRTM)'),
        ('BOTH', '双模型对比分析'),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    patient = models.ForeignKey(PatientInfo, on_delete=models.SET_NULL, null=True, blank=True, verbose_name='患者')
    tracer_type = models.CharField(max_length=32, choices=TRACER_CHOICES, default='FDOPA', verbose_name='示踪剂类型')
    nifti_file = models.FileField(upload_to='nifti/%Y/%m/%d/', verbose_name='NIfTI文件', max_length=500)
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default='PENDING', verbose_name='任务状态', db_index=True)
    model_type = models.CharField(max_length=16, choices=MODEL_CHOICES, default='AUTO', verbose_name='动力学模型')
    multi_region = models.BooleanField(default=False, verbose_name='多脑区分析')
    error_message = models.TextField(verbose_name='错误信息', blank=True)
    celery_task_id = models.CharField(max_length=64, verbose_name='Celery任务ID', blank=True, db_index=True)
    batch_task = models.ForeignKey('BatchTask', on_delete=models.SET_NULL, null=True, blank=True,
                                   related_name='tasks', verbose_name='所属批量任务')
    progress = models.FloatField(default=0.0, verbose_name='处理进度 (0-1)')
    progress_message = models.CharField(max_length=256, blank=True, verbose_name='进度消息')
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间', db_index=True)
    started_at = models.DateTimeField(null=True, blank=True, verbose_name='开始时间')
    completed_at = models.DateTimeField(null=True, blank=True, verbose_name='完成时间')

    class Meta:
        db_table = 'pet_task'
        ordering = ['-created_at']
        verbose_name = 'PET分析任务'
        verbose_name_plural = 'PET分析任务'

    def __str__(self):
        return f"Task {self.id} - {self.status}"


class BatchTask(models.Model):
    STATUS_CHOICES = [
        ('PENDING', '等待中'),
        ('PROCESSING', '处理中'),
        ('COMPLETED', '已完成'),
        ('PARTIAL', '部分完成'),
        ('FAILED', '失败'),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=256, verbose_name='批量任务名称', blank=True)
    description = models.TextField(verbose_name='描述', blank=True)
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default='PENDING',
                              verbose_name='状态', db_index=True)
    tracer_type = models.CharField(max_length=32, choices=PETTask.TRACER_CHOICES,
                                   default='FDOPA', verbose_name='示踪剂类型')
    model_type = models.CharField(max_length=16, choices=PETTask.MODEL_CHOICES,
                                  default='AUTO', verbose_name='动力学模型')
    multi_region = models.BooleanField(default=True, verbose_name='多脑区分析')
    total_tasks = models.IntegerField(default=0, verbose_name='总任务数')
    completed_tasks = models.IntegerField(default=0, verbose_name='已完成任务数')
    failed_tasks = models.IntegerField(default=0, verbose_name='失败任务数')
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间', db_index=True)
    completed_at = models.DateTimeField(null=True, blank=True, verbose_name='完成时间')
    heatmap_data = models.JSONField(verbose_name='热图数据', default=dict, blank=True)
    comparison_table = models.JSONField(verbose_name='对比表格数据', default=dict, blank=True)

    class Meta:
        db_table = 'batch_task'
        ordering = ['-created_at']
        verbose_name = '批量分析任务'
        verbose_name_plural = '批量分析任务'

    def __str__(self):
        return f"Batch {self.id} - {self.name or '未命名'} ({self.completed_tasks}/{self.total_tasks})"


class KineticResult(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    task = models.OneToOneField(PETTask, on_delete=models.CASCADE, related_name='kinetic_result', verbose_name='关联任务')
    model_type = models.CharField(max_length=16, choices=PETTask.MODEL_CHOICES, default='2TCM',
                                  verbose_name='使用模型')
    recommended_model = models.CharField(max_length=16, choices=PETTask.MODEL_CHOICES,
                                         null=True, blank=True, verbose_name='推荐模型')
    k1 = models.FloatField(verbose_name='K1 (mL/cm³/min)', null=True, blank=True)
    k2 = models.FloatField(verbose_name='k2 (1/min)', null=True, blank=True)
    k3 = models.FloatField(verbose_name='k3 (1/min)', null=True, blank=True)
    k4 = models.FloatField(verbose_name='k4 (1/min)', null=True, blank=True)
    bpnd = models.FloatField(verbose_name='BPND', null=True, blank=True)
    r_squared = models.FloatField(verbose_name='R²拟合优度', null=True, blank=True)
    k1_stderr = models.FloatField(verbose_name='K1标准误', null=True, blank=True)
    k2_stderr = models.FloatField(verbose_name='k2标准误', null=True, blank=True)
    k3_stderr = models.FloatField(verbose_name='k3标准误', null=True, blank=True)
    k4_stderr = models.FloatField(verbose_name='k4标准误', null=True, blank=True)
    bpnd_zscore = models.FloatField(verbose_name='BPND Z-score', null=True, blank=True)
    k1_zscore = models.FloatField(verbose_name='K1 Z-score', null=True, blank=True)
    k3_zscore = models.FloatField(verbose_name='k3 Z-score', null=True, blank=True)
    r1 = models.FloatField(verbose_name='R1 (SRTM)', null=True, blank=True)
    k2a = models.FloatField(verbose_name='k2a (SRTM)', null=True, blank=True)
    r1_stderr = models.FloatField(verbose_name='R1标准误', null=True, blank=True)
    k2a_stderr = models.FloatField(verbose_name='k2a标准误', null=True, blank=True)
    aic = models.FloatField(verbose_name='AIC', null=True, blank=True)
    aicc = models.FloatField(verbose_name='AICc', null=True, blank=True)
    bic = models.FloatField(verbose_name='BIC', null=True, blank=True)
    fitting_data_json = models.JSONField(verbose_name='拟合数据(TAC曲线)', default=dict)
    model_params_json = models.JSONField(verbose_name='模型附加参数', default=dict)
    model_comparison_json = models.JSONField(verbose_name='模型比较数据', default=dict)
    multi_region_json = models.JSONField(verbose_name='多脑区分析数据', default=dict)
    heatmap_data_json = models.JSONField(verbose_name='热图数据', default=dict)
    pdf_report = models.FileField(upload_to='reports/%Y/%m/%d/', verbose_name='PDF报告', blank=True, max_length=500)
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间')

    class Meta:
        db_table = 'kinetic_result'
        ordering = ['-created_at']
        verbose_name = '动力学分析结果'
        verbose_name_plural = '动力学分析结果'

    def __str__(self):
        return f"Result for {self.task_id} - BPND={self.bpnd:.3f}" if self.bpnd else f"Result for {self.task_id}"


class RegionResult(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    task = models.ForeignKey(PETTask, on_delete=models.CASCADE, related_name='region_results',
                             verbose_name='关联任务', db_index=True)
    region_name = models.CharField(max_length=64, verbose_name='脑区名称', db_index=True)
    region_label = models.CharField(max_length=128, verbose_name='脑区标签', blank=True)
    model_type = models.CharField(max_length=16, choices=PETTask.MODEL_CHOICES, default='SRTM',
                                  verbose_name='模型类型')
    k1 = models.FloatField(verbose_name='K1', null=True, blank=True)
    k2 = models.FloatField(verbose_name='k2', null=True, blank=True)
    k3 = models.FloatField(verbose_name='k3', null=True, blank=True)
    k4 = models.FloatField(verbose_name='k4', null=True, blank=True)
    bpnd = models.FloatField(verbose_name='BPND', null=True, blank=True)
    r_squared = models.FloatField(verbose_name='R²', null=True, blank=True)
    r1 = models.FloatField(verbose_name='R1', null=True, blank=True)
    k2a = models.FloatField(verbose_name='k2a', null=True, blank=True)
    bpnd_stderr = models.FloatField(verbose_name='BPND标准误', null=True, blank=True)
    aic = models.FloatField(verbose_name='AIC', null=True, blank=True)
    aicc = models.FloatField(verbose_name='AICc', null=True, blank=True)
    bic = models.FloatField(verbose_name='BIC', null=True, blank=True)
    bpnd_zscore = models.FloatField(verbose_name='BPND Z-score', null=True, blank=True)
    tac_json = models.JSONField(verbose_name='TAC曲线数据', default=list, blank=True)
    fitted_tac_json = models.JSONField(verbose_name='拟合曲线数据', default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间')

    class Meta:
        db_table = 'region_result'
        ordering = ['task', '-bpnd']
        unique_together = ('task', 'region_name', 'model_type')
        verbose_name = '脑区分析结果'
        verbose_name_plural = '脑区分析结果'

    def __str__(self):
        return f"{self.region_name} - {self.model_type} - BPND={self.bpnd:.3f}" if self.bpnd else f"{self.region_name} - {self.model_type}"


class ReferencePopulation(models.Model):
    GENDER_CHOICES = [
        ('M', '男'),
        ('F', '女'),
        ('B', '男女综合'),
    ]

    TRACER_CHOICES = [
        ('FDOPA', '18F-DOPA'),
        ('CFT', '11C-CFT'),
        ('DTBZ', '11C-DTBZ'),
        ('RACLOPRIDE', '11C-Raclopride'),
        ('OTHER', '其他'),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    tracer_type = models.CharField(max_length=32, choices=TRACER_CHOICES, verbose_name='示踪剂类型', db_index=True)
    gender = models.CharField(max_length=1, choices=GENDER_CHOICES, default='B', verbose_name='性别分组', db_index=True)
    age_min = models.IntegerField(verbose_name='最小年龄', default=0)
    age_max = models.IntegerField(verbose_name='最大年龄', default=100)
    sample_size = models.IntegerField(verbose_name='样本量', default=100)
    bpnd_mean = models.FloatField(verbose_name='BPND均值')
    bpnd_std = models.FloatField(verbose_name='BPND标准差')
    k1_mean = models.FloatField(verbose_name='K1均值')
    k1_std = models.FloatField(verbose_name='K1标准差')
    k2_mean = models.FloatField(verbose_name='k2均值')
    k2_std = models.FloatField(verbose_name='k2标准差')
    k3_mean = models.FloatField(verbose_name='k3均值')
    k3_std = models.FloatField(verbose_name='k3标准差')
    k4_mean = models.FloatField(verbose_name='k4均值')
    k4_std = models.FloatField(verbose_name='k4标准差')
    description = models.TextField(verbose_name='说明', blank=True)
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间')

    class Meta:
        db_table = 'reference_population'
        unique_together = ('tracer_type', 'gender', 'age_min', 'age_max')
        ordering = ['tracer_type', 'gender', 'age_min']
        verbose_name = '参考人群数据'
        verbose_name_plural = '参考人群数据'

    def __str__(self):
        return f"{self.tracer_type} {self.get_gender_display()} {self.age_min}-{self.age_max}岁"
