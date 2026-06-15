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

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    patient = models.ForeignKey(PatientInfo, on_delete=models.SET_NULL, null=True, blank=True, verbose_name='患者')
    tracer_type = models.CharField(max_length=32, choices=TRACER_CHOICES, default='FDOPA', verbose_name='示踪剂类型')
    nifti_file = models.FileField(upload_to='nifti/%Y/%m/%d/', verbose_name='NIfTI文件', max_length=500)
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default='PENDING', verbose_name='任务状态', db_index=True)
    error_message = models.TextField(verbose_name='错误信息', blank=True)
    celery_task_id = models.CharField(max_length=64, verbose_name='Celery任务ID', blank=True, db_index=True)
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


class KineticResult(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    task = models.OneToOneField(PETTask, on_delete=models.CASCADE, related_name='kinetic_result', verbose_name='关联任务')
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
    fitting_data_json = models.JSONField(verbose_name='拟合数据(TAC曲线)', default=dict)
    model_params_json = models.JSONField(verbose_name='模型附加参数', default=dict)
    pdf_report = models.FileField(upload_to='reports/%Y/%m/%d/', verbose_name='PDF报告', blank=True, max_length=500)
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='创建时间')

    class Meta:
        db_table = 'kinetic_result'
        ordering = ['-created_at']
        verbose_name = '动力学分析结果'
        verbose_name_plural = '动力学分析结果'

    def __str__(self):
        return f"Result for {self.task_id} - BPND={self.bpnd:.3f}" if self.bpnd else f"Result for {self.task_id}"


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
