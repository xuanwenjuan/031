from django.contrib import admin
from .models import PatientInfo, PETTask, KineticResult, ReferencePopulation


@admin.register(PatientInfo)
class PatientInfoAdmin(admin.ModelAdmin):
    list_display = ('patient_id', 'name', 'age', 'gender', 'created_at')
    search_fields = ('patient_id', 'name')
    list_filter = ('gender',)


@admin.register(PETTask)
class PETTaskAdmin(admin.ModelAdmin):
    list_display = ('id', 'patient', 'tracer_type', 'status', 'created_at', 'completed_at')
    list_filter = ('status', 'tracer_type', 'created_at')
    search_fields = ('id', 'celery_task_id')
    readonly_fields = ('created_at', 'started_at', 'completed_at')


@admin.register(KineticResult)
class KineticResultAdmin(admin.ModelAdmin):
    list_display = ('task', 'k1', 'k2', 'k3', 'k4', 'bpnd', 'r_squared', 'created_at')
    list_filter = ('created_at',)
    search_fields = ('task__id',)
    readonly_fields = ('created_at',)


@admin.register(ReferencePopulation)
class ReferencePopulationAdmin(admin.ModelAdmin):
    list_display = ('tracer_type', 'gender', 'age_min', 'age_max', 'sample_size', 'bpnd_mean', 'bpnd_std')
    list_filter = ('tracer_type', 'gender')
