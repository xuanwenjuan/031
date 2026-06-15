from django.urls import path, include
from rest_framework.routers import DefaultRouter

from .views import (
    PatientInfoViewSet,
    PETTaskViewSet,
    KineticResultViewSet,
    ReferencePopulationViewSet,
    BatchTaskViewSet,
    RegionResultViewSet,
    initialize_reference_data,
    generate_synthetic_preview,
    api_health,
)

router = DefaultRouter()
router.register(r'patients', PatientInfoViewSet, basename='patient')
router.register(r'tasks', PETTaskViewSet, basename='task')
router.register(r'results', KineticResultViewSet, basename='result')
router.register(r'reference-data', ReferencePopulationViewSet, basename='referencedata')
router.register(r'batch-tasks', BatchTaskViewSet, basename='batchtask')
router.register(r'region-results', RegionResultViewSet, basename='regionresult')

urlpatterns = [
    path('', include(router.urls)),
    path('health/', api_health, name='api-health'),
    path('init-reference/', initialize_reference_data, name='init-reference'),
    path('synthetic-preview/', generate_synthetic_preview, name='synthetic-preview'),
]
