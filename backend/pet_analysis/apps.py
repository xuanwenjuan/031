from django.apps import AppConfig


class PetAnalysisConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'pet_analysis'
    verbose_name = 'PET动力学分析'

    def ready(self):
        try:
            from .kinetic.reference_data import initialize_reference_database
            from django.db.utils import OperationalError, ProgrammingError
            try:
                from .models import ReferencePopulation
                if ReferencePopulation.objects.exists():
                    pass
            except (OperationalError, ProgrammingError):
                pass
        except Exception:
            pass
