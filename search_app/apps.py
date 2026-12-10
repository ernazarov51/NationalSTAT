import os
from django.apps import AppConfig


class SearchAppConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "search_app"

    def ready(self):
        if os.environ.get("RUN_MAIN") == "true":
            from .search_engine import ModelEngine
            ModelEngine.get_instance()