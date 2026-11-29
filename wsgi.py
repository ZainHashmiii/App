"""Production entry point:  gunicorn wsgi:app --preload --workers 2 --timeout 120"""
import warnings

warnings.filterwarnings("ignore")

from website import create_app  # noqa: E402

app = create_app()
