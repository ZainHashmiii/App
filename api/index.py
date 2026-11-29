"""Vercel entry point: exposes the Flask app as a serverless function."""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from website import create_app  # noqa: E402

app = create_app()
