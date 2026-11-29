"""HTML pages."""
from __future__ import annotations

import os

from flask import Blueprint, redirect, render_template, url_for

from .auth import current_user_id, login_required

bp = Blueprint("pages", __name__)

NAV = [("dashboard", "Overview", "/dashboard"), ("ask", "Ask AI", "/ask"), ("transactions", "Transactions", "/transactions"),
       ("forecast", "Forecast", "/forecast"), ("anomalies", "Anomalies", "/anomalies"),
       ("budget", "Budget & Goals", "/budget"), ("model", "Model Lab", "/model"), ("settings", "Settings", "/settings")]


@bp.get("/")
def landing():
    if current_user_id():
        return redirect(url_for("pages.dashboard"))
    return render_template("landing.html")


def _page(name: str, title: str):
    return render_template(f"{name}.html", page=name, title=title, nav=NAV,
                           llm=bool(os.environ.get("ANTHROPIC_API_KEY")))


def _route(name: str, title: str):
    def view():
        return _page(name, title)
    view.__name__ = f"{name}_view"
    bp.add_url_rule(f"/{name}", endpoint=name, view_func=login_required(view))


for _n, _t in [("dashboard", "Overview"), ("ask", "Ask AI"), ("transactions", "Transactions"), ("forecast", "Forecast"),
               ("anomalies", "Anomalies"), ("budget", "Budget & Goals"), ("model", "Model Lab"), ("settings", "Settings")]:
    _route(_n, _t)
