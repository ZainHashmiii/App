"""FinSight AI website - Flask application factory."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from flask import Flask, jsonify, render_template, request, session

from finance_ai.config import DATA_DIR


def _secret_key(data_dir: Path) -> str:
    import os
    if os.environ.get("FINSIGHT_SECRET"):
        return os.environ["FINSIGHT_SECRET"]
    f = data_dir / ".secret_key"
    if not f.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


def create_app(data_dir: str | Path | None = None, testing: bool = False) -> Flask:
    from . import api, auth, pages, store

    data_dir = Path(data_dir or DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__)
    app.config.update(DATA_DIR=data_dir, SECRET_KEY=_secret_key(data_dir), TESTING=testing,
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                      SESSION_COOKIE_SECURE=os.environ.get("FINSIGHT_HTTPS") == "1",
                      MAX_CONTENT_LENGTH=5 * 1024 * 1024)
    app.extensions["store"] = store.Store(data_dir)
    auth.init_users(app)
    app.extensions["store"].ensure_base_model()

    @app.before_request
    def drop_unknown_session():
        """If the logged-in user is not in this instance's users table (e.g. serverless restart), log them out cleanly."""
        uid = session.get("uid")
        if uid and not request.path.startswith("/static/"):
            import sqlite3
            con = sqlite3.connect(str(data_dir / "users.db"))
            try:
                row = con.execute("SELECT username FROM users WHERE id=?", (uid,)).fetchone()
            finally:
                con.close()
            if row is None or row[0] != session.get("username"):
                session.clear()

    app.before_request(auth.csrf_protect)
    app.register_blueprint(pages.bp)
    app.register_blueprint(auth.bp)
    app.register_blueprint(api.bp, url_prefix="/api")

    @app.context_processor
    def inject():
        return {"csrf_token": auth.csrf_token(), "username": auth.current_username()}

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; "
                                                   "style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(404)
    def nf(_):
        if request.path.startswith("/api/"):
            return jsonify(error="not_found", message="Unknown API endpoint."), 404
        return render_template("error.html", code=404, message="That page does not exist."), 404

    @app.errorhandler(413)
    def too_big(_):
        return jsonify(error="too_large", message="File too large (limit 5 MB)."), 413

    @app.errorhandler(500)
    def boom(_):
        if request.path.startswith("/api/"):
            return jsonify(error="server_error", message="Something went wrong on the server."), 500
        return render_template("error.html", code=500, message="Something went wrong on our side."), 500

    return app
