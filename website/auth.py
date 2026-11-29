"""Accounts, sessions, CSRF protection."""
from __future__ import annotations

import hmac
import re
import secrets
import sqlite3
import threading
import time
from functools import wraps

from flask import (Blueprint, current_app, jsonify, redirect, render_template, request, session,
                   url_for)
from werkzeug.security import check_password_hash, generate_password_hash

bp = Blueprint("auth", __name__)
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,30}$")
_fails: dict = {}
_fail_lock = threading.Lock()
MAX_FAILS, WINDOW = 5, 300


# ---- users database
def _users_db():
    con = sqlite3.connect(str(current_app.config["DATA_DIR"] / "users.db"))
    con.row_factory = sqlite3.Row
    return con


def init_users(app) -> None:
    con = sqlite3.connect(str(app.config["DATA_DIR"] / "users.db"))
    con.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, username_lc TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    con.commit()
    con.close()


def current_user_id():
    return session.get("uid")


def current_username():
    return session.get("username")


def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **k):
        if not current_user_id():
            if request.path.startswith("/api/"):
                return jsonify(error="login_required", message="Please log in."), 401
            return redirect(url_for("auth.login", next=request.path))
        return fn(*a, **k)
    return wrapper


# ---- CSRF
def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


def csrf_protect():
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
        if not sent or not hmac.compare_digest(sent, session.get("csrf", "")):
            if request.path.startswith("/api/"):
                return jsonify(error="csrf", message="Security token missing or expired. Refresh the page."), 400
            return render_template("error.html", code=400, message="Security token missing or expired. Go back and try again."), 400


def _safe_next(target: str | None) -> str:
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return url_for("pages.dashboard")


def _throttled(key) -> bool:
    now = time.time()
    with _fail_lock:
        count, first = _fails.get(key, (0, now))
        if now - first > WINDOW:
            _fails.pop(key, None)
            return False
        return count >= MAX_FAILS


def _record_fail(key) -> None:
    now = time.time()
    with _fail_lock:
        if len(_fails) > 5000:                      # keep memory bounded
            _fails.clear()
        count, first = _fails.get(key, (0, now))
        if now - first > WINDOW:
            count, first = 0, now
        _fails[key] = (count + 1, first)


# ---- routes
@bp.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
        if not USERNAME_RE.match(username):
            error = "Username must be 3-30 characters: letters, numbers or underscore."
        elif len(pw) < 8:
            error = "Password must be at least 8 characters."
        elif pw != pw2:
            error = "Passwords do not match."
        else:
            con = _users_db()
            try:
                cur = con.execute("INSERT INTO users(username, username_lc, password_hash) VALUES (?,?,?)",
                                  (username, username.lower(), generate_password_hash(pw)))
                con.commit()
                uid = cur.lastrowid
            except sqlite3.IntegrityError:
                error, uid = "That username is already taken.", None
            finally:
                con.close()
            if uid:
                current_app.extensions["store"].ensure_user(uid)
                session.clear()
                session.update(uid=uid, username=username)
                return redirect(url_for("pages.dashboard"))
    return render_template("register.html", error=error), (400 if error else 200)


@bp.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        key = (request.remote_addr, username.lower())
        if _throttled(key):
            error = "Too many failed attempts. Please wait a few minutes and try again."
        else:
            con = _users_db()
            row = con.execute("SELECT * FROM users WHERE username_lc=?", (username.lower(),)).fetchone()
            con.close()
            if row and check_password_hash(row["password_hash"], request.form.get("password", "")):
                _fails.pop(key, None)
                nxt = _safe_next(request.args.get("next"))
                session.clear()
                session.update(uid=row["id"], username=row["username"])
                current_app.extensions["store"].ensure_user(row["id"])
                return redirect(nxt)
            _record_fail(key)
            error = "Incorrect username or password."
    return render_template("login.html", error=error), (400 if error else 200)


@bp.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("pages.landing"))
