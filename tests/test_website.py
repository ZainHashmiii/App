"""End-to-end tests of the website backend using Flask's test client."""
import io
import re

import pytest

from website import create_app

TOK = "test-token"


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    return create_app(tmp_path_factory.mktemp("site"), testing=True)


def new_client(app):
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = TOK
    return c


def seed(c):
    """Logging in/out rotates the session (good security); tests re-seed a known CSRF token afterwards."""
    with c.session_transaction() as s:
        s["csrf"] = TOK


def form(c, path, **data):
    seed(c)
    r = c.post(path, data={**data, "csrf_token": TOK})
    seed(c)
    return r


def register(c, name, pw="correct-horse-1"):
    return form(c, "/register", username=name, password=pw, confirm=pw)


def api(c, method, path, **kw):
    headers = {"X-CSRF-Token": TOK}
    return getattr(c, method)("/api" + path, headers=headers, **kw)


@pytest.fixture(scope="session")
def demo_client(app):
    c = new_client(app)
    assert register(c, "alice").status_code == 302
    assert api(c, "post", "/demo/load").status_code == 200
    return c


# ------------------------------------------------------------------ auth & security
def test_pages_require_login(app):
    c = new_client(app)
    assert c.get("/dashboard").status_code == 302 and "/login" in c.get("/dashboard").headers["Location"]
    r = c.get("/api/overview")
    assert r.status_code == 401 and r.get_json()["error"] == "login_required"


def test_register_validation_and_duplicates(app):
    c = new_client(app)
    assert register(c, "x!").status_code == 400                         # bad username
    assert register(c, "bobby", "short").status_code == 400             # short password
    assert form(c, "/register", username="bobby", password="longenough1", confirm="different1").status_code == 400
    assert register(c, "bobby").status_code == 302
    c2 = new_client(app)
    assert register(c2, "BOBBY").status_code == 400                      # case-insensitive uniqueness


def test_login_logout_and_wrong_password(app):
    c = new_client(app)
    register(c, "carol")
    form(c, "/logout")
    assert api(c, "get", "/status").status_code == 401
    bad = form(c, "/login", username="carol", password="nope-nope")
    assert bad.status_code == 400
    good = form(c, "/login", username="carol", password="correct-horse-1")
    assert good.status_code == 302 and api(c, "get", "/status").status_code == 200


def test_csrf_blocks_posts_without_token(app):
    c = new_client(app)
    register(c, "dave")
    assert c.post("/api/demo/load").status_code == 400                    # no header
    assert c.post("/api/demo/load", headers={"X-CSRF-Token": "wrong"}).status_code == 400
    assert c.post("/logout").status_code == 400


def test_brute_force_lockout(app):
    c = new_client(app)
    register(c, "erin")
    form(c, "/logout")
    for _ in range(5):
        form(c, "/login", username="erin", password="wrong-pass")
    r = form(c, "/login", username="erin", password="correct-horse-1")
    assert r.status_code == 400 and b"Too many" in r.data


def test_open_redirect_is_blocked(app):
    c = new_client(app)
    register(c, "frank")
    form(c, "/logout")
    seed(c)
    r = c.post("/login?next=//evil.com", data={"username": "frank", "password": "correct-horse-1", "csrf_token": TOK})
    assert r.status_code == 302 and "evil.com" not in r.headers["Location"]


def test_security_headers(app):
    r = new_client(app).get("/login")
    assert r.headers["X-Frame-Options"] == "DENY" and "script-src 'self'" in r.headers["Content-Security-Policy"]


# ------------------------------------------------------------------ users are isolated
def test_users_cannot_see_each_others_data(app, demo_client):
    other = new_client(app)
    register(other, "mallory")
    assert api(other, "get", "/overview").status_code == 409               # no data of her own
    assert api(other, "get", "/transactions").get_json()["total"] == 0
    assert api(demo_client, "get", "/transactions").get_json()["total"] > 500


def test_cannot_correct_someone_elses_transaction(app, demo_client):
    other = new_client(app)
    register(other, "trudy")
    victim_id = api(demo_client, "get", "/transactions").get_json()["rows"][0]["id"]
    api(other, "post", "/review", json={"corrections": [{"id": victim_id, "category": "Health"}]})
    row = [r for r in api(demo_client, "get", "/transactions?per_page=100").get_json()["rows"] if r["id"] == victim_id][0]
    assert row["label_source"] != "user"


# ------------------------------------------------------------------ data endpoints
def test_empty_account_gets_helpful_message(app):
    c = new_client(app)
    register(c, "newbie")
    r = api(c, "get", "/forecast")
    assert r.status_code == 409 and "demo" in r.get_json()["message"].lower()
    assert api(c, "get", "/status").get_json()["has_data"] is False


def test_overview(demo_client):
    j = api(demo_client, "get", "/overview").get_json()
    assert len(j["months"]) >= 17 and j["kpi"]["income"] > 0 and 0 <= j["health"]["score"] <= 100
    assert j["insights"] and j["categories"]
    j2 = api(demo_client, "get", "/overview?month=" + j["months"][3]).get_json()
    assert j2["selected"] == j["months"][3]
    assert api(demo_client, "get", "/overview?month=garbage").get_json()["selected"] == j["months"][-1]


def test_transactions_filter_and_pagination(demo_client):
    j = api(demo_client, "get", "/transactions?category=Dining&per_page=10&page=2").get_json()
    assert j["page"] == 2 and len(j["rows"]) == 10 and all(r["category"] == "Dining" for r in j["rows"])
    q = api(demo_client, "get", "/transactions?q=netflix").get_json()
    assert q["total"] > 5 and all("netflix" in r["description"].lower() for r in q["rows"])
    r = api(demo_client, "get", "/transactions/export")
    assert r.mimetype == "text/csv" and r.data.startswith(b"date,description")


def test_forecast_anomalies_budget_model(demo_client):
    f = api(demo_client, "get", "/forecast").get_json()
    assert f["ready"] and len(f["forecast"]["months"]) == 3 and f["leaderboard"] and f["categories"]
    a = api(demo_client, "get", "/anomalies").get_json()
    assert a["count"] > 5 and a["top"] and a["points"]
    b = api(demo_client, "get", "/budget/suggest?target=0.15").get_json()
    assert b["rows"] and b["summary"]["income"] > 0
    m = api(demo_client, "get", "/model").get_json()
    assert m["holdout"]["accuracy"] > 0.9 and m["stress"]["accuracy"] > 0.5 and m["confusion"]


def test_budget_save_and_progress(demo_client):
    assert api(demo_client, "post", "/budget/save", json={"budgets": {"Dining": 9000, "Bogus": 1}}).get_json()["saved"] == 1
    b = api(demo_client, "get", "/budget/suggest").get_json()
    assert b["saved"] == {"Dining": 9000.0} and b["progress"][0]["category"] == "Dining"
    assert api(demo_client, "post", "/budget/save", json={"budgets": {"Dining": "abc"}}).status_code == 400


def test_whatif_and_goals(demo_client):
    base = api(demo_client, "get", "/whatif/base").get_json()
    assert base["categories"]
    r = api(demo_client, "post", "/whatif", json={"cuts": {"Dining": 50}, "income_change": 5, "goal_target": 200000}).get_json()
    assert r["monthly_gain"] > 0 and r["by_category"]
    p = api(demo_client, "post", "/goal/plan", json={"target": 400000, "saved": 100000, "months": 8}).get_json()
    assert 0 <= p["probability"] <= 1
    api(demo_client, "post", "/goals", json={"name": "Laptop", "target": 250000, "saved": 20000, "months": 9})
    goals = api(demo_client, "get", "/goals").get_json()["goals"]
    assert goals[0]["name"] == "Laptop"
    assert api(demo_client, "delete", f"/goals/{goals[0]['id']}").status_code == 200
    assert api(demo_client, "get", "/goals").get_json()["goals"] == []


def test_assistant(demo_client):
    j = api(demo_client, "post", "/ask", json={"question": "Why did my spending change last month?"}).get_json()
    assert j["intent"] == "why" and "PKR" in j["text"] and j["table"]["columns"]
    assert api(demo_client, "post", "/ask", json={"question": ""}).status_code == 400
    assert api(demo_client, "post", "/ask", json={"question": "sing a song"}).get_json()["intent"] == "help"


def test_predict_endpoint(demo_client):
    j = api(demo_client, "post", "/predict", json={"description": "POS PURCHASE IMTIAZ SUPER MARKET", "amount": -4500}).get_json()
    assert j["category"] == "Groceries" and j["explanation"]
    assert api(demo_client, "post", "/predict", json={"description": ""}).status_code == 400


def test_import_review_retrain_flow(app):
    c = new_client(app)
    register(c, "gina")
    api(c, "post", "/demo/load")
    csv = ("Transaction Date,Narration,Withdrawal,Deposit\n20/10/2026,QWXZ TRADERS,\"1,500\",\n"
           "21/10/2026,Salary,,\"160,000\"\n22/10/2026,Total,,\n").encode()
    r = api(c, "post", "/import", data={"file": (io.BytesIO(csv), "stmt.csv"), "positive_means_expense": "false"},
            content_type="multipart/form-data").get_json()
    assert r["imported"] == 2 and r["dropped"] == 1 and r["mapping"]["debit"] == "Withdrawal"
    again = api(c, "post", "/import", data={"file": (io.BytesIO(csv), "stmt.csv")}, content_type="multipart/form-data").get_json()
    assert again["imported"] == 0 and again["duplicates_skipped"] == 2
    q = api(c, "get", "/review").get_json()
    row = [x for x in q["rows"] if "QWXZ" in x["description"]]
    assert row, "unfamiliar merchant should wait in the review queue"
    assert api(c, "post", "/review", json={"corrections": [{"id": row[0]["id"], "category": "Health"}]}).get_json()["updated"] == 1
    p = api(c, "post", "/predict", json={"description": "QWXZ TRADERS", "amount": -1500}).get_json()
    assert p["category"] == "Health" and p["from_memory"] is True
    assert api(c, "get", "/model").get_json()["memory_size"] >= 1


def test_import_errors(app):
    c = new_client(app)
    register(c, "hank")
    assert api(c, "post", "/import", data={}, content_type="multipart/form-data").status_code == 400
    bad = api(c, "post", "/import", data={"file": (io.BytesIO(b"foo,bar\n1,2\n"), "x.csv")}, content_type="multipart/form-data")
    assert bad.status_code == 400 and "Could not find" in bad.get_json()["message"]


def test_clear_data_and_reload(app):
    c = new_client(app)
    register(c, "ivan")
    assert api(c, "post", "/demo/load").status_code == 200
    assert api(c, "post", "/demo/load").status_code == 409
    api(c, "post", "/data/clear")
    assert api(c, "get", "/status").get_json()["has_data"] is False
    assert api(c, "post", "/demo/load").status_code == 200


def test_unknown_api_route_is_json(app):
    c = new_client(app)
    register(c, "judy")
    r = c.get("/api/nope")
    assert r.status_code == 404 and r.get_json()["error"] == "not_found"
