import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from .journal import Journal, Search
from .plates import display_plate, normalize


@dataclass(frozen=True)
class Operator:
    password_hash: str
    secret_key: str

    @classmethod
    def create(cls, path: Path, password: str) -> None:
        operator = cls(generate_password_hash(password), secrets.token_hex(32))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            json.dump(vars(operator), file)

    @classmethod
    def load(cls, path: Path) -> "Operator":
        with path.open(encoding="utf-8") as file:
            return cls(**json.load(file))


def local_date(value: float | None) -> str:
    return "Не установлено" if value is None else datetime.fromtimestamp(value).strftime("%d.%m.%Y %H:%M:%S")


def parse_date(value: str) -> float | None:
    return datetime.fromisoformat(value).timestamp() if value else None


def create_app(journal: Journal, operator: Operator, statuses: Callable[[], list[dict]]) -> Flask:
    app = Flask(__name__)
    app.config.update(SECRET_KEY=operator.secret_key, SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE="Strict", TRUSTED_HOSTS=["127.0.0.1", "localhost"],
                      MAX_CONTENT_LENGTH=16_384)
    app.jinja_env.filters.update(plate=display_plate, local_date=local_date)

    def csrf_token() -> str:
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(24)
        return session["csrf"]

    def check_csrf() -> None:
        posted = request.form.get("csrf", "").encode()
        if not secrets.compare_digest(posted, csrf_token().encode()):
            abort(400)

    @app.before_request
    def require_operator():
        if request.endpoint not in {"login", "static", None} and not session.get("operator"):
            return redirect(url_for("login"))

    @app.after_request
    def response_headers(response):
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        return response

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("operator"):
            return redirect(url_for("index"))
        error = None
        if request.method == "POST":
            check_csrf()
            valid = check_password_hash(operator.password_hash, request.form.get("password", ""))
            if request.form.get("username") == "operator" and valid:
                session.clear()
                session["operator"] = True
                return redirect(url_for("index"))
            error = "Проверьте имя пользователя и пароль."
        return render_template("login.html", csrf=csrf_token(), error=error), 401 if error else 200

    @app.post("/logout")
    def logout():
        check_csrf()
        session.clear()
        return redirect(url_for("login"))

    def journal_page():
        args = {key: request.args.get(key, "") for key in ("plate", "camera", "since", "until")}
        page = max(1, min(100_000, request.args.get("page", 1, type=int)))
        try:
            since, until = parse_date(args["since"]), parse_date(args["until"])
            if since is not None and until is not None and since > until:
                raise ValueError
        except (ValueError, OverflowError, OSError):
            return args, page, [], False, "Проверьте период поиска."
        records, has_next = journal.search(Search(normalize(args["plate"]), args["camera"], since, until, page))
        return args, page, records, has_next, None

    @app.get("/")
    def index():
        args, page, records, has_next, error = journal_page()
        camera_status = statuses()
        cameras = journal.cameras() | {camera["id"]: camera["name"] for camera in camera_status}
        return render_template("index.html", args=args, page=page, records=records, has_next=has_next,
                               filter_error=error, cameras=cameras, statuses=camera_status, csrf=csrf_token())

    @app.get("/entries")
    def entries():
        args, page, records, has_next, error = journal_page()
        return render_template("entries.html", args=args, page=page, records=records, has_next=has_next,
                               filter_error=error)

    @app.get("/camera-status")
    def camera_status():
        return jsonify(statuses())

    @app.get("/snapshots/<int:record_id>.jpg")
    def snapshot(record_id: int):
        image = journal.snapshot(record_id)
        if image is None:
            abort(404)
        return Response(image, mimetype="image/jpeg")

    return app
