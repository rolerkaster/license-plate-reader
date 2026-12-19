import json
import secrets
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Annotated, Literal, Protocol

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import MutableHeaders
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from werkzeug.security import check_password_hash, generate_password_hash

from .config import Settings
from .focus import CameraFocus, FocusArea
from .journal import Journal, Search
from .plates import display_plate, normalize
from .preview import TO_LATIN, Preview, Quality
from .tracking import RecognitionBackend
from .uploads import MAX_UPLOAD_BYTES, media_type, scan

WEB_DIR = Path(__file__).resolve().parent
MAX_FORM_BYTES = 16_384


@dataclass(frozen=True)
class Operator:
    password_hash: str
    secret_key: str

    @classmethod
    def temporary(cls) -> tuple["Operator", str]:
        password = secrets.token_urlsafe(12)
        return cls(generate_password_hash(password), secrets.token_hex(32)), password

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


def csrf_token(request: Request) -> str:
    if "csrf" not in request.session:
        request.session["csrf"] = secrets.token_urlsafe(24)
    return request.session["csrf"]


async def checked_form(request: Request) -> dict[str, str]:
    fields = {}
    async with request.form() as form:
        for key, value in form.multi_items():
            if isinstance(value, str):
                fields.setdefault(key, value)
    if not secrets.compare_digest(fields.get("csrf", "").encode(), csrf_token(request).encode()):
        raise HTTPException(400)
    return fields


class JournalHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if not scope["path"].startswith("/static/"):
                    headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Content-Security-Policy"] = (
                    "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
                )
            await send(message)

        await self.app(scope, receive, send_with_headers if scope["type"] == "http" else send)


class PreviewSource(Protocol):
    def wait_preview(self, previous: str | None) -> Preview | None: ...


@asynccontextmanager
async def uploaded_media(request: Request) -> AsyncIterator[Path | bytearray]:
    """Keep photos and frozen camera frames in RAM. Only video needs a seekable file."""
    stream = request.stream()
    data = bytearray()
    async for chunk in stream:
        data.extend(chunk)
        if len(data) >= 16:
            break
    kind = media_type(data)
    if kind == "photo":
        async for chunk in stream:
            data.extend(chunk)
        yield data
        return
    if kind != "video":
        raise HTTPException(415, "Неизвестный формат файла.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload"
        with path.open("wb") as target:
            await run_in_threadpool(target.write, data)
            data.clear()
            async for chunk in stream:
                await run_in_threadpool(target.write, chunk)
        yield path


def create_app(journal: Journal, operator: Operator, statuses: Callable[[], list[dict]], *,
               previews: Mapping[str, PreviewSource] | None = None, playing: Event | None = None,
               focus: CameraFocus | None = None,
               models: RecognitionBackend | None = None, settings: Settings | None = None) -> FastAPI:
    app = FastAPI(openapi_url=None, redirect_slashes=False, max_body_size=MAX_FORM_BYTES)
    app.add_middleware(SessionMiddleware, secret_key=operator.secret_key, same_site="strict", max_age=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"], www_redirect=False)
    app.add_middleware(JournalHeadersMiddleware)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=WEB_DIR / "templates")
    templates.env.filters.update(plate=display_plate, local_date=local_date)

    def redirect_to(route: str) -> RedirectResponse:
        return RedirectResponse(app.url_path_for(route), status_code=302)

    async def require_operator(request: Request) -> None:
        if not request.session.get("operator"):
            raise HTTPException(302, headers={"Location": app.url_path_for("login")})

    protected = APIRouter(dependencies=[Depends(require_operator)])

    @app.api_route("/login", methods=["GET", "HEAD", "POST"], response_class=HTMLResponse)
    async def login(request: Request) -> Response:
        if request.session.get("operator"):
            return redirect_to("index")
        error = None
        if request.method == "POST":
            fields = await checked_form(request)
            valid = await run_in_threadpool(check_password_hash, operator.password_hash, fields.get("password", ""))
            if fields.get("username") == "operator" and valid:
                request.session.clear()
                request.session["operator"] = True
                return redirect_to("index")
            error = "Проверьте имя пользователя и пароль."
        return templates.TemplateResponse(
            request, "login.html", {"csrf": csrf_token(request), "error": error}, status_code=401 if error else 200
        )

    upload_lock = Lock()

    async def upload(request: Request):
        if models is None or settings is None:
            raise HTTPException(404)
        token = request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(token.encode(), csrf_token(request).encode()):
            raise HTTPException(400)
        if not upload_lock.acquire(blocking=False):
            raise HTTPException(409, "Уже идёт проверка файла.")
        try:
            async with uploaded_media(request) as source:
                with closing(scan(source, models, settings)) as results:
                    yield results
        finally:
            upload_lock.release()

    @protected.post("/recognize", max_body_size=MAX_UPLOAD_BYTES)
    async def recognize(results: Annotated[Iterator[str], Depends(upload)]) -> Response:
        return StreamingResponse(results, media_type="application/x-ndjson")

    @protected.post("/logout")
    async def logout(request: Request) -> RedirectResponse:
        await checked_form(request)
        request.session.clear()
        return redirect_to("login")

    def journal_page(request: Request):
        query = dict(reversed(request.query_params.multi_items()))
        args = {key: query.get(key, "") for key in ("plate", "camera", "since", "until")}
        try:
            page = max(1, min(100_000, int(query.get("page", "1"))))
        except ValueError:
            page = 1
        try:
            since, until = parse_date(args["since"]), parse_date(args["until"])
            if since is not None and until is not None and since > until:
                raise ValueError
        except (ValueError, OverflowError, OSError):
            return args, page, [], False, "Проверьте период поиска."
        records, has_next = journal.search(Search(normalize(args["plate"]), args["camera"], since, until, page))
        return args, page, records, has_next, None

    @protected.api_route("/camera-status", methods=["GET", "HEAD"])
    def camera_status() -> list[dict]:
        rows = statuses()
        if focus is None or not previews:
            return rows
        result = []
        for row in rows:
            area = focus.get(row["id"])
            result.append(dict(row, focus=area.coordinates() if area else None))
        return result

    @protected.post("/camera-focus")
    async def camera_focus(request: Request) -> dict:
        form = await checked_form(request)
        camera = form.get("camera", "")
        if focus is None or not previews or camera not in previews:
            raise HTTPException(404)
        try:
            if form.get("action") == "set":
                area = FocusArea(*(float(form[key]) for key in ("left", "top", "right", "bottom")))
            elif form.get("action") == "reset":
                area = None
            else:
                raise ValueError
        except (ValueError, KeyError) as error:
            raise HTTPException(400, "Проверьте границы зоны поиска.") from error
        try:
            await run_in_threadpool(focus.set, camera, area)
        except OSError as error:
            raise HTTPException(503, "Не удалось записать настройки на диск.") from error
        return {"focus": area.coordinates() if area else None}

    @protected.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def index(request: Request) -> Response:
        args, page, records, has_next, error = journal_page(request)
        rows = camera_status()
        cameras = journal.cameras() | {camera["id"]: camera["name"] for camera in rows}
        return templates.TemplateResponse(
            request, "index.html",
            {"args": args, "page": page, "records": records, "has_next": has_next, "filter_error": error,
             "cameras": cameras, "statuses": rows, "csrf": csrf_token(request),
             "has_focus": focus is not None and bool(previews),
             "has_previews": bool(previews), "video": playing is not None,
             "max_upload_bytes": MAX_UPLOAD_BYTES,
             "inference_device": getattr(models, "device", None),
             "can_upload": models is not None and settings is not None,
             "playing": playing is not None and playing.is_set()},
        )

    @protected.api_route("/entries", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def entries(request: Request) -> Response:
        args, page, records, has_next, error = journal_page(request)
        return templates.TemplateResponse(
            request, "entries.html",
            {"args": args, "page": page, "records": records, "has_next": has_next, "filter_error": error},
        )

    @protected.get("/frame.jpg")
    def frame(request: Request, camera: str, quality: Quality = "hd",
              overlay: Literal["embedded", "separate"] = "embedded") -> Response:
        source = previews.get(camera) if previews else None
        if source is None:
            raise HTTPException(404)
        previous = request.headers.get("if-none-match")
        current = source.wait_preview(previous)
        if current is None:
            return Response(status_code=204)
        headers = {"ETag": current.tag}
        if current.tag == previous:
            return Response(status_code=304, headers=headers)
        if overlay == "separate":
            height, width = current.frame.shape[:2]
            headers["X-Source-Size"] = f"{width}x{height}"
            # Bound the header even in crowded scenes. Only confirmed plates are labelled.
            headers["X-Vehicles"] = json.dumps([
                [*box, text.translate(TO_LATIN)] for box, text in current.vehicles[:100]
            ], separators=(",", ":"))
        return Response(current.jpeg(quality, overlay=overlay == "embedded"),
                        media_type="image/jpeg", headers=headers)

    @protected.post("/playback")
    async def playback(request: Request) -> RedirectResponse:
        if playing is None:
            raise HTTPException(404)
        form = await checked_form(request)
        if form.get("action") == "play":
            playing.set()
        elif form.get("action") == "pause":
            playing.clear()
        else:
            raise HTTPException(400)
        return redirect_to("index")

    @protected.api_route("/snapshots/{record_id:int}.jpg", methods=["GET", "HEAD"])
    def snapshot(record_id: int) -> Response:
        image = journal.snapshot(record_id)
        if image is None:
            raise HTTPException(404)
        return Response(image, media_type="image/jpeg")

    app.include_router(protected)
    return app
