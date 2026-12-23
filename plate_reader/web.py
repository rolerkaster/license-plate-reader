import json
import secrets
import sqlite3
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, closing
from datetime import datetime
from ipaddress import IPv4Interface, IPv4Network, ip_address
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import FPS_CHOICES, Settings
from .focus import CameraFocus, FocusArea
from .journal import Journal, Search
from .plates import display_plate, normalize
from .preview import TO_LATIN, Preview, Quality
from .tracking import RecognitionBackend
from .uploads import MAX_UPLOAD_BYTES, media_type, scan

WEB_DIR = Path(__file__).resolve().parent
MAX_FORM_BYTES = 16_384


def local_date(value: float | None) -> str:
    return "Не установлено" if value is None else datetime.fromtimestamp(value).strftime("%d.%m.%Y %H:%M:%S")


def parse_date(value: str) -> float | None:
    return datetime.fromisoformat(value).timestamp() if value else None


class VPNMiddleware:
    def __init__(self, app: ASGIApp, network: IPv4Network) -> None:
        self.app = app
        self.network = network

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            client = scope.get("client")
            if not client or ip_address(client[0]) not in self.network:
                await Response(status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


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
                headers["Cross-Origin-Resource-Policy"] = "same-origin"
                headers["Content-Security-Policy"] = (
                    "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
                )
            await send(message)

        await self.app(scope, receive, send_with_headers if scope["type"] == "http" else send)


class PreviewSource(Protocol):
    def wait_preview(self, previous: str | None) -> Preview | None: ...

    def set_fps(self, fps: int | None) -> None: ...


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


def create_app(journal: Journal, statuses: Callable[[], list[dict]], *,
               vpn: IPv4Interface | None = None,
               previews: Mapping[str, PreviewSource] | None = None,
               focus: CameraFocus | None = None,
               models: RecognitionBackend | None = None, settings: Settings | None = None) -> FastAPI:
    app = FastAPI(openapi_url=None, redirect_slashes=False, max_body_size=MAX_FORM_BYTES)
    hosts = [str(vpn.ip)] if vpn else ["127.0.0.1", "localhost"]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts, www_redirect=False)
    if vpn:
        app.add_middleware(VPNMiddleware, network=vpn.network)
    app.add_middleware(JournalHeadersMiddleware)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=WEB_DIR / "templates")
    templates.env.filters.update(plate=display_plate, local_date=local_date)

    upload_lock = Lock()
    fps_lock = Lock()
    csrf_token = secrets.token_urlsafe(24)

    def check_csrf(token: str) -> None:
        if not secrets.compare_digest(token.encode(), csrf_token.encode()):
            raise HTTPException(400)

    async def upload(request: Request):
        if models is None or settings is None:
            raise HTTPException(404)
        check_csrf(request.headers.get("X-CSRF-Token", ""))
        if not upload_lock.acquire(blocking=False):
            raise HTTPException(409, "Уже идёт проверка файла.")
        try:
            async with uploaded_media(request) as source:
                with closing(scan(source, models, settings)) as results:
                    yield results
        finally:
            upload_lock.release()

    @app.post("/recognize", max_body_size=MAX_UPLOAD_BYTES)
    async def recognize(results: Annotated[Iterator[str], Depends(upload)]) -> Response:
        return StreamingResponse(results, media_type="application/x-ndjson")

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

    @app.api_route("/camera-status", methods=["GET", "HEAD"])
    def camera_status() -> list[dict]:
        rows = statuses()
        if focus is None or not previews:
            return rows
        result = []
        for row in rows:
            area = focus.get(row["id"])
            result.append(dict(row, focus=area.coordinates() if area else None))
        return result

    async def checked_form(request: Request) -> dict[str, str]:
        async with request.form() as fields:
            form = {key: value for key, value in fields.items() if isinstance(value, str)}
        check_csrf(form.get("csrf", ""))
        return form

    @app.post("/camera-fps")
    def camera_fps(form: Annotated[dict[str, str], Depends(checked_form)]) -> dict:
        camera = form.get("camera", "")
        if not previews or camera not in previews:
            raise HTTPException(404)
        value = form.get("fps")
        if value == "auto":
            fps = None
        elif value in {str(rate) for rate in FPS_CHOICES}:
            fps = int(value)
        else:
            raise HTTPException(400, "Выберите частоту кадров из списка.")
        # Keep the saved and live settings in the same order across browser tabs.
        with fps_lock:
            try:
                journal.set_camera_fps(camera, fps)
            except sqlite3.Error as error:
                raise HTTPException(503, "Не удалось сохранить частоту кадров.") from error
            previews[camera].set_fps(fps)
        return {"fps_mode": fps}

    @app.post("/camera-focus")
    async def camera_focus(form: Annotated[dict[str, str], Depends(checked_form)]) -> dict:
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

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def index(request: Request) -> Response:
        args, page, records, has_next, error = journal_page(request)
        rows = camera_status()
        cameras = journal.cameras() | {camera["id"]: camera["name"] for camera in rows}
        return templates.TemplateResponse(
            request, "index.html",
            {"args": args, "page": page, "records": records, "has_next": has_next, "filter_error": error,
             "cameras": cameras, "statuses": rows, "csrf": csrf_token, "fps_choices": FPS_CHOICES,
             "has_focus": focus is not None and bool(previews),
             "has_previews": bool(previews),
             "max_upload_bytes": MAX_UPLOAD_BYTES,
             "inference_device": getattr(models, "device", None),
             "can_upload": models is not None and settings is not None},
        )

    @app.api_route("/entries", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def entries(request: Request) -> Response:
        args, page, records, has_next, error = journal_page(request)
        return templates.TemplateResponse(
            request, "entries.html",
            {"args": args, "page": page, "records": records, "has_next": has_next, "filter_error": error},
        )

    @app.get("/frame.jpg")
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

    @app.api_route("/snapshots/{record_id:int}.jpg", methods=["GET", "HEAD"])
    def snapshot(record_id: int, vehicle: bool = False) -> Response:
        image = journal.snapshot(record_id, vehicle=vehicle)
        if image is None:
            raise HTTPException(404)
        return Response(image, media_type="image/jpeg")

    return app
