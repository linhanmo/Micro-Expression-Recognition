"""Web presentation of P6. All numbers and pixels come from the same model run."""

from __future__ import annotations

import base64
import json
import secrets
import threading
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory, session
from PIL import Image
from waitress import create_server
from werkzeug.exceptions import BadRequest, HTTPException

from .app_engine import Analyzer, back_project, overlay_field
from .common import CONFIG
from .regions import geometry
from .runtime import set_threads
from .sequence import scan_frames
from .web_clips import MAX_FILES, MAX_SCAN, MAX_UPLOAD, ClipStore, Library

UI = Path(__file__).with_name("webui")
LOCAL = ("127.0.0.1", "localhost", "::1")


def encode(rgb, *, preview=False):
    if preview:
        h, w = rgb.shape[:2]
        ratio = min(1, 1024 / max(w, h))
        if ratio < 1:
            rgb = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    ext, options = (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 90]) if preview else (".png", [])
    ok, encoded = cv2.imencode(ext, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), options)
    if not ok:
        raise ValueError("无法生成图像。")
    return encoded.tobytes()


def png(rgb):
    return "data:image/png;base64," + base64.b64encode(encode(rgb)).decode("ascii")


def preview_url(rgb):
    return "data:image/jpeg;base64," + base64.b64encode(encode(rgb, preview=True)).decode("ascii")


def render_frame(raw, reference, current, field, weights):
    if field is None:
        return {"raw": preview_url(raw)}
    return views(reference.raw, raw, reference.matrix, current.matrix, field, weights, preview=True)


def views(a, b, first, last, field, weights, *, preview=False):
    encode_image = preview_url if preview else png
    if preview and max(b.shape[:2]) > 720:
        h, w = b.shape[:2]
        scale = 720 / max(h, w)
        size = (round(w * scale), round(h * scale))
        b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
        last = last.copy()
        last[:, :2] *= [w / size[0], h / size[1]]
    relative = cv2.invertAffineTransform(last) @ np.vstack((first, [0, 0, 1]))
    aligned = cv2.warpAffine(
        a, relative, (b.shape[1], b.shape[0]), borderMode=cv2.BORDER_REFLECT_101
    )
    u, v = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (aligned, b))
    strain, _ = overlay_field(b, last, field)
    # Return the inverse-projected outlines for crisp native-size canvas labels,
    # including where the face is tilted. The browser only renders the annotations.
    paths = []
    if weights:
        theta = np.linspace(0, 2 * np.pi, 48 if preview else 96, endpoint=False)
        for cx, cy, rx, ry in geometry():
            pts = np.column_stack([cx + rx * np.cos(theta), cy + ry * np.sin(theta)])
            paths.append(back_project(last, pts).round(3).tolist())
    return {
        "raw": encode_image(b),
        "strain": encode_image(strain),
        "alignment": encode_image(np.stack((u, v, v), axis=2)),
        "paths": paths,
    }


class Inference:
    """Serialize access to the reusable detector, flow solver and model cache."""

    def __init__(self):
        self.lock = threading.Lock()
        self.engine = None

    @staticmethod
    def settings(data):
        model, seed = data.get("model", "E3"), data.get("seed", 2026)
        if (
            model not in ("E3", "E0")
            or type(seed) is not int
            or seed not in CONFIG["experiment"]["seeds"]
        ):
            raise ValueError("请选择支持的模型与种子。")
        return model, seed

    def stream(self, item, data):
        event, first, start, end = item.interval(data)
        model, seed = self.settings(data)
        fold = event.fold if event else ""
        with self.lock:
            if self.engine is None:
                self.engine = Analyzer()
            predictor = self.engine.predictor(model, seed, fold)
        for packet in scan_frames(
            item.source, first, start, end, self.engine.engine, predictor, self.lock, render_frame
        ):
            if packet["type"] == "complete":
                packet["result"].update(
                    input=item.name, matched_event=event.sample_id if event else None
                )
            yield packet

    def full_view(self, item, data):
        clip, fold = item.view_pair(data)
        model, seed = self.settings(data)
        with self.lock:
            if self.engine is None:
                self.engine = Analyzer()
            analysis = self.engine.analyze(clip, model, seed, fold)
        return views(
            analysis.raw_onset,
            analysis.raw_apex,
            *analysis.matrices,
            analysis.result.motion[2],
            analysis.result.weights,
        )

    def close(self):
        with self.lock:
            if self.engine is not None:
                self.engine.close()
                self.engine = None


def http_server(app, host, port):
    return create_server(
        app,
        host=host,
        port=port,
        threads=6,
        channel_timeout=90,
        max_request_body_size=MAX_UPLOAD + 1024 * 1024,
        asyncore_loop_timeout=0.25,
        channel_request_lookahead=1,
        clear_untrusted_proxy_headers=True,
    )


def payload():
    value = request.get_json(silent=True)
    if not isinstance(value, dict):
        raise BadRequest()
    return value


def create_app(*, library=None, base=None):
    app = Flask(__name__, static_folder=None)
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        SESSION_COOKIE_SAMESITE="Strict",
        SESSION_COOKIE_NAME="mer_session",
        MAX_CONTENT_LENGTH=MAX_UPLOAD,
        MAX_FORM_PARTS=MAX_FILES + 4,
        MAX_FORM_MEMORY_SIZE=2 * 1024 * 1024,
    )
    app.json.ensure_ascii = False
    library = library or Library()
    store = ClipStore(library, base)
    engine = Inference()
    app.extensions.update(clips=store, engine=engine)

    @app.after_request
    def headers(response):
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            }
        )
        return response

    @app.before_request
    def authorize():
        hostname = urlsplit(request.host_url).hostname
        if hostname not in LOCAL or request.remote_addr not in LOCAL:
            return jsonify(error="请从本机浏览器打开。"), 403
        if not request.path.startswith("/api/"):
            return None
        origin = request.headers.get("Origin")
        if (origin and urlsplit(origin).netloc != request.host) or request.headers.get(
            "X-MER"
        ) != "1":
            return jsonify(error="请从应用页面打开。"), 403
        if "owner" not in session:
            session["owner"] = secrets.token_urlsafe(20)

    @app.errorhandler(Exception)
    def handle(exc):
        if isinstance(exc, HTTPException):
            msg = (
                "上传总量需小于 256 MB，最多 2,000 张图片。"
                if exc.code == 413
                else "请求无法处理，请重新打开页面。"
            )
            return jsonify(error=msg), exc.code
        if type(exc) is LookupError:
            return jsonify(error=str(exc)), 404
        if isinstance(exc, FileNotFoundError):
            return jsonify(
                error="本机缺少模型或数据文件，请按 README 完成数据准备、LOSO 训练与全源库重训。"
            ), 400
        if isinstance(exc, ValueError):
            msg = str(exc)
            return jsonify(
                error=msg
                if any("\u4e00" <= c <= "\u9fff" for c in msg)
                else "无法处理该片段，请检查输入。"
            ), 400
        if isinstance(exc, (Image.UnidentifiedImageError, Image.DecompressionBombError, cv2.error)):
            return jsonify(error="图像无法解码或过大，请检查源文件。"), 400
        app.logger.exception("Could not process browser request")
        return jsonify(error="本次处理失败，请检查文件或在演示电脑上查看服务日志。"), 500

    @app.get("/")
    def home():
        return send_from_directory(UI, "index.html")

    @app.get("/ui/<name>")
    def ui(name):
        return send_from_directory(UI, name)

    @app.get("/api/config")
    def config():
        return jsonify(
            samples=[
                {
                    "id": e.sample_id,
                    "name": name,
                    "dataset": e.dataset,
                    "subject": e.subject,
                    "clip": e.short,
                    "onset": e.onset,
                    "offset": e.offset,
                }
                for e, name in library.samples.values()
            ],
            seeds=CONFIG["experiment"]["seeds"],
            max_scan=MAX_SCAN,
        )

    @app.post("/api/sample")
    def sample():
        return jsonify(store.sample(session["owner"], payload().get("id")))

    @app.post("/api/upload")
    def upload():
        return jsonify(store.upload(session["owner"], request.files.getlist("files")))

    @app.get("/api/clips/<key>/frame/<int:index>")
    def frame(key, index):
        with store.get(session["owner"], key) as item:
            return Response(encode(item.player.read(index), preview=True), mimetype="image/jpeg")

    @app.post("/api/clips/<key>/analyze")
    @app.post("/api/clips/<key>/scan")
    def scan(key):
        owner, data = session["owner"], payload()
        with store.get(owner, key) as item:
            item.interval(data)
            engine.settings(data)

        disconnected = request.environ.get("waitress.client_disconnected", lambda: False)

        def packets():
            try:
                with store.get(owner, key) as item:
                    for packet in engine.stream(item, data):
                        if disconnected():
                            return
                        yield (
                            json.dumps(
                                packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                            )
                            + "\n"
                        )
            except (LookupError, ValueError, OSError, RuntimeError, cv2.error) as exc:
                app.logger.warning("Clip scan failed: %s", exc)
                if isinstance(exc, FileNotFoundError):
                    message = "缺少本机模型或数据文件，请检查训练结果。"
                elif isinstance(exc, (LookupError, ValueError)) and any(
                    "一" <= ch <= "龥" for ch in str(exc)
                ):
                    message = str(exc)
                else:
                    message = "片段分析中断，请检查输入文件和本机权重。"
                yield json.dumps({"type": "error", "message": message}, ensure_ascii=False) + "\n"

        return Response(packets(), mimetype="application/x-ndjson")

    @app.post("/api/clips/<key>/view")
    def full_view(key):
        # Render the currently displayed frame at native resolution for PNG export.
        data = payload()
        with store.get(session["owner"], key) as item:
            return jsonify(engine.full_view(item, data))

    @app.delete("/api/clips/<key>")
    def release(key):
        with store.get(session["owner"], key, remove=True):
            return "", 204

    return app


def close_app(app):
    for k in ("clips", "engine"):
        app.extensions[k].close()


def serve(port=8765, open_page=False):
    if not 0 <= port <= 65535:
        raise ValueError("端口号超出范围。")
    set_threads()
    app = create_app()
    server = None
    try:
        server = http_server(app, "127.0.0.1", port)
        url = f"http://127.0.0.1:{server.effective_port}/"
        print(f"Micro-expression Web: {url}  (Ctrl+C to stop)", flush=True)
        if open_page:
            webbrowser.open(url)
        server.run()
    finally:
        if server:
            server.close()
            server.task_dispatcher.shutdown()
        close_app(app)
