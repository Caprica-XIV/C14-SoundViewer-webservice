"""Serveur HTTP local (bibliothèque standard) exposant la capture en JSON.

Routes
  GET  /status                         état de la capture, niveaux crête/RMS
  GET  /devices[?all=1]                périphériques capturables
  POST /start   {"name": "..."} | {"id": "..."} | {}   démarre (défaut : loopback de la sortie par défaut)
  POST /stop                           arrête la capture
  GET  /wave?ms=&points=               enveloppe min/max des dernières ms (affichage « oscilloscope »)
  GET  /envelope?since=&bucket=        enveloppe continue, sans trou ni doublon (affichage défilant)
  GET  /spectrum?since=&bins=&fmin=&fmax=&db_min=&db_max=&limit=&scale=linear|log   nouvelles trames du spectrogramme
  POST /save    {"seconds": 10, "dir": "...", "wav": true, "png": true}   enregistre sur demande
  POST /shutdown                       arrête le serveur
"""
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .analysis import SCALES
from .capture import AudioCapture, CaptureError

logger = logging.getLogger(__name__)

DEFAULT_SAVE_DIR = Path.home() / "Documents" / "C14-SoundViewer"
MAX_BODY = 64 * 1024


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _num(query: dict, name: str, default, lo=None, hi=None, cast=float):
    """Lit un paramètre numérique de la query string, avec bornes."""
    raw = query.get(name, [None])[0]
    if raw is None or raw == "":
        return default
    try:
        val = cast(raw)
    except ValueError:
        raise ApiError(400, f"paramètre {name} invalide : {raw!r}")
    if lo is not None:
        val = max(lo, val)
    if hi is not None:
        val = min(hi, val)
    return val


class C14App:
    """Logique des routes, indépendante du transport HTTP."""

    def __init__(self, capture: AudioCapture, save_dir: Path = DEFAULT_SAVE_DIR) -> None:
        self.capture = capture
        self.save_dir = Path(save_dir)
        self.last_activity = time.monotonic()
        self.shutdown_requested = threading.Event()

    def _engine(self):
        eng = self.capture.engine
        if eng is None:
            raise ApiError(409, "aucune capture en cours : appeler /start")
        return eng

    def handle(self, method: str, path: str, query: dict, body: dict):
        self.last_activity = time.monotonic()
        route = (method, path.rstrip("/") or "/")
        if route == ("GET", "/status"):
            return {"version": __version__, **self.capture.status()}
        if route == ("GET", "/devices"):
            all_apis = query.get("all", ["0"])[0] in ("1", "true")
            return {"devices": [d.to_dict() for d in self.capture.list_devices(all_apis)]}
        if route == ("POST", "/start"):
            dev_id, name = body.get("id"), body.get("name")
            if dev_id is not None and not isinstance(dev_id, (str, int)):
                raise ApiError(400, "id doit être une chaîne")
            if name is not None and not isinstance(name, str):
                raise ApiError(400, "name doit être une chaîne")
            try:
                device = self.capture.find_device(id=None if dev_id is None else str(dev_id), name=name)
                self.capture.start(device)
            except CaptureError as e:
                raise ApiError(422, str(e))
            return self.capture.status()
        if route == ("POST", "/stop"):
            self.capture.stop()
            return {"running": False}
        if route == ("GET", "/wave"):
            eng = self._engine()
            data = eng.wave(_num(query, "ms", 50.0, 1.0, 10_000.0),
                            _num(query, "points", 300, 1, 4000, int))
            return {"stream_id": self.capture.stream_id, "rate": eng.rate, **data}
        if route == ("GET", "/envelope"):
            eng = self._engine()
            data = eng.envelope_since(_num(query, "since", None, cast=int),
                                      _num(query, "bucket", 160, 1, 1_000_000, int))
            return {"stream_id": self.capture.stream_id, "rate": eng.rate, **data}
        if route == ("GET", "/spectrum"):
            eng = self._engine()
            nyquist = eng.rate / 2
            scale = query.get("scale", ["linear"])[0]
            if scale not in SCALES:
                raise ApiError(400, f"scale doit valoir {' ou '.join(SCALES)}")
            data = eng.spectrum_since(
                since=_num(query, "since", None, cast=int),
                limit=_num(query, "limit", 200, 1, 5000, int),
                bins=_num(query, "bins", 75, 1, 2048, int),
                fmin=_num(query, "fmin", 0.0, 0.0, nyquist),
                fmax=_num(query, "fmax", nyquist, 0.0, nyquist),
                db_min=_num(query, "db_min", -100.0, -200.0, 50.0),
                db_max=_num(query, "db_max", 0.0, -200.0, 50.0),
                scale=scale,
            )
            return {"stream_id": self.capture.stream_id, "rate": eng.rate, **data}
        if route == ("POST", "/save"):
            eng = self._engine()
            directory = Path(body.get("dir") or self.save_dir)
            if not directory.is_absolute():
                raise ApiError(400, "dir doit être un chemin absolu")
            try:
                seconds = float(body.get("seconds", 10))
                fmax = body.get("fmax")
                files = eng.save(directory, seconds, wav=bool(body.get("wav", True)),
                                 png=bool(body.get("png", True)),
                                 fmax=float(fmax) if fmax is not None else None,
                                 db_min=float(body.get("db_min", -100.0)),
                                 db_max=float(body.get("db_max", 0.0)))
            except (TypeError, ValueError) as e:
                raise ApiError(400, str(e))
            except OSError as e:
                raise ApiError(500, f"écriture impossible : {e}")
            logger.info("Enregistré : %s", files)
            return {"files": files}
        if route == ("POST", "/shutdown"):
            self.shutdown_requested.set()
            return {"bye": True}
        raise ApiError(404, f"route inconnue : {method} {path}")


class _Handler(BaseHTTPRequestHandler):
    server_version = f"C14-webservice/{__version__}"
    protocol_version = "HTTP/1.1"   # connexions persistantes (requests.Session côté plugin)

    def _reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _dispatch(self, method: str) -> None:
        try:
            # Une page web ouverte dans un navigateur ne doit pas pouvoir piloter le service :
            # les navigateurs ajoutent toujours l'en-tête Origin aux requêtes inter-sites.
            if "Origin" in self.headers:
                raise ApiError(403, "requêtes de navigateur refusées")
            url = urlsplit(self.path)
            body = {}
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    raise ApiError(413, "corps de requête trop gros")
                if length:
                    try:
                        body = json.loads(self.rfile.read(length))
                    except ValueError:
                        raise ApiError(400, "JSON invalide")
                    if not isinstance(body, dict):
                        raise ApiError(400, "objet JSON attendu")
            self._reply(200, self.server.app.handle(method, url.path, parse_qs(url.query), body))
        except ApiError as e:
            self._reply(e.status, {"error": str(e)})
        except Exception:
            logger.exception("Erreur sur %s %s", method, self.path)
            self._reply(500, {"error": "erreur interne, voir le journal"})

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def log_message(self, fmt, *args) -> None:
        logger.debug("%s - %s", self.address_string(), fmt % args)


class C14HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # Sous Windows, SO_REUSEADDR permettrait à deux serveurs d'écouter le même port.
    allow_reuse_address = False
    allow_reuse_port = False

    def __init__(self, address, app: C14App) -> None:
        super().__init__(address, _Handler)
        self.app = app
