"""Point d'entrée du C14 webservice (exécutable C14-webservice.exe)."""
import argparse
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

from c14service import __version__
from c14service.capture import AudioCapture, CaptureError, default_backend
from c14service.server import DEFAULT_SAVE_DIR, C14App, C14HTTPServer

logger = logging.getLogger("c14service")


def default_log_file() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "C14-webservice"
    return base / "webservice.log"


def setup_logging(log_file: str | None, verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(level)
    # Exe compilé sans console : sys.stderr vaut None, on journalise alors dans un fichier.
    if log_file is None and sys.stderr is None:
        log_file = str(default_log_file())
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=2,
                                                       encoding="utf-8")
    else:
        handler = logging.StreamHandler()
    handler.setFormatter(fmt)
    root.addHandler(handler)


def already_running(host: str, port: int) -> bool:
    """Vrai si un C14 webservice répond déjà sur ce port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/status", timeout=1) as r:
            return "version" in json.loads(r.read())
    except Exception:
        return False


def make_backend(name: str):
    if name == "wasapi":
        from c14service.backends.wasapi import WasapiBackend
        return WasapiBackend()
    if name == "soundcard":
        from c14service.backends.soundcard_backend import SoundcardBackend
        return SoundcardBackend()
    return default_backend()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="C14 webservice : capture audio et spectrogramme temps réel")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--idle-timeout", type=float, default=30.0,
                   help="arrêt automatique après N s sans requête (0 = jamais)")
    p.add_argument("--buffer-seconds", type=float, default=30.0, help="durée gardée en mémoire")
    p.add_argument("--n-fft", type=int, default=2048, help="taille de FFT (résolution fréquentielle)")
    p.add_argument("--hop", type=int, default=512, help="décalage entre trames (résolution temporelle)")
    p.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    p.add_argument("--autostart", action="store_true", help="démarre la capture du loopback par défaut")
    p.add_argument("--backend", choices=["auto", "wasapi", "soundcard"], default="auto",
                   help="auto : wasapi sous Windows, soundcard (PulseAudio/PipeWire) ailleurs")
    p.add_argument("--log-file", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    setup_logging(args.log_file, args.verbose)
    logger.info("C14 webservice %s sur %s:%d", __version__, args.host, args.port)

    try:
        backend = make_backend(args.backend)
    except Exception as e:
        # Bibliothèque absente, ou serveur son injoignable (soundcard se connecte à PulseAudio dès l'import).
        logger.error("Backend audio %s indisponible : %s", args.backend, e)
        return 3
    capture = AudioCapture(args.buffer_seconds, args.n_fft, args.hop, backend=backend)
    app = C14App(capture, Path(args.save_dir))
    try:
        httpd = C14HTTPServer((args.host, args.port), app)
    except OSError as e:
        capture.close()
        if already_running(args.host, args.port):
            logger.info("Un C14 webservice tourne déjà sur le port %d", args.port)
            return 0
        logger.error("Port %d indisponible : %s", args.port, e)
        return 2

    def watchdog() -> None:
        while not app.shutdown_requested.wait(1.0):
            if args.idle_timeout > 0 and time.monotonic() - app.last_activity > args.idle_timeout:
                logger.info("Aucune requête depuis %.0f s : arrêt", args.idle_timeout)
                break
        httpd.shutdown()

    threading.Thread(target=watchdog, name="C14 watchdog", daemon=True).start()

    if args.autostart:
        try:
            capture.start(capture.find_device())
        except CaptureError as e:
            logger.error("Démarrage automatique impossible : %s", e)

    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        capture.close()
        logger.info("Serveur arrêté")
    return 0


if __name__ == "__main__":
    sys.exit(main())
