"""Capture audio multi-plateforme.

La partie spécifique au système est déléguée à un *backend* :
- Windows : ``wasapi`` (PyAudioWPatch, loopback WASAPI) ;
- Linux   : ``soundcard`` (PulseAudio / PipeWire, sources « monitor »).

``AudioCapture`` gère le reste : moteur d'analyse, boucle de traitement, comblement
des silences pour les backends qui n'envoient rien quand rien ne joue.
"""
import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Protocol

import numpy as np

from .engine import AudioEngine

logger = logging.getLogger(__name__)

SILENCE_GAP = 0.1   # s sans données avant de combler avec du silence
TICK = 0.025        # s entre deux passes d'analyse

BlockCallback = Callable[[np.ndarray, bool], None]   # (bloc float32 (n, canaux), débordement)


class CaptureError(Exception):
    pass


@dataclass(frozen=True)
class Device:
    id: str          # identifiant propre au backend (peut changer d'une session à l'autre)
    name: str        # nom lisible, stable : c'est lui que le plugin mémorise
    api: str
    kind: str        # "loopback" (sortie capturée) ou "input" (micro, entrée ligne…)
    channels: int
    rate: int
    default: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Stream(Protocol):
    def is_active(self) -> bool: ...
    def close(self) -> None: ...


class Backend(Protocol):
    name: str
    fills_silence: bool   # True : le loopback n'envoie rien pendant les silences, à combler

    def list_devices(self, all_apis: bool = False) -> list[Device]: ...
    def open(self, device: Device, on_block: BlockCallback) -> Stream: ...
    def close(self) -> None: ...


def sort_devices(devices: list[Device], preferred_api: str) -> list[Device]:
    """Loopback par défaut d'abord, puis les autres loopbacks, puis les entrées."""
    return sorted(devices, key=lambda d: (not d.default, d.kind != "loopback", d.api != preferred_api, d.name))


def default_backend() -> Backend:
    if sys.platform == "win32":
        from .backends.wasapi import WasapiBackend
        return WasapiBackend()
    from .backends.soundcard_backend import SoundcardBackend
    return SoundcardBackend()


class AudioCapture:
    def __init__(self, buffer_seconds: float = 30.0, n_fft: int = 2048, hop: int = 512,
                 backend: Backend | None = None) -> None:
        self.backend = backend if backend is not None else default_backend()
        self.buffer_seconds = buffer_seconds
        self.n_fft = n_fft
        self.hop = hop
        self._stream: Stream | None = None
        self._stop = threading.Event()
        self._worker = None
        self._lock = threading.RLock()
        self._last_data = 0.0
        self.engine: AudioEngine | None = None
        self.device: Device | None = None
        self.stream_id = 0
        self.overflows = 0
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._stream is not None

    # --- Périphériques ------------------------------------------------------
    def list_devices(self, all_apis: bool = False) -> list[Device]:
        with self._lock:
            return self.backend.list_devices(all_apis)

    def find_device(self, id: str | None = None, name: str | None = None) -> Device:
        """Trouve un périphérique par id ou par nom exact. Sans critère : loopback de la sortie par défaut."""
        devices = self.list_devices(all_apis=True)
        if id is not None:
            match = [d for d in devices if d.id == str(id)]
        elif name:
            match = [d for d in devices if d.name == name]
        else:
            match = [d for d in devices if d.default] or [d for d in devices if d.kind == "loopback"]
        if not match:
            raise CaptureError(f"périphérique introuvable (id={id!r}, name={name!r})")
        return match[0]   # liste déjà triée par le backend : API préférée en premier

    # --- Capture ------------------------------------------------------------
    def start(self, device: Device) -> None:
        """(Re)démarre la capture sur ``device``. Les données précédentes sont effacées."""
        with self._lock:
            self.stop()
            engine = AudioEngine(device.rate, device.channels, self.buffer_seconds, self.n_fft, self.hop)

            def on_block(block: np.ndarray, overflow: bool = False) -> None:
                if overflow:
                    self.overflows += 1
                engine.feed(block)
                self._last_data = time.monotonic()

            try:
                stream = self.backend.open(device, on_block)
            except Exception as e:
                self.error = f"ouverture impossible : {e}"
                raise CaptureError(self.error) from e

            self.engine, self.device, self._stream = engine, device, stream
            self.stream_id += 1
            self.overflows = 0
            self.error = None
            self._last_data = time.monotonic()
            self._stop.clear()
            fill = self.backend.fills_silence and device.kind == "loopback"
            self._worker = threading.Thread(target=self._work, args=(engine, stream, fill),
                                            name="C14 analyse", daemon=True)
            self._worker.start()
            logger.info("Capture démarrée [%s] : %s (%s) %d Hz, %d canaux", self.backend.name,
                        device.name, device.kind, device.rate, device.channels)

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._worker is not None:
                self._worker.join(timeout=2)
                self._worker = None
            if self._stream is not None:
                try:
                    self._stream.close()
                except Exception as e:
                    logger.warning("Fermeture du flux : %s", e)
                self._stream = None
                logger.info("Capture arrêtée")

    def close(self) -> None:
        self.stop()
        with self._lock:
            self.backend.close()

    def _work(self, engine: AudioEngine, stream: Stream, fill_silence: bool) -> None:
        """Boucle d'analyse : met à jour le spectrogramme et comble les silences si besoin."""
        while not self._stop.wait(TICK):
            try:
                if fill_silence:
                    gap = time.monotonic() - self._last_data
                    if gap > SILENCE_GAP:
                        n = int(gap * engine.rate)
                        engine.feed(np.zeros((n, engine.channels), np.float32))
                        self._last_data += n / engine.rate
                engine.process()
                if not stream.is_active():
                    self.error = "le flux audio s'est interrompu (périphérique débranché ?)"
                    logger.error(self.error)
                    return
            except Exception:
                logger.exception("Erreur dans la boucle d'analyse")
                self.error = "erreur interne d'analyse, voir le journal"
                return

    def status(self) -> dict:
        eng = self.engine
        st = {"running": self.running, "backend": self.backend.name, "stream_id": self.stream_id,
              "error": self.error, "device": self.device.to_dict() if self.device else None,
              "overflows": self.overflows}
        if eng is not None:
            peak, rms = eng.levels()
            st.update({"rate": eng.rate, "channels": eng.channels, "samples": eng.audio.written,
                       "frames": eng.spectro.frames.written, "n_fft": eng.spectro.n_fft,
                       "hop": eng.spectro.hop, "frame_rate": eng.spectro.frame_rate,
                       "freq_resolution": eng.rate / eng.spectro.n_fft,
                       "buffer_seconds": eng.buffer_seconds,
                       "peak_dbfs": round(peak, 1), "rms_dbfs": round(rms, 1)})
        return st
