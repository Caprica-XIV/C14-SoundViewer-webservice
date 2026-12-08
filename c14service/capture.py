"""Capture audio Windows via PyAudioWPatch (PortAudio avec loopback WASAPI).

Le loopback WASAPI capture directement ce qui sort des haut-parleurs, sans
« Mixage stéréo » ni câble virtuel. Particularité : Windows n'envoie AUCUNE
donnée pendant les silences ; on comble alors les trous avec des zéros pour que
le temps continue d'avancer.
"""
import logging
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np

from .engine import AudioEngine

logger = logging.getLogger(__name__)

WASAPI = "Windows WASAPI"
SILENCE_GAP = 0.1   # s sans données avant de combler avec du silence
TICK = 0.025        # s entre deux passes d'analyse


class CaptureError(Exception):
    pass


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    api: str
    kind: str        # "loopback" (sortie capturée) ou "input" (micro, entrée ligne…)
    channels: int
    rate: int
    default: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class AudioCapture:
    def __init__(self, buffer_seconds: float = 30.0, n_fft: int = 2048, hop: int = 512, pa_module=None) -> None:
        if pa_module is None:
            import pyaudiowpatch as pa_module
        self._pa_mod = pa_module
        self.buffer_seconds = buffer_seconds
        self.n_fft = n_fft
        self.hop = hop
        self._pa = None
        self._stream = None
        self._stop = threading.Event()
        self._worker = None
        self._lock = threading.RLock()
        self._last_data = 0.0
        self.engine: AudioEngine | None = None
        self.device: Device | None = None
        self.stream_id = 0
        self.overflows = 0
        self.error: str | None = None

    # --- Périphériques ------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._stream is not None

    def _instance(self, refresh: bool = False):
        """Instance PortAudio. ``refresh`` relit la liste des périphériques (impossible pendant une capture)."""
        if refresh and self._pa is not None and not self.running:
            self._pa.terminate()
            self._pa = None
        if self._pa is None:
            self._pa = self._pa_mod.PyAudio()
        return self._pa

    def list_devices(self, all_apis: bool = False) -> list[Device]:
        """Périphériques capturables. Par défaut WASAPI seulement (loopbacks + entrées), le plus fiable."""
        with self._lock:
            pa = self._instance(refresh=True)
            try:
                default_lb = pa.get_default_wasapi_loopback()["index"]
            except Exception:
                default_lb = None
            devices = []
            for i in range(pa.get_device_count()):
                d = pa.get_device_info_by_index(i)
                if d["maxInputChannels"] < 1:
                    continue
                api = pa.get_host_api_info_by_index(d["hostApi"])["name"]
                if api != WASAPI and not all_apis:
                    continue
                kind = "loopback" if d.get("isLoopbackDevice") else "input"
                devices.append(Device(index=i, name=d["name"], api=api, kind=kind,
                                      channels=int(d["maxInputChannels"]),
                                      rate=int(d["defaultSampleRate"]),
                                      default=(i == default_lb)))
            # Loopback par défaut d'abord, puis les autres loopbacks, puis les entrées.
            devices.sort(key=lambda dv: (not dv.default, dv.kind != "loopback", dv.api != WASAPI, dv.name))
            return devices

    def find_device(self, index: int | None = None, name: str | None = None) -> Device:
        """Trouve un périphérique par index ou par nom exact. Sans critère : loopback de la sortie par défaut."""
        devices = self.list_devices(all_apis=True)
        if index is not None:
            match = [d for d in devices if d.index == index]
        elif name:
            match = [d for d in devices if d.name == name]
        else:
            match = [d for d in devices if d.default] or [d for d in devices if d.kind == "loopback"]
        if not match:
            raise CaptureError(f"périphérique introuvable (index={index}, name={name!r})")
        return match[0]   # déjà trié : WASAPI en premier

    # --- Capture ------------------------------------------------------------
    def start(self, device: Device) -> None:
        """(Re)démarre la capture sur ``device``. Les données précédentes sont effacées."""
        with self._lock:
            self.stop()
            pa = self._instance()
            engine = AudioEngine(device.rate, device.channels, self.buffer_seconds, self.n_fft, self.hop)
            channels = device.channels
            pa_continue = self._pa_mod.paContinue
            overflow_flag = self._pa_mod.paInputOverflow

            def callback(in_data, frame_count, time_info, status):
                if status & overflow_flag:
                    self.overflows += 1
                engine.feed(np.frombuffer(in_data, dtype=np.float32).reshape(-1, channels))
                self._last_data = time.monotonic()
                return (None, pa_continue)

            try:
                stream = pa.open(format=self._pa_mod.paFloat32, channels=channels, rate=device.rate,
                                 input=True, input_device_index=device.index,
                                 frames_per_buffer=1024, stream_callback=callback)
            except Exception as e:
                self.error = f"ouverture impossible : {e}"
                raise CaptureError(self.error) from e

            self.engine, self.device, self._stream = engine, device, stream
            self.stream_id += 1
            self.overflows = 0
            self.error = None
            self._last_data = time.monotonic()
            self._stop.clear()
            self._worker = threading.Thread(target=self._work, args=(engine, stream, device),
                                            name="C14 analyse", daemon=True)
            self._worker.start()
            logger.info("Capture démarrée : %s [%s] %d Hz, %d canaux", device.name, device.kind,
                        device.rate, device.channels)

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._worker is not None:
                self._worker.join(timeout=2)
                self._worker = None
            if self._stream is not None:
                try:
                    self._stream.stop_stream()
                    self._stream.close()
                except Exception as e:
                    logger.warning("Fermeture du flux : %s", e)
                self._stream = None
                logger.info("Capture arrêtée")

    def close(self) -> None:
        self.stop()
        with self._lock:
            if self._pa is not None:
                self._pa.terminate()
                self._pa = None

    def _work(self, engine: AudioEngine, stream, device: Device) -> None:
        """Boucle d'analyse : met à jour le spectrogramme et comble les silences du loopback."""
        while not self._stop.wait(TICK):
            try:
                if device.kind == "loopback":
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
        st = {"running": self.running, "stream_id": self.stream_id, "error": self.error,
              "device": self.device.to_dict() if self.device else None, "overflows": self.overflows}
        if eng is not None:
            peak, rms = eng.levels()
            st.update({"rate": eng.rate, "channels": eng.channels, "samples": eng.audio.written,
                       "frames": eng.spectro.frames.written, "n_fft": eng.spectro.n_fft,
                       "hop": eng.spectro.hop, "frame_rate": eng.spectro.frame_rate,
                       "freq_resolution": eng.rate / eng.spectro.n_fft,
                       "buffer_seconds": eng.buffer_seconds,
                       "peak_dbfs": round(peak, 1), "rms_dbfs": round(rms, 1)})
        return st
