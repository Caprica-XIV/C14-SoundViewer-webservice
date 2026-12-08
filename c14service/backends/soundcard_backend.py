"""Backend Linux (et secours multi-plateforme) : bibliothèque ``soundcard``.

Sous Linux, ``soundcard`` parle à PulseAudio, ou à PipeWire via pipewire-pulse
(cas de SteamOS et des distributions récentes). Chaque sortie audio y possède une
source « monitor » qui capture ce qu'elle joue : c'est l'équivalent du loopback
WASAPI. Le serveur son resample au besoin, on demande donc 48 kHz.
Les monitors PulseAudio envoient des zéros pendant les silences : rien à combler.
"""
import logging
import sys
import threading
import warnings

import numpy as np

from ..capture import BlockCallback, Device, sort_devices

logger = logging.getLogger(__name__)

RATE = 48000
BLOCK = 1024


def _api_name() -> str:
    return {"win32": "soundcard (WASAPI)", "darwin": "soundcard (CoreAudio)"}.get(sys.platform, "PulseAudio")


class _RecorderStream:
    """Enregistrement bloquant de ``soundcard`` exécuté dans un thread dédié."""

    def __init__(self, mic, device: Device, on_block: BlockCallback) -> None:
        self._mic = mic
        self._device = device
        self._on_block = on_block
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="C14 soundcard", daemon=True)
        self._thread.start()
        self._ready.wait(5)
        if self.error is not None:
            raise self.error

    def _run(self) -> None:
        try:
            with warnings.catch_warnings():
                # « data discontinuity in recording » : signalé comme débordement, pas comme avertissement.
                warnings.simplefilter("ignore")
                with self._mic.recorder(samplerate=self._device.rate, channels=self._device.channels,
                                        blocksize=BLOCK) as rec:
                    self._ready.set()
                    while not self._stop.is_set():
                        data = rec.record(numframes=BLOCK)
                        if data.ndim == 1:
                            data = data[:, None]
                        self._on_block(np.ascontiguousarray(data, dtype=np.float32), False)
        except BaseException as e:   # remonté à l'ouverture, ou visible via is_active()
            self.error = e
            if self._ready.is_set():
                logger.error("Enregistrement interrompu : %s", e)
        finally:
            self._ready.set()

    def is_active(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


class SoundcardBackend:
    name = "soundcard"
    fills_silence = False

    def __init__(self, sc_module=None) -> None:
        if sc_module is None:
            import soundcard as sc_module
        self._sc = sc_module

    def _default_loopback_ids(self) -> set[str]:
        try:
            spk = self._sc.default_speaker()
        except Exception:
            return set()
        # Windows : même id que la sortie ; PulseAudio : "<sink>.monitor".
        return {str(spk.id), f"{spk.id}.monitor"}

    def _microphones(self):
        return self._sc.all_microphones(include_loopback=True)

    def list_devices(self, all_apis: bool = False) -> list[Device]:
        default_ids = self._default_loopback_ids()
        api = _api_name()
        devices = []
        for mic in self._microphones():
            loop = bool(getattr(mic, "isloopback", False))
            channels = mic.channels if isinstance(mic.channels, int) else len(mic.channels)
            devices.append(Device(id=str(mic.id), name=str(mic.name), api=api,
                                  kind="loopback" if loop else "input",
                                  channels=max(1, min(int(channels), 8)), rate=RATE,
                                  default=loop and str(mic.id) in default_ids))
        if devices and not any(d.default for d in devices):
            # Pas de correspondance d'id : on prend le premier monitor comme défaut.
            for i, d in enumerate(devices):
                if d.kind == "loopback":
                    devices[i] = Device(**{**d.to_dict(), "default": True})
                    break
        return sort_devices(devices, api)

    def open(self, device: Device, on_block: BlockCallback) -> _RecorderStream:
        mic = next((m for m in self._microphones() if str(m.id) == device.id), None)
        if mic is None:
            raise RuntimeError(f"périphérique disparu : {device.name}")
        return _RecorderStream(mic, device, on_block)

    def close(self) -> None:
        pass
