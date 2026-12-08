"""Backend Windows : PyAudioWPatch (PortAudio avec loopback WASAPI).

Le loopback WASAPI capture directement ce qui sort des haut-parleurs, sans
« Mixage stéréo » ni câble virtuel. Particularité : Windows n'envoie AUCUNE
donnée pendant les silences (``fills_silence = True``).
"""
import numpy as np

from ..capture import BlockCallback, Device, sort_devices

WASAPI = "Windows WASAPI"


class _PaStream:
    def __init__(self, stream, on_close) -> None:
        self._stream = stream
        self._on_close = on_close

    def is_active(self) -> bool:
        return self._stream.is_active()

    def close(self) -> None:
        try:
            self._stream.stop_stream()
            self._stream.close()
        finally:
            self._on_close()


class WasapiBackend:
    name = "wasapi"
    fills_silence = True

    def __init__(self, pa_module=None) -> None:
        if pa_module is None:
            import pyaudiowpatch as pa_module
        self._pa_mod = pa_module
        self._pa = None
        self._open_streams = 0

    def _instance(self, refresh: bool = False):
        """Instance PortAudio. ``refresh`` relit la liste des périphériques (pas pendant une capture)."""
        if refresh and self._pa is not None and self._open_streams == 0:
            self._pa.terminate()
            self._pa = None
        if self._pa is None:
            self._pa = self._pa_mod.PyAudio()
        return self._pa

    def list_devices(self, all_apis: bool = False) -> list[Device]:
        """WASAPI seulement par défaut (loopbacks + entrées) : le plus fiable."""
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
            devices.append(Device(id=str(i), name=d["name"], api=api,
                                  kind="loopback" if d.get("isLoopbackDevice") else "input",
                                  channels=int(d["maxInputChannels"]),
                                  rate=int(d["defaultSampleRate"]),
                                  default=(i == default_lb)))
        return sort_devices(devices, WASAPI)

    def open(self, device: Device, on_block: BlockCallback) -> _PaStream:
        pa = self._instance()
        channels = device.channels
        pa_continue = self._pa_mod.paContinue
        overflow_flag = self._pa_mod.paInputOverflow

        def callback(in_data, frame_count, time_info, status):
            on_block(np.frombuffer(in_data, dtype=np.float32).reshape(-1, channels), bool(status & overflow_flag))
            return (None, pa_continue)

        stream = pa.open(format=self._pa_mod.paFloat32, channels=channels, rate=device.rate,
                         input=True, input_device_index=int(device.id),
                         frames_per_buffer=1024, stream_callback=callback)
        self._open_streams += 1
        return _PaStream(stream, self._stream_closed)

    def _stream_closed(self) -> None:
        self._open_streams = max(0, self._open_streams - 1)

    def close(self) -> None:
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None
