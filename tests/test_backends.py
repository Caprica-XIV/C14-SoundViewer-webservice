"""Tests des backends de capture avec de fausses bibliothèques audio (aucun matériel requis)."""
import time
import types

import numpy as np
import pytest

from c14service.backends.soundcard_backend import SoundcardBackend
from c14service.capture import AudioCapture, CaptureError, Device


# --- Faux module « soundcard » (comportement PulseAudio) ----------------------

class _Recorder:
    def __init__(self, channels, fail):
        self.channels, self.fail = channels, fail

    def __enter__(self):
        if self.fail:
            raise RuntimeError("pa_stream_connect_record failed")
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        time.sleep(numframes / 48000)        # rythme temps réel
        return np.full((numframes, self.channels), 0.25, np.float32)


class _Mic:
    def __init__(self, id, name, channels, loop, fail=False):
        self.id, self.name, self.channels, self.isloopback, self.fail = id, name, channels, loop, fail

    def recorder(self, samplerate, channels=None, blocksize=None):
        return _Recorder(channels or self.channels, self.fail)


def fake_soundcard(mics, speaker_id="alsa_output.analog-stereo"):
    return types.SimpleNamespace(
        default_speaker=lambda: types.SimpleNamespace(id=speaker_id, name="Built-in Audio"),
        all_microphones=lambda include_loopback=False: [m for m in mics if include_loopback or not m.isloopback],
    )


PULSE_MICS = [
    _Mic("alsa_input.analog-stereo", "Built-in Audio Analog Stereo", 2, False),
    _Mic("hdmi.monitor", "Monitor of HDMI", 2, True),
    _Mic("alsa_output.analog-stereo.monitor", "Monitor of Built-in Audio", 2, True),
]


def test_soundcard_lists_pulse_monitor_as_default_loopback():
    devs = SoundcardBackend(fake_soundcard(PULSE_MICS)).list_devices()
    assert devs[0].name == "Monitor of Built-in Audio" and devs[0].default and devs[0].kind == "loopback"
    assert devs[1].kind == "loopback" and not devs[1].default
    assert devs[2].kind == "input"
    assert all(d.rate == 48000 for d in devs)


def test_soundcard_fallback_default_when_no_id_match():
    devs = SoundcardBackend(fake_soundcard(PULSE_MICS, speaker_id="autre")).list_devices()
    assert sum(d.default for d in devs) == 1 and devs[0].kind == "loopback"


def test_soundcard_capture_end_to_end():
    cap = AudioCapture(buffer_seconds=2, backend=SoundcardBackend(fake_soundcard(PULSE_MICS)))
    cap.start(cap.find_device())
    time.sleep(0.4)
    st = cap.status()
    cap.stop()
    assert st["backend"] == "soundcard" and st["running"] and st["error"] is None
    assert st["samples"] > 48000 * 0.2
    assert st["peak_dbfs"] == pytest.approx(-12.0, abs=0.1)   # 0.25 = -12 dBFS
    assert not cap.running


def test_soundcard_open_failure_raises_capture_error():
    mics = [_Mic("broken.monitor", "Broken", 2, True, fail=True)]
    cap = AudioCapture(backend=SoundcardBackend(fake_soundcard(mics, "broken")))
    with pytest.raises(CaptureError, match="pa_stream_connect_record"):
        cap.start(cap.find_device())
    assert not cap.running


# --- Comblement des silences (comportement WASAPI loopback) -------------------

class _SilentStream:
    def is_active(self):
        return True

    def close(self):
        pass


class SilentBackend:
    """Imite le loopback WASAPI : n'envoie aucune donnée quand rien ne joue."""
    name = "fake"
    fills_silence = True

    def __init__(self, kind):
        self.dev = Device("1", "Haut-parleurs [Loopback]", "fake", kind, 2, 48000, True)

    def list_devices(self, all_apis=False):
        return [self.dev]

    def open(self, device, on_block):
        return _SilentStream()

    def close(self):
        pass


def test_silence_is_filled_for_loopback():
    cap = AudioCapture(buffer_seconds=2, backend=SilentBackend("loopback"))
    cap.start(cap.find_device())
    time.sleep(0.6)
    samples = cap.status()["samples"]
    cap.stop()
    # le temps avance malgré l'absence de données (à SILENCE_GAP près)
    assert 48000 * 0.35 < samples <= 48000 * 0.6


def test_silence_not_filled_for_inputs():
    cap = AudioCapture(buffer_seconds=2, backend=SilentBackend("input"))
    cap.start(cap.find_device())
    time.sleep(0.3)
    samples = cap.status()["samples"]
    cap.stop()
    assert samples == 0
