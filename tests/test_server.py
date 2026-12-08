"""Tests de l'API HTTP avec une fausse carte son (pas de matériel requis)."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from c14service.capture import CaptureError, Device
from c14service.engine import AudioEngine
from c14service.server import C14App, C14HTTPServer

RATE = 48000


class FakeCapture:
    """Imite AudioCapture : alimente le moteur avec un sinus à la demande."""

    def __init__(self):
        self.devices = [Device("3", "Haut-parleurs [Loopback]", "Windows WASAPI", "loopback", 2, RATE, True),
                        Device("5", "Micro", "Windows WASAPI", "input", 1, RATE)]
        self.engine = None
        self.device = None
        self.stream_id = 0

    def list_devices(self, all_apis=False):
        return self.devices

    def find_device(self, id=None, name=None):
        for d in self.devices:
            if (id is not None and d.id == id) or (name and d.name == name) \
                    or (id is None and not name and d.default):
                return d
        raise CaptureError("introuvable")

    def start(self, device):
        self.device, self.stream_id = device, self.stream_id + 1
        self.engine = AudioEngine(device.rate, device.channels, 5)

    def stop(self):
        pass

    def push(self, seconds, freq=1000):
        t = np.arange(int(RATE * seconds)) / RATE
        s = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        self.engine.feed(np.repeat(s[:, None], self.engine.channels, axis=1))

    def status(self):
        return {"running": self.engine is not None, "stream_id": self.stream_id}


@pytest.fixture
def api(tmp_path):
    cap = FakeCapture()
    httpd = C14HTTPServer(("127.0.0.1", 0), C14App(cap, tmp_path))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers=headers or {},
                                     method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    call.capture = cap
    yield call
    httpd.shutdown()
    httpd.server_close()


def test_devices_and_start_default(api):
    code, out = api("/devices")
    assert code == 200 and out["devices"][0]["kind"] == "loopback"
    code, out = api("/start", {})
    assert code == 200 and api.capture.device.id == "3"


def test_start_by_name_and_unknown(api):
    assert api("/start", {"name": "Micro"})[0] == 200
    assert api.capture.device.id == "5"
    code, out = api("/start", {"name": "Mic"})   # pas de correspondance partielle
    assert code == 422 and "introuvable" in out["error"]


def test_data_requires_running_capture(api):
    assert api("/spectrum")[0] == 409


def test_spectrum_stream(api):
    api("/start", {})
    api.capture.push(0.5)
    code, out = api("/spectrum?bins=32&since=0&limit=1000")
    assert code == 200 and out["count"] > 0 and out["bins"] == 32
    api.capture.push(0.2)
    code, out2 = api(f"/spectrum?since={out['next']}&bins=32")
    assert out2["first"] == out["next"] and out2["count"] > 0


def test_spectrum_log_scale(api):
    api("/start", {})
    api.capture.push(0.3)
    code, out = api("/spectrum?bins=40&since=0&scale=log")
    assert code == 200 and out["scale"] == "log" and out["count"] > 0
    assert api("/spectrum?scale=mel")[0] == 400


def test_wave_and_envelope(api):
    api("/start", {})
    api.capture.push(0.3)
    code, w = api("/wave?ms=20&points=50")
    assert code == 200 and len(w["min"]) == 50
    code, e = api("/envelope?since=0&bucket=480")
    assert code == 200 and len(e["max"]) == 30


def test_save(api, tmp_path):
    api("/start", {})
    api.capture.push(1.0)
    code, out = api("/save", {"seconds": 0.5, "dir": str(tmp_path / "caps")})
    assert code == 200 and len(out["files"]) == 2
    assert api("/save", {"dir": "relatif"})[0] == 400


def test_browser_requests_rejected(api):
    code, out = api("/status", headers={"Origin": "https://evil.example"})
    assert code == 403


def test_bad_params(api):
    api("/start", {})
    assert api("/wave?ms=abc")[0] == 400
    assert api("/nope")[0] == 404
