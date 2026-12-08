"""Test de bout en bout avec une vraie carte son (hors pytest : demande du matériel ou un serveur son).

Lance le serveur, démarre la capture du loopback par défaut, joue un bip de 3 kHz
avec la commande donnée, et vérifie que le spectrogramme le retrouve.

    python tests/e2e_audio.py --server dist/C14-webservice --player paplay          # Linux
    python tests/e2e_audio.py --server ".venv/bin/python webservice.py" --player paplay

Utilisé par la CI Linux avec PulseAudio et une sortie virtuelle (module-null-sink).
Bibliothèque standard uniquement.
"""
import argparse
import base64
import json
import math
import shlex
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

FREQ = 3000.0


def make_tone(path: Path, rate: int = 48000, seconds: float = 2.0, amp: float = 0.3) -> None:
    n = int(rate * seconds)
    frames = b"".join(struct.pack("<hh", v, v) for v in
                      (int(32767 * amp * math.sin(2 * math.pi * FREQ * i / rate)) for i in range(n)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True, help="commande du serveur (binaire ou 'python webservice.py')")
    p.add_argument("--player", default="paplay", help="commande qui joue un fichier WAV")
    p.add_argument("--port", type=int, default=5099)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    cmd = shlex.split(args.server) + ["--port", str(args.port), "--idle-timeout", "30", "-v"]
    srv = subprocess.Popen(cmd)
    try:
        for _ in range(100):
            if srv.poll() is not None:
                print(f"ÉCHEC : le serveur s'est arrêté (code {srv.returncode})")
                return 1
            try:
                call("/status")
                break
            except OSError:
                time.sleep(0.2)
        devices = call("/devices")["devices"]
        print("Périphériques :", [(d["kind"], d["name"], d["default"]) for d in devices])
        st = call("/start", {})
        print(f"Capture [{st['backend']}] : {st['device']['name']} {st['rate']} Hz")
        time.sleep(0.5)
        since = call("/spectrum?bins=200&fmin=0&fmax=6000")["next"]

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "tone.wav"
            make_tone(wav)
            subprocess.run(shlex.split(args.player) + [str(wav)], check=True, timeout=30)
        time.sleep(0.5)

        sp = call(f"/spectrum?since={since}&bins=200&fmin=0&fmax=6000&limit=5000")
        raw = base64.b64decode(sp["data"])
        rows = [raw[i * 200:(i + 1) * 200] for i in range(sp["count"])]
        loud = [r for r in rows if max(r) > 150]
        if not loud:
            print(f"ÉCHEC : aucun signal capté ({sp['count']} trames)")
            return 1
        bands = [r.index(max(r)) for r in loud]
        band = max(set(bands), key=bands.count)
        freq = (band + 0.5) * 6000 / 200
        st = call("/status")
        print(f"{len(loud)}/{sp['count']} trames avec signal, pic à ~{freq:.0f} Hz, overflows={st['overflows']}")
        ok = abs(freq - FREQ) < 60 and st["error"] is None
        call("/shutdown", {})
        srv.wait(timeout=10)
        print("OK" if ok else "ÉCHEC : fréquence inattendue")
        return 0 if ok else 1
    finally:
        if srv.poll() is None:
            srv.kill()


if __name__ == "__main__":
    sys.exit(main())
