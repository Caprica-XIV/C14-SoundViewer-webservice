import base64
import math
import wave

import numpy as np
import pytest

from c14service import analysis
from c14service.engine import AudioEngine
from c14service.ring import RingBuffer

RATE = 48000


def tone(freq, seconds, amp=0.5, channels=2, rate=RATE):
    t = np.arange(int(rate * seconds)) / rate
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.repeat(mono[:, None], channels, axis=1)


# --- RingBuffer ---------------------------------------------------------------

def test_ring_wraps_and_keeps_latest():
    r = RingBuffer(10, 1)
    r.write(np.arange(7, dtype=np.float32)[:, None])
    r.write(np.arange(7, 14, dtype=np.float32)[:, None])
    assert r.written == 14 and r.oldest == 4
    start, rows = r.read(0, 14)
    assert start == 4
    assert rows[:, 0].tolist() == list(range(4, 14))


def test_ring_block_larger_than_capacity():
    r = RingBuffer(5, 1)
    r.write(np.arange(12, dtype=np.float32)[:, None])
    assert r.written == 12
    assert r.read(0, 12)[1][:, 0].tolist() == [7, 8, 9, 10, 11]


def test_ring_fill_advances_beyond_capacity():
    r = RingBuffer(4, 1)
    r.fill(10, -1.0)
    assert r.written == 10
    assert r.read(0, 10)[1][:, 0].tolist() == [-1.0] * 4


# --- Spectrogramme ------------------------------------------------------------

def test_spectrogram_peak_and_level():
    eng = AudioEngine(RATE, 2, buffer_seconds=2, n_fft=2048, hop=512)
    eng.feed(tone(1000, 1.0, amp=0.5))
    eng.process()
    _, rows = eng.spectro.frames.read(0, eng.spectro.frames.written)
    assert len(rows) == (RATE - 2048) // 512 + 1
    peak_bin = rows[-1].argmax()
    assert abs(eng.spectro.freqs[peak_bin] - 1000) < RATE / 2048
    # amplitude 0.5 = -6 dBFS ; la fenêtre de Hann peut perdre jusqu'à ~1.5 dB entre deux bins
    assert -7.6 < rows[-1].max() < -5.5


def test_spectrogram_incremental_equals_batch():
    sig = tone(3000, 0.5)
    a = AudioEngine(RATE, 2, 2)
    a.feed(sig); a.process()
    b = AudioEngine(RATE, 2, 2)
    for chunk in np.array_split(sig, 37):
        b.feed(chunk); b.process()
    ra = a.spectro.frames.read(0, a.spectro.frames.written)[1]
    rb = b.spectro.frames.read(0, b.spectro.frames.written)[1]
    np.testing.assert_allclose(ra, rb, atol=1e-3)


def test_spectrogram_catches_up_after_overrun():
    eng = AudioEngine(RATE, 1, buffer_seconds=0.5, hop=512)
    eng.feed(tone(500, 2.0, channels=1))   # 2 s dans un tampon de 0.5 s, sans analyse
    eng.process()
    # L'indexation reste cohérente : trame k = échantillons [k*hop, k*hop+n_fft)
    assert eng.spectro.frames.written == (eng.audio.written - 2048) // 512 + 1


def test_reduce_bins_keeps_narrow_peak():
    eng = AudioEngine(RATE, 1, 2)
    eng.feed(tone(5000, 0.3, channels=1)); eng.process()
    rows = eng.spectro.frames.read(0, eng.spectro.frames.written)[1]
    red = analysis.reduce_bins(rows, eng.spectro.freqs, 50, 0, 10000)
    assert red.shape == (len(rows), 50)
    assert red[-1].argmax() == 25   # 5 kHz au milieu de 0-10 kHz
    assert red[-1].max() == pytest.approx(rows[-1].max())


@pytest.mark.parametrize("freq", [100.0, 5000.0])
def test_reduce_bins_log_places_tone_in_right_band(freq):
    eng = AudioEngine(RATE, 1, 2)
    eng.feed(tone(freq, 0.3, channels=1)); eng.process()
    rows = eng.spectro.frames.read(0, eng.spectro.frames.written)[1]
    n, fmax = 120, 16000.0
    red = analysis.reduce_bins(rows, eng.spectro.freqs, n, 0, fmax, scale="log")
    assert red.shape == (len(rows), n)
    expected = math.log(freq / analysis.LOG_FMIN) / math.log(fmax / analysis.LOG_FMIN) * n
    # Dans les graves, une composante FFT (23 Hz) couvre plusieurs bandes log : le pic est un bloc
    # de bandes de même valeur. La fréquence attendue doit tomber dans ce bloc (à une bande près).
    peak = np.nonzero(red[-1] == red[-1].max())[0]
    assert peak[0] - 1 <= expected <= peak[-1] + 2


def test_reduce_bins_log_has_no_empty_bands_in_the_bass():
    """Bandes plus étroites que la résolution FFT (graves) : remplies par la composante la plus proche."""
    eng = AudioEngine(RATE, 1, 2)
    eng.feed(tone(80.0, 0.3, channels=1)); eng.process()
    rows = eng.spectro.frames.read(0, eng.spectro.frames.written)[1]
    red = analysis.reduce_bins(rows, eng.spectro.freqs, 300, 0, 16000, scale="log")
    assert np.all(red[-1] > analysis.DB_FLOOR)
    assert red[-1].max() == pytest.approx(rows[-1].max())   # le pic n'est pas perdu


def test_log_band_edges():
    e = analysis.log_band_edges(0, 16000, 10)
    assert len(e) == 11 and e[0] == analysis.LOG_FMIN and e[-1] == pytest.approx(16000)
    ratios = e[1:] / e[:-1]
    assert np.allclose(ratios, ratios[0])     # même largeur en octaves


# --- API du moteur ------------------------------------------------------------

def test_spectrum_since_no_gap_no_duplicate():
    eng = AudioEngine(RATE, 2, 5)
    chunks = np.array_split(tone(2000, 1.0), 20)
    eng.feed(chunks[0])
    out = eng.spectrum_since(None, 1000, 64, 0, 24000, -100, 0)
    assert out["count"] == 0          # sans 'since' : on part de maintenant (affichage en direct)
    start = since = out["next"]
    total = 0
    for chunk in chunks[1:]:
        eng.feed(chunk)
        out = eng.spectrum_since(since, 1000, 64, 0, 24000, -100, 0)
        assert out["first"] == since   # reprend exactement où on s'était arrêté
        assert len(base64.b64decode(out["data"])) == out["count"] * 64
        total += out["count"]
        since = out["next"]
    assert since == eng.spectro.frames.written
    assert total == since - start      # ni trou ni doublon


def test_envelope_since_continuous():
    eng = AudioEngine(RATE, 1, 5)
    sig = tone(100, 0.5, channels=1)
    eng.feed(sig[:1000])
    out = eng.envelope_since(None, 100)
    assert out["first"] == 1000 and out["min"] == []
    eng.feed(sig[1000:1250])
    out2 = eng.envelope_since(out["next"], 100)
    assert out2["first"] == 1000 and out2["next"] == 1200 and len(out2["max"]) == 2


def test_wave_window():
    eng = AudioEngine(RATE, 2, 2)
    eng.feed(tone(440, 0.2, amp=0.8))
    w = eng.wave(50, 100)
    assert len(w["min"]) == 100 and w["end"] - w["start"] == 2400
    assert max(w["max"]) == pytest.approx(0.8, abs=0.01)


def test_save_writes_wav_and_png(tmp_path):
    eng = AudioEngine(RATE, 2, 5)
    eng.feed(tone(1000, 2.0))
    files = eng.save(tmp_path / "out", seconds=1.0)
    assert len(files) == 2
    with wave.open(files[0]) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (2, RATE, RATE)
    png = open(files[1], "rb").read()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_save_refuses_empty(tmp_path):
    with pytest.raises(ValueError):
        AudioEngine(RATE, 2, 5).save(tmp_path, 1)
