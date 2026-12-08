# C14-SoundViewer-webservice

Local sound capture and real-time spectrogram server (`C14-webservice` executable) for the
[EDMC-C14-SoundViewer](https://github.com/Caprica-XIV/EDMC-C14-SoundViewer) plugin.

- Captures what your speakers play, or any input device (microphone, line in):
  - **Windows**: WASAPI loopback (PyAudioWPatch), no "Stereo Mix" or virtual cable needed;
  - **Linux / SteamOS**: PulseAudio or PipeWire "monitor" sources (soundcard library).
    Also works when EDMC runs inside the game's Proton prefix: run the native Linux server,
    Wine shares `localhost` with the host.
- Continuous capture into an in-memory ring buffer (last 30 s by default, fixed memory use).
  Nothing is written to disk unless the client explicitly calls `/save`.
- Linear-frequency spectrogram (FFT 2048 / hop 512 → 23 Hz × 10.7 ms at 48 kHz), levels in dBFS.
- JSON API on `127.0.0.1:5005`; the server exits by itself after 30 s without requests.

## API

| Method | Route | Description |
|---|---|---|
| GET | `/status` | capture state, device, peak/RMS levels |
| GET | `/devices[?all=1]` | capturable devices (WASAPI only unless `all=1`) |
| POST | `/start` | `{}` = default speakers loopback, or `{"name": "..."}` (stable) / `{"id": "..."}` |
| POST | `/stop` | stop capture |
| GET | `/wave?ms=50&points=300` | min/max envelope of the last `ms` milliseconds |
| GET | `/envelope?since=&bucket=160` | continuous min/max envelope, no gaps nor duplicates |
| GET | `/spectrum?since=&bins=75&fmin=&fmax=&db_min=-100&db_max=0&limit=200&scale=linear` | new spectrogram frames, base64 `uint8` (`count × bins`, low frequencies first); `scale=log` for octave-wide bands from 50 Hz |
| POST | `/save` | `{"seconds": 10, "dir": "C:\\...", "wav": true, "png": true}` writes WAV + full-resolution PNG |
| POST | `/shutdown` | stop the server |

Streaming routes return `next`: pass it back as `since` on the next call.
Requests carrying an `Origin` header (i.e. coming from a web browser) are rejected.

## Development

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python webservice.py --autostart -v     # run from sources
.\build.ps1                                           # tests + dist\C14-webservice.exe
```

Linux:

```bash
./build.sh                                            # venv + tests + dist/C14-webservice
.venv/bin/python webservice.py --autostart -v         # or run from sources
```

PyInstaller only builds for the OS it runs on: build the Linux binary on Linux,
ideally on an older distribution for wider glibc compatibility.

Options: `--port`, `--idle-timeout`, `--buffer-seconds`, `--n-fft`, `--hop`, `--save-dir`,
`--autostart`, `--backend auto|wasapi|soundcard`, `--log-file`, `-v`.
Without a console (compiled Windows exe), logs go to `%LOCALAPPDATA%\C14-webservice\webservice.log`.

Capture code lives in `c14service/backends/` (one module per OS family); everything else
(ring buffer, analysis, HTTP API) is platform-independent and covered by tests that need no audio hardware.

## Contact

Open an issue here, or reach me on [Bluesky](https://bsky.app/profile/cmdxiv.bsky.social)
or [twitter](https://twitter.com/CmdrXiv).
