# C14-webservice

Local sound capture and real-time spectrogram server for the
[EDMC-C14-SoundViewer](https://github.com/Caprica-XIV/EDMC-C14-SoundViewer) plugin.

- Captures what your speakers play (**WASAPI loopback**, no "Stereo Mix" or virtual cable needed),
  or any input device (microphone, line in).
- Continuous capture into an in-memory ring buffer (last 30 s by default, fixed memory use).
  Nothing is written to disk unless the client explicitly calls `/save`.
- Linear-frequency spectrogram (FFT 2048 / hop 512 → 23 Hz × 10.7 ms at 48 kHz), levels in dBFS.
- JSON API on `127.0.0.1:5005`; the server exits by itself after 30 s without requests.

## API

| Method | Route | Description |
|---|---|---|
| GET | `/status` | capture state, device, peak/RMS levels |
| GET | `/devices[?all=1]` | capturable devices (WASAPI only unless `all=1`) |
| POST | `/start` | `{}` = default speakers loopback, or `{"name": "..."}` / `{"index": n}` |
| POST | `/stop` | stop capture |
| GET | `/wave?ms=50&points=300` | min/max envelope of the last `ms` milliseconds |
| GET | `/envelope?since=&bucket=160` | continuous min/max envelope, no gaps nor duplicates |
| GET | `/spectrum?since=&bins=75&fmin=&fmax=&db_min=-100&db_max=0&limit=200` | new spectrogram frames, base64 `uint8` (`count × bins`, low frequencies first) |
| POST | `/save` | `{"seconds": 10, "dir": "C:\\...", "wav": true, "png": true}` writes WAV + full-resolution PNG |
| POST | `/shutdown` | stop the server |

Streaming routes return `next`: pass it back as `since` on the next call.
Requests carrying an `Origin` header (i.e. coming from a web browser) are rejected.

## Development

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python webservice.py --autostart -v     # run from sources
.\build.ps1                                           # tests + dist\C14-webservice.exe
```

Options: `--port`, `--idle-timeout`, `--buffer-seconds`, `--n-fft`, `--hop`, `--save-dir`,
`--autostart`, `--log-file`, `-v`. Without a console (compiled exe), logs go to
`%LOCALAPPDATA%\C14-webservice\webservice.log`.
