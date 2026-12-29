# LiveEar Audio Tap (Max for Live Audio Effect)

A transparent, zero-latency Max for Live Audio Effect (`LiveEar_Audio_Tap.amxd`) that gives the LiveEar sidecar direct "ears" inside Ableton Live 12 without virtual audio drivers or manual exporting.

## How It Works

1. Stereo audio flows untouched from `plugin~` straight to `plugout~`.
2. In parallel, `plugin~` taps stereo audio into `sfrecord~ 2`.
3. `tap-server.mjs` (zero external dependencies, runs in Node for Max) exposes a localhost HTTP API on `http://127.0.0.1:3351`.

## Setup in Ableton Live 12

1. Keep `tap-server.mjs` in the same folder as `LiveEar_Audio_Tap.amxd` (or freeze the device in Max if you want to move it into your Ableton User Library).
2. Drop `LiveEar_Audio_Tap.amxd` at the end of your **Main (Master)** track—or on a dedicated **Resampling** track if you only want to capture selected stems.
3. Verify it is running:
   ```bash
   curl http://127.0.0.1:3351/health
   ```

## HTTP API (`127.0.0.1:3351`)

- `GET /health` — Returns `{ ok, device, port, recording, lastFile }`.
- `POST /capture` — Body `{ "durationMs": 4000, "outputPath": "/abs/path/out.wav" }`. Opens WAV, records for `durationMs`, flushes cleanly, and returns `{ ok, path, durationMs, bytes }`.
- `POST /start` — Body `{ "outputPath": "/abs/path/out.wav" }`. Starts recording until `/stop`.
- `POST /stop` — Stops recording and flushes the WAV file.

## Rebuilding the Device

```bash
node audio-tap/build-audio-tap.mjs
```
