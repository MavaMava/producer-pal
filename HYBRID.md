# LiveEar — Hybrid Fork & Sidecar for Ableton Live 12

> Built on top of [Producer Pal](https://github.com/adamjmurray/producer-pal) (MIT License, Copyright Adam Murray).  
> **LiveEar** is an independent hybrid modification and sidecar, not affiliated with or endorsed by Producer Pal™.

## Why Hybrid?

Stock Producer Pal provides an excellent Ableton Live Object Model (LOM) bridge and REST API (`localhost:3350`), but:
1. Its 22 default MCP tools + Skills consume **~28,500 tokens** before the first prompt, and raw JSON session reads burn context rapidly.
2. It is **blind to audio** — it cannot measure loudness, tonal balance, phase issues, or hear your mix.

**LiveEar** solves both without fighting upstream maintenance:
- **`main` branch** tracks `upstream/main` (`adamjmurray/producer-pal`) cleanly so you can pull Ableton Live 12.x updates with `git pull upstream main`.
- **`hybrid/live-ear` branch** adds two modular layers:
  1. **`sidecar/` (Python MCP Sidecar)** — Replaces the 22-tool surface with **10 lean tools** + `live_call` passthrough, adds a **mutation-aware TTL cache**, compresses Live state into **dense Markdown blueprints & delta diffs**, and runs **local DSP analysis** (ITU-R BS.1770 LUFS, 4x True Peak, stereo/sub-<120Hz phase, 7-band EQ balance, BPM, key/scale, mix diagnostics, optional `basic-pitch` audio-to-MIDI & `demucs` stem separation, and optional Gemini Flash multimodal audio+context critique).
  2. **`audio-tap/` (Companion Max for Live Audio Effect)** — `LiveEar_Audio_Tap.amxd` sits transparently on Ableton's Main or Resampling track (`http://127.0.0.1:3351`) so the sidecar can capture bar-synced WAVs directly from Ableton's audio engine with zero virtual audio drivers.

---

## Architecture

```
LLM / MCP Client (Claude, Antigravity, Cursor, Ollama)
        │  (10 lean tools, ~80% smaller schema)
        ▼
  sidecar/ (LiveEar Python MCP Server)
   ├── ContextPruner + SessionCache  ──► Producer Pal REST API (localhost:3350) ──► Producer_Pal.amxd (MIDI track)
   ├── Local DSP Engine (NumPy/SciPy + optional librosa / basic-pitch / demucs)
   ├── AudioCaptureBridge ─────────────► LiveEar_Audio_Tap.amxd (localhost:3351, Main/Resampling track)
   └── Audio+Context Fusion (+ optional Gemini Flash multimodal critique)
```

---

## Quick Start

### 1. Ableton Live 12 Setup
1. Drop `max-for-live-device/Producer_Pal.amxd` onto a MIDI track in Ableton Live 12 (runs REST API on `http://127.0.0.1:3350`).
2. Drop `audio-tap/LiveEar_Audio_Tap.amxd` onto your **Main (Master)** track or a **Resampling** track (runs Audio Tap on `http://127.0.0.1:3351`).  
   *(Optional: even without the Audio Tap, LiveEar can analyze any audio clip or Simpler sample directly from disk.)*

### 2. Python Sidecar Setup
```bash
cd sidecar
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Optional extras for heavy audio AI / loopback / multimodal critique:
```bash
pip install -e ".[analysis]"     # librosa, pyloudnorm, soundfile (MP3/FLAC/AIFF)
pip install -e ".[loopback]"     # sounddevice (BlackHole fallback)
pip install -e ".[multimodal]"   # google-genai (Gemini Flash audio+context critique)
# Note: basic-pitch & demucs require Python 3.10–3.12 wheels:
# pip install -e ".[transcribe,stems]"
```

### 3. Connect Your MCP Client

Point Claude Desktop, Claude Code, Cursor, or Antigravity to the `live-ear` stdio server:

```json
{
  "mcpServers": {
    "live-ear": {
      "command": "/Users/numbah3/Documents/ProducerPal/sidecar/.venv/bin/live-ear",
      "env": {
        "PPAL_BASE_URL": "http://127.0.0.1:3350",
        "LIVE_EAR_TAP_URL": "http://127.0.0.1:3351"
      }
    }
  }
}
```

### 4. Keeping Up With Upstream Producer Pal
```bash
git fetch upstream
git checkout main && git merge upstream/main
git checkout hybrid/live-ear && git rebase main
```
