// LiveEar Audio Tap — Node for Max HTTP bridge
// Zero external dependencies (Node built-ins + max-api only).
// Runs inside LiveEar_Audio_Tap.amxd on Ableton's Main or Resampling track.

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import Max from "max-api";

const PORT = Number(process.env.LIVE_EAR_TAP_PORT || 3351);
const HOST = "127.0.0.1";

let recording = false;
let currentFile = null;
let lastFile = null;

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(body),
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8").trim();
      if (!raw) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch (err) {
        reject(new Error(`Invalid JSON body: ${err.message}`));
      }
    });
    req.on("error", reject);
  });
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function startRecording(outputPath) {
  if (recording) {
    throw new Error("Audio tap is already recording.");
  }
  const resolved = path.resolve(outputPath);
  fs.mkdirSync(path.dirname(resolved), { recursive: true });

  // Instruct Max patcher: `route open record` -> `prepend open` -> `sfrecord~ 2`
  await Max.outlet("open", resolved, "wave");
  await sleep(30);
  await Max.outlet("record", 1);

  recording = true;
  currentFile = resolved;
  return resolved;
}

async function stopRecording() {
  if (!recording) {
    return { ok: true, path: lastFile, bytes: 0, note: "Not recording" };
  }
  await Max.outlet("record", 0);
  recording = false;
  const finishedPath = currentFile;
  lastFile = finishedPath;
  currentFile = null;

  // Give sfrecord~ a brief moment to flush the WAV header to disk.
  await sleep(150);

  let bytes = 0;
  try {
    bytes = fs.statSync(finishedPath).size;
  } catch {
    bytes = 0;
  }
  return { ok: bytes > 44, path: finishedPath, bytes };
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || "/", `http://${HOST}:${PORT}`);

    if (req.method === "GET" && url.pathname === "/health") {
      return sendJson(res, 200, {
        ok: true,
        device: "LiveEar_Audio_Tap",
        port: PORT,
        recording,
        lastFile,
      });
    }

    if (req.method === "POST" && url.pathname === "/capture") {
      const body = await readBody(req);
      const durationMs = Math.max(250, Math.min(120_000, Number(body.durationMs || 4000)));
      const outputPath = body.outputPath;
      if (!outputPath || typeof outputPath !== "string") {
        return sendJson(res, 400, { ok: false, error: "outputPath is required" });
      }

      const resolved = await startRecording(outputPath);
      await sleep(durationMs);
      const stopped = await stopRecording();
      return sendJson(res, 200, {
        ...stopped,
        path: resolved,
        durationMs,
      });
    }

    if (req.method === "POST" && url.pathname === "/start") {
      const body = await readBody(req);
      if (!body.outputPath || typeof body.outputPath !== "string") {
        return sendJson(res, 400, { ok: false, error: "outputPath is required" });
      }
      const resolved = await startRecording(body.outputPath);
      return sendJson(res, 200, { ok: true, recording: true, path: resolved });
    }

    if (req.method === "POST" && url.pathname === "/stop") {
      const stopped = await stopRecording();
      return sendJson(res, 200, stopped);
    }

    sendJson(res, 404, { ok: false, error: `Unknown route: ${req.method} ${url.pathname}` });
  } catch (err) {
    Max.post(`LiveEar Audio Tap error: ${err.message}`);
    sendJson(res, 500, { ok: false, error: err.message });
  }
});

server.listen(PORT, HOST, () => {
  Max.post(`LiveEar Audio Tap listening on http://${HOST}:${PORT}`);
});
