"""Embedded local Web UI served via Python's stdlib ThreadingHTTPServer.

Runs completely offline with zero Node.js build steps or extra dependencies.
Provides text & reverse-image search, HTTP Range video streaming for instant
timestamp seeking, synchronized transcript display, clip export, and telemetry.
"""

import base64
import io
import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import parse_qs, urlparse

from PIL import Image

from videosdk.errors import VideoSDKError
from videosdk.index import VideoIndex
from videosdk.models.memory import get_gpu_memory
from videosdk.video.clipper import cut_clip

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>VideoSDK — Offline Multimodal Video Search</title>
<style>
  :root {
    --bg: #0f1117; --panel: #171a23; --border: #2a2f3d;
    --text: #e6e9f2; --muted: #98a2b3; --accent: #5b8cff;
    --accent-2: #22c55e; --chip: #232837;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--panel);
    gap: 10px;
  }
  header h1 { margin: 0; font-size: 1.15rem; font-weight: 700; letter-spacing: -0.01em; }
  #telemetry { display: flex; flex-wrap: wrap; gap: 8px; font-size: 0.8rem; color: var(--muted); }
  .pill {
    background: var(--chip); padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border);
  }
  main {
    display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px;
    padding: 16px 20px; max-width: 1440px; margin: 0 auto;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px;
  }
  .search-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  input[type="text"], select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 12px; font-size: 0.95rem;
  }
  input[type="text"] { flex: 1; min-width: 180px; }
  button {
    background: var(--accent); color: #fff; border: none; border-radius: 8px;
    padding: 9px 14px; font-weight: 600; cursor: pointer; font-size: 0.9rem;
  }
  button.secondary { background: var(--chip); color: var(--text); border: 1px solid var(--border); }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  #dropzone {
    margin-top: 10px; padding: 10px; border: 1px dashed var(--border); border-radius: 8px;
    text-align: center; font-size: 0.82rem; color: var(--muted); cursor: pointer;
  }
  #dropzone.active { border-color: var(--accent); color: var(--text); }
  video { width: 100%; border-radius: 10px; background: #000; max-height: 460px; margin-top: 10px; }
  .results {
    display: flex; flex-direction: column; gap: 10px;
    max-height: 70vh; overflow-y: auto; margin-top: 12px;
  }
  .result-item {
    background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    cursor: pointer; transition: border-color 0.15s;
  }
  .result-item:hover { border-color: var(--accent); }
  .result-meta {
    display: flex; justify-content: space-between; align-items: center;
    gap: 8px; font-size: 0.82rem; color: var(--muted);
  }
  .badge {
    background: rgba(91,140,255,0.16); color: #9dbbff;
    padding: 2px 8px; border-radius: 999px; font-size: 0.72rem;
  }
  .transcript { margin-top: 6px; font-size: 0.88rem; color: var(--text); }
  mark { background: rgba(34,197,94,0.28); color: #fff; border-radius: 3px; padding: 0 2px; }
  .actions { margin-top: 8px; display: flex; gap: 8px; align-items: center; }
  .status { font-size: 0.84rem; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
<header>
  <h1>VideoSDK — Offline Multimodal Video Search</h1>
  <div id="telemetry"><span class="pill">Loading index stats…</span></div>
</header>
<main>
  <section class="card">
    <form id="search-form" class="search-row">
      <input id="query" type="text" placeholder="Search what is seen or spoken…" />
      <select id="mode">
        <option value="both">Hybrid (RRF)</option>
        <option value="visual">Visual (CLIP)</option>
        <option value="speech">Speech (Whisper)</option>
      </select>
      <button type="submit" id="search-btn">Search</button>
    </form>
    <div id="dropzone">Drop a reference image here or click to run reverse visual search</div>
    <input id="image-input" type="file" accept="image/*" hidden />
    <div id="status" class="status"></div>
    <video id="player" controls preload="metadata"></video>
    <div id="now-playing" class="status">
      Select any search result to jump directly to its timestamp.
    </div>
  </section>
  <section class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>Search Results &amp; Transcripts</strong>
      <button type="button" class="secondary" id="supercut-btn" disabled>Create Supercut</button>
    </div>
    <div id="results" class="results"></div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
let selectedImage = null;
let currentQuery = "";

function clearEl(el) { while (el.firstChild) el.removeChild(el.firstChild); }

function renderHighlighted(parent, text, query) {
  if (!text) {
    parent.textContent = "(no speech transcript)";
    parent.style.color = "#6b7280";
    return;
  }
  const terms = query.trim().split(/\\s+/).filter((t) => t.length >= 2);
  if (!terms.length) { parent.textContent = text; return; }
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&"));
  const re = new RegExp("(" + escaped.join("|") + ")", "gi");
  text.split(re).forEach((part) => {
    if (re.test(part)) {
      const m = document.createElement("mark");
      m.textContent = part;
      parent.appendChild(m);
    } else {
      parent.appendChild(document.createTextNode(part));
    }
    re.lastIndex = 0;
  });
}

async function loadInfo() {
  const res = await fetch("/api/info");
  const info = await res.json();
  const box = $("telemetry");
  clearEl(box);
  const mins = (info.total_duration_seconds / 60).toFixed(1);
  const mb = (info.index_bytes / (1024 * 1024)).toFixed(2);
  [
    `${info.video_count} videos`,
    `${info.segment_count} segments`,
    `${mins} min indexed`,
    `${mb} MiB index`,
    `GPU free: ${info.gpu_free_mb.toFixed(0)} MB`
  ].forEach((label) => {
    const s = document.createElement("span");
    s.className = "pill";
    s.textContent = label;
    box.appendChild(s);
  });
}

function setImageFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    selectedImage = reader.result;
    $("dropzone").textContent = `Reference image attached: ${file.name} (click to replace)`;
  };
  reader.readAsDataURL(file);
}

$("dropzone").addEventListener("click", () => $("image-input").click());
$("image-input").addEventListener("change", (e) => setImageFile(e.target.files[0]));
$("dropzone").addEventListener("dragover", (e) => {
  e.preventDefault();
  $("dropzone").classList.add("active");
});
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("active"));
$("dropzone").addEventListener("drop", (e) => {
  e.preventDefault();
  $("dropzone").classList.remove("active");
  setImageFile(e.dataTransfer.files[0]);
});

async function runSearch(e) {
  e.preventDefault();
  const query = $("query").value.trim();
  const mode = $("mode").value;
  if (!query && !selectedImage) {
    $("status").textContent = "Enter a text query or attach a reference image.";
    return;
  }
  currentQuery = query;
  $("search-btn").disabled = true;
  $("status").textContent = "Searching…";
  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode, top_k: 12, image: selectedImage })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Search failed");
    renderResults(data.results || [], query);
    $("status").textContent = `Found ${(data.results || []).length} matches.`;
    $("supercut-btn").disabled = (data.results || []).length === 0;
  } catch (err) {
    $("status").textContent = `Error: ${err.message}`;
  } finally {
    $("search-btn").disabled = false;
  }
}

function renderResults(items, query) {
  const container = $("results");
  clearEl(container);
  items.forEach((item, idx) => {
    const card = document.createElement("div");
    card.className = "result-item";
    card.addEventListener("click", () => {
      const player = $("player");
      const src = `/api/video?path=${encodeURIComponent(item.video)}`;
      if (player.getAttribute("data-src") !== src) {
        player.setAttribute("data-src", src);
        player.src = src;
        player.onloadedmetadata = () => {
          player.currentTime = item.start;
          player.play().catch(() => {});
        };
      } else {
        player.currentTime = item.start;
        player.play().catch(() => {});
      }
      $("now-playing").textContent = `${item.video} @ ${item.timestamp}`;
    });

    const meta = document.createElement("div");
    meta.className = "result-meta";
    const left = document.createElement("span");
    left.textContent = `#${idx + 1} · ${item.timestamp} · score ${item.score}`;
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.textContent = item.source;
    meta.appendChild(left);
    meta.appendChild(badge);
    card.appendChild(meta);

    const tr = document.createElement("div");
    tr.className = "transcript";
    renderHighlighted(tr, item.text, query);
    card.appendChild(tr);

    const actions = document.createElement("div");
    actions.className = "actions";
    const clipBtn = document.createElement("button");
    clipBtn.type = "button";
    clipBtn.className = "secondary";
    clipBtn.textContent = "Download Clip";
    clipBtn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const resp = await fetch("/api/clip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video: item.video, start: item.start, end: item.end })
      });
      if (!resp.ok) {
        const d = await resp.json().catch(() => ({}));
        $("status").textContent = `Clip error: ${d.error || resp.statusText}`;
        return;
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `clip_${idx + 1}_${item.timestamp.replace(/:/g, "-")}.mp4`;
      a.click();
      URL.revokeObjectURL(url);
    });
    actions.appendChild(clipBtn);
    card.appendChild(actions);
    container.appendChild(card);
  });
}

$("supercut-btn").addEventListener("click", async () => {
  $("supercut-btn").disabled = true;
  $("status").textContent = "Building supercut reel…";
  try {
    const resp = await fetch("/api/supercut", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: currentQuery, mode: $("mode").value, image: selectedImage, max_duration: 60
      })
    });
    if (!resp.ok) {
      const d = await resp.json().catch(() => ({}));
      throw new Error(d.error || resp.statusText);
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "supercut.mp4";
    a.click();
    URL.revokeObjectURL(url);
    $("status").textContent = "Supercut downloaded.";
  } catch (err) {
    $("status").textContent = `Supercut error: ${err.message}`;
  } finally {
    $("supercut-btn").disabled = false;
  }
});

$("search-form").addEventListener("submit", runSearch);
loadInfo().catch(() => {});
</script>
</body>
</html>
"""


def _decode_data_url_image(data_url: str | None) -> Image.Image | None:
    if not data_url:
        return None
    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    payload = base64.b64decode(raw)
    with Image.open(io.BytesIO(payload)) as img:
        return img.convert("RGB")


def create_ui_server(
    index: VideoIndex,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    """Create a local ThreadingHTTPServer serving the VideoSDK Web UI."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep CLI output clean

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def _allowed_video(self, video_path: str) -> Path | None:
            resolved = str(Path(video_path).resolve())
            if resolved in set(index.list_videos()):
                target = Path(resolved)
                return target if target.is_file() else None
            return None

        def _serve_video_range(self, target: Path) -> None:
            file_size = target.stat().st_size
            mime = mimetypes.guess_type(str(target))[0] or "video/mp4"
            range_header = self.headers.get("Range")
            start, end = 0, file_size - 1
            status = HTTPStatus.OK
            if range_header:
                match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
                if match:
                    if match.group(1):
                        start = int(match.group(1))
                    if match.group(2):
                        end = min(int(match.group(2)), file_size - 1)
                    if start > end or start >= file_size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.end_headers()
                        return
                    status = HTTPStatus.PARTIAL_CONTENT

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            with target.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/info":
                stats = index.get_stats()
                gpu = get_gpu_memory()
                self._send_json({**stats, "gpu_free_mb": gpu["free_mb"]})
                return

            if parsed.path == "/api/videos":
                self._send_json({"videos": index.list_videos()})
                return

            if parsed.path == "/api/video":
                qs = parse_qs(parsed.query)
                video_arg = qs.get("path", [""])[0]
                target = self._allowed_video(video_arg)
                if target is None:
                    self._send_json({"error": "Video not found in index."}, HTTPStatus.NOT_FOUND)
                    return
                self._serve_video_range(target)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/search":
                    query = str(body.get("query", ""))
                    mode = str(body.get("mode", "both"))
                    top_k = max(1, min(int(body.get("top_k", 10)), 50))
                    img = _decode_data_url_image(body.get("image"))
                    results = index.search(query=query, top_k=top_k, mode=mode, image=img)
                    self._send_json(
                        {
                            "results": [
                                {
                                    "video": r.video,
                                    "start": r.start,
                                    "end": r.end,
                                    "timestamp": r.timestamp,
                                    "score": r.score,
                                    "text": r.text,
                                    "source": r.source,
                                }
                                for r in results
                            ]
                        }
                    )
                    return

                if parsed.path == "/api/clip":
                    video = str(body.get("video", ""))
                    target = self._allowed_video(video)
                    if target is None:
                        self._send_json(
                            {"error": "Video not found in index."}, HTTPStatus.NOT_FOUND
                        )
                        return
                    start = float(body["start"])
                    end = float(body["end"])
                    with TemporaryDirectory(prefix="videosdk-ui-clip-") as tmp:
                        out = Path(tmp) / "clip.mp4"
                        cut_clip(str(target), start, end, str(out))
                        data = out.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if parsed.path == "/api/supercut":
                    query = str(body.get("query", ""))
                    mode = str(body.get("mode", "both"))
                    max_duration = float(body.get("max_duration", 60.0))
                    img = _decode_data_url_image(body.get("image"))
                    with TemporaryDirectory(prefix="videosdk-ui-reel-") as tmp:
                        out = Path(tmp) / "supercut.mp4"
                        index.create_supercut(
                            query=query,
                            output_path=out,
                            max_duration=max_duration,
                            mode=mode,
                            image=img,
                        )
                        data = out.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, TypeError, VideoSDKError, RuntimeError, OSError) as err:
                self._send_json({"error": str(err)}, HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def run_ui(index: VideoIndex, host: str = "127.0.0.1", port: int = 7860) -> None:
    """Start the embedded VideoSDK Web UI server and block until interrupted."""
    server = create_ui_server(index, host=host, port=port)
    print(f"VideoSDK UI running at http://{host}:{port}  (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
