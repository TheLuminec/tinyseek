"""Preview the detector's web page on the PC, without a board.

    python -m tinyseek.deploy.page_preview --card runs/deploy/detector_card_v3 \
        [--results runs/deploy/detector_card_v3/results/run_002] [--port 8765] [--period 1.3]

Serves the page exactly as the firmware embeds it (the HTML inside
firmware/detector/src/web_page.h) and stands in for the board's three endpoints with the
card's replay photos: /frame.jpg returns the next photo every ``--period`` seconds with that
frame's JSON in the X-Meta header, /status.json the state, /prompt switches the name shown.
With ``--results`` (a replay run's folder) the boxes and stage times are the board's own from
its dets.jsonl; without it the frames carry no detections. Open http://127.0.0.1:<port>/.
This is a layout and script check for the page; it runs no model.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).resolve().parents[2] / "firmware/detector/src/web_page.h"
NAME_RE = re.compile(r"^[a-z0-9_]{1,32}$")


def page_html(header: Path = PAGE) -> str:
    """The HTML between R"HTML( and )HTML" in web_page.h."""
    match = re.search(r'R"HTML\((.*?)\)HTML"', header.read_text(), re.DOTALL)
    if not match:
        raise ValueError(f"no R\"HTML(...)HTML\" literal in {header}")
    return match.group(1)


def frame_meta(n: int, prompt: str, threshold: float, row: dict | None, period_ms: float) -> dict:
    """One frame's JSON as the firmware writes it (detector_logic frame_json)."""
    dets = [{k: d[k] for k in ("s", "x", "y", "w", "h")} for d in (row or {}).get("dets", []) if d["s"] >= 0.1]
    t = dict((row or {}).get("t", {"cap": 1.6, "dec": 439.0, "pre": 263.0, "inf": 633.0, "post": 1.2, "lat": 1337.0}))
    t.setdefault("lat", t.get("cap", 0) + t.get("dec", 0) + t.get("pre", 0) + t.get("inf", 0) + t.get("post", 0))
    t["period"] = period_ms
    return {"type": "frame", "n": n, "prompt": prompt, "src": "camera", "w": 800, "h": 600, "ok": True, "t": t,
            "fps": round(1000.0 / period_ms, 2), "thr": threshold, "hit": any(d["s"] >= threshold for d in dets),
            "ndet": len((row or {}).get("dets", [])), "dets": dets}


class Board:
    """State of the stand-in board: the replay photos, their results and the active prompt."""

    def __init__(self, card: Path, results: Path | None, period: float) -> None:
        tiny = card / "sdcard/tinyseek"
        self.photos = sorted((tiny / "replay").glob("*.jpg"))
        if not self.photos:
            raise SystemExit(f"{tiny / 'replay'} has no photos: stage the card with --replay-ann/--replay-images")
        self.models = {p.stem: dict(line.split("=", 1) for line in p.read_text().splitlines() if "=" in line)
                       for p in sorted((tiny / "models").glob("*.txt"))}
        self.rows = {}
        if results and (results / "dets.jsonl").exists():
            self.rows = {r["file"]: r for r in map(json.loads, (results / "dets.jsonl").read_text().splitlines())}
        self.prompt = next(iter(self.models), "")
        self.period = period
        self.start = time.monotonic()

    def frame(self) -> tuple[int, Path]:
        n = int((time.monotonic() - self.start) / self.period) + 1
        return n, self.photos[(n - 1) % len(self.photos)]

    def threshold(self) -> float:
        return float(self.models.get(self.prompt, {}).get("detect_threshold", 0.3))

    def status(self) -> dict:
        m = self.models.get(self.prompt, {})
        return {"state": "running", "message": "", "prompt": self.prompt,
                "model": {"prompt": self.prompt, **{k: m[k] for k in ("input_size", "input_width", "input_height") if k in m}},
                "settings": {"source": "preview on the PC"}, "available": sorted(self.models),
                "mem": {}, "wifi": {"mode": "preview"}}

    def switch(self, typed: str) -> dict:
        name = typed.strip().lower()
        ok = bool(NAME_RE.match(name)) and name in self.models
        if ok:
            self.prompt = name
        message = f"switching to '{name}'" if ok else f"no model for '{name}' on the card"
        return {"ok": ok, "prompt": name, "message": message, "available": sorted(self.models)}


def handler(board: Board, html: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send(self, code: int, body: bytes, ctype: str, headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # the name http.server calls
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                # /?hold=4 keeps the page's load event back for 4 s (a hidden image that answers late),
                # so a headless screenshot, which fires on load, catches a drawn frame.
                hold = query.get("hold", [""])[0]
                extra = f'<img src="/hold?s={float(hold)}" alt="" hidden>' if hold else ""
                self.send(200, html.replace("</body>", extra + "</body>").encode(), "text/html; charset=utf-8")
            elif url.path == "/hold":
                time.sleep(min(30.0, float(query.get("s", ["0"])[0])))
                self.send(200, b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,"
                               b"\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;", "image/gif")
            elif url.path == "/status.json":
                self.send(200, json.dumps(board.status()).encode(), "application/json")
            elif url.path == "/prompt":
                self.send(200, json.dumps(board.switch(query.get("name", [""])[0])).encode(), "application/json")
            elif url.path == "/frame.jpg":
                n, photo = board.frame()
                if query.get("have", ["-1"])[0] == str(n):
                    self.send(204, b"", "image/jpeg")
                    return
                meta = frame_meta(n, board.prompt, board.threshold(), board.rows.get(photo.name), board.period * 1000)
                self.send(200, photo.read_bytes(), "image/jpeg", {"X-Meta": json.dumps(meta)})
            else:
                self.send(404, b"not found", "text/plain")

        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--card", type=Path, required=True, help="a detector_card --out folder with a replay set")
    parser.add_argument("--results", type=Path, help="a replay run folder (dets.jsonl) for real boxes and times")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--period", type=float, default=1.3, help="seconds per frame")
    args = parser.parse_args()
    board = Board(args.card, args.results, args.period)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(board, page_html()))
    print(f"http://127.0.0.1:{args.port}/  ({len(board.photos)} photos, prompts: {', '.join(sorted(board.models))})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
