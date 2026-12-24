"""Tiny CPU-only fake server for lifecycle tests; never imports an inference engine."""
import argparse
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--engine")
p.add_argument("--config")
p.add_argument("--host")
p.add_argument("--port", type=int)
p.add_argument("--engine-bin")
p.add_argument("--api-key-file")
a = p.parse_args()
cfg = json.loads(Path(a.config).read_text())
key = Path(a.api_key_file).read_text().strip() if a.api_key_file else ""
if cfg.get("test_fail"):
    raise SystemExit(23)
if a.engine_bin:
    model, = cfg["models"]
    host, port = (cfg["server"][field] for field in ("host", "port"))
    model_name, context = model["alias"], model["max-context"]
    engine = subprocess.Popen([a.engine_bin, str(Path(__file__).with_name("native.py")),
                               "--serve", "--model", model["model"]], preexec_fn=os.setpgrp)
    Path(a.config).with_name("native-pid.txt").write_text(str(engine.pid))
else:
    host, port = a.host, a.port
    model_name, context = cfg["model_name"], int(cfg["args"][1])
if cfg.get("test_spawn_engine"):
    command = [cfg["exe"], str(Path(__file__).with_name("native.py")), "--serve", *cfg["args"]]
    if cfg.get("test_stubborn_engine"):
        command.append("--ignore-term")
    engine = subprocess.Popen(command)
    Path(a.config).with_name("native-pid.txt").write_text(str(engine.pid))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if key and self.headers.get("Authorization") != f"Bearer {key}":
            self.send_error(401)
            return
        if self.path == "/health":
            out = {"status": "ok", "max_context": context}
        else:
            out = {"data": [{"id": model_name}]}
        self.respond(out)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.respond({"choices": [{"message": {"content": "323"}}]})

    def respond(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


HTTPServer((host, port), Handler).serve_forever()
