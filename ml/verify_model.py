import argparse
from pathlib import Path
import json
import os
import socket
from statistics import median, mean
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from app.tutor import build_messages
from ml.evaluate import assess, select_rows
from ml.export_gguf import sha256, toolchain
from ml.train import config, read_jsonl, write_json


def request(url, body=None, timeout=60):
    payload = json.dumps(body).encode() if body is not None else None
    message = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(message, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=1)
    args = parser.parse_args()

    manifest = json.loads((args.model.parent / "manifest.json").read_text(encoding="utf-8"))
    if sha256(args.model) != manifest["sha256"]:
        raise RuntimeError("GGUF SHA-256 differs from manifest")
    cfg = config()
    _, binaries = toolchain(args.scratch.resolve(), cfg)
    exe = binaries / ("llama-server.exe" if os.name == "nt" else "llama-server")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cmd = [str(exe), "-m", str(args.model.resolve()), "--host", "127.0.0.1", "--port", str(port),
           "-t", "4", "-c", "4096", "-ngl", "0"]
    with (args.output / "llama-server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=binaries)
        try:
            while True:
                if server.poll() is not None or time.monotonic() - started >= 60:
                    raise RuntimeError(f"llama-server failed to start: {log.name}")
                try:
                    if request(url + "/health", timeout=1).get("status") == "ok":
                        break
                except (URLError, TimeoutError, OSError):
                    time.sleep(0.5)
            startup = time.monotonic() - started
            results = []
            for row in select_rows(read_jsonl(args.validation), args.per_group):
                started = time.monotonic()
                response = request(url + "/v1/chat/completions",
                                   {"messages": build_messages(row, []), "temperature": 0,
                                    "max_tokens": cfg["max_new_tokens"],
                                    "chat_template_kwargs": {"enable_thinking": False}})
                raw = response["choices"][0]["message"]["content"]
                if not isinstance(raw, str) or not raw.strip():
                    raise RuntimeError(f"Empty generation for row {row['id']}")
                results.append(dict(id=row["id"], subject=row["subject"], language=row["language"],
                                    raw=raw, seconds=time.monotonic() - started, **assess(row, raw)))
            durations = sorted(item["seconds"] for item in results)
            write_json(args.output / "gguf_verification.json", dict(
                sha256=manifest["sha256"], n=len(results), threads=4, cpu_only=True,
                startup_s=startup, mean_s=mean(durations), p50_s=median(durations),
                p95_s=durations[min(len(durations)-1, (95 * len(durations) + 99)//100-1)],
                answers=results))
            print(f"Generated {len(results)} responses with {cfg['llama_tag']}", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
