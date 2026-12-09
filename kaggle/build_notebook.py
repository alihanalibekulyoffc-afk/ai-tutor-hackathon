"""Build a single-file Kaggle notebook with the local ML source embedded."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
from textwrap import dedent
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def cell(source, kind="code"):
    data = {"cell_type": kind, "metadata": {}, "source": dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "train"), default="smoke")
    parser.add_argument("--output", type=Path, default=ROOT / "kaggle" / "train_qwen35.ipynb")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "kaggle" / "training_config.json").read_text())
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        files = [*sorted((ROOT / "ml").glob("*.py")), ROOT / "kaggle" / "training_config.json",
                 ROOT / "kaggle" / "requirements.txt"]
        for path in files:
            entry = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            archive.writestr(entry, path.read_bytes().replace(b"\r\n", b"\n"),
                             compress_type=zipfile.ZIP_DEFLATED)
    bundle = base64.b64encode(payload.getvalue()).decode("ascii")
    digest = sha256(payload.getvalue()).hexdigest()
    notebook = [
        cell("""
        # Qwen3.5 0.8B · репетитор
        GPU T4 x2, Internet On. Используйте **Save Version → Save & Run All**.
        Одна GPU используется обучением. Mode, checkpoint и пути указаны в первой ячейке.
        """, "markdown"),
        cell(f"""
        from pathlib import Path
        import base64
        import hashlib
        import io
        import json
        import os
        import subprocess
        import sys
        import tempfile
        import traceback
        import zipfile

        MODE = {args.mode!r}  # smoke или train
        RUN_SMOKE_GATE = True  # В train сначала проверяет SFT, экспорт и GGUF на той же GPU-сессии.
        RESUME_FROM = ""  # Абсолютный путь к checkpoint-N из подключённого приватного Output.
        EVAL_PER_GROUP = 0  # 0 = все 178 записей внутренней валидации.

        assert MODE in ("smoke", "train")
        scratch = Path(tempfile.mkdtemp(prefix="qwen35-", dir="/tmp"))
        root = scratch / "src"
        upstream = {cfg["upstream"]!r}
        output = Path("/kaggle/working") / MODE
        output.mkdir(exist_ok=True, parents=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HOME"] = str(scratch / "hf-cache")
        env["PYTHONUTF8"] = "1"

        def run(*args):
            subprocess.run([str(arg) for arg in args], cwd=root, env=env, check=True)

        def stage(name, *command, recoverable=False):
            status = output / (name + "_status.json")
            status.write_text(json.dumps({{"status": "running"}}))
            try:
                run(*command)
            except Exception:
                status.write_text(json.dumps({{"status": "failed", "traceback": traceback.format_exc()}}))
                if not recoverable:
                    raise
                traceback.print_exc()
                return False
            status.write_text(json.dumps({{"status": "complete"}}))
            return True

        subprocess.run(["git", "clone", "-q", "https://github.com/Pavlentiyys/ai-hackathon-example.git",
                        str(root)], check=True)
        run("git", "checkout", "-q", "--detach", upstream)
        payload = base64.b64decode({bundle!r})
        assert hashlib.sha256(payload).hexdigest() == {digest!r}
        with zipfile.ZipFile(io.BytesIO(payload)) as overlay:
            overlay.extractall(root)
        (output / "notebook_source.json").write_text(json.dumps(
            {{"upstream": upstream, "ml_overlay_sha256": {digest!r}, "mode": MODE}}))
        run("nvidia-smi")
        # Kaggle ships torchao 0.10.0. Recent Transformers errors while importing
        # Trainer if this optional package is present. SFT uses plain LoRA.
        run(sys.executable, "-m", "pip", "uninstall", "-y", "torchao")
        run(sys.executable, "-m", "pip", "install", "-q", "-r", "kaggle/requirements.txt")
        run(sys.executable, "-c", "import torch; from transformers import Trainer; import peft; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)")
        """),
        cell("""
        data = scratch / "data"
        stage("prepare", sys.executable, "-m", "ml.prepare_data", "--output", data)
        (output / "dataset_audit.json").write_bytes((data / "audit.json").read_bytes())
        if MODE == "train" and RUN_SMOKE_GATE and not RESUME_FROM:
            gate = output / "smoke_gate"
            stage("gate_training", sys.executable, "-m", "ml.train", "--data", data,
                  "--output", gate, "--mode", "smoke")
            stage("gate_export", sys.executable, "-m", "ml.export_gguf",
                  "--adapter", gate / "adapter", "--output", scratch / "gate-model",
                  "--scratch", scratch / "export")
            stage("gate_gguf", sys.executable, "-m", "ml.verify_model", "--model",
                  scratch / "gate-model/model.gguf", "--validation", data / "validation.jsonl",
                  "--scratch", scratch / "export", "--output", gate / "gguf", "--per-group", "1")
            print("Smoke passed: starting full training in the same Kaggle version", flush=True)
        resume = ["--resume-from", RESUME_FROM] if RESUME_FROM else []
        stage(MODE, sys.executable, "-m", "ml.train", "--data", data,
              "--output", output, "--mode", MODE, *resume)
        """),
        cell("""
        # Сначала сохраняются адаптер и optimizer checkpoints. При проблеме экспорта
        # версия всё равно завершает копирование Output, а статус этапа содержит traceback.
        exported = stage("export", sys.executable, "-m", "ml.export_gguf",
                         "--adapter", output / "adapter", "--output", output / "models",
                         "--scratch", scratch / "export", recoverable=MODE == "train")
        if exported:
            stage("gguf", sys.executable, "-m", "ml.verify_model", "--model",
                  output / "models/model.gguf", "--validation", data / "validation.jsonl",
                  "--scratch", scratch / "export", "--output", output / "gguf",
                  recoverable=MODE == "train")
        """),
        cell("""
        if MODE == "train":
            stage("validation", sys.executable, "-m", "ml.evaluate", "--validation",
                  data / "validation.jsonl", "--adapter", output / "adapter", "--output",
                  output / "validation", "--per-group", EVAL_PER_GROUP, recoverable=True)
        print("Kaggle Output:", output)
        print(*[p.read_text() for p in sorted(output.glob("*_status.json"))], sep="\\n")
        """),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"cells": notebook, "metadata": {"kernelspec": {"display_name": "Python 3",
                                                       "language": "python", "name": "python3"}},
         "nbformat": 4, "nbformat_minor": 4}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(args.output, digest)


if __name__ == "__main__":
    main()
