import argparse
import gc
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen
import zipfile

from ml.train import config, load_base, write_json

REPO = "https://github.com/ggml-org/llama.cpp"
RELEASE_SHA = {
    "ubuntu-x64.tar.gz": "81aaad80f1b35cf663582b840f83307741b55333028e559b76eea22f30657a71",
    "win-cpu-x64.zip": "f4f91398056d28d5259419f683599221972bb3ca5dc062109cccb3e6b003d93b",
}


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def toolchain(directory, cfg):
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "llama-source"
    tag = cfg["llama_tag"]
    if not source.exists():
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", tag, REPO, str(source)],
                       check=True)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != cfg["llama_commit"]:
        raise RuntimeError(f"Unexpected llama.cpp commit {commit}")
    suffix = "win-cpu-x64.zip" if os.name == "nt" else "ubuntu-x64.tar.gz"
    binaries = directory / "llama-bin"
    executable = "llama-server.exe" if os.name == "nt" else "llama-server"
    if not list(binaries.rglob(executable)):
        archive = directory / f"llama-{tag}-bin-{suffix}"
        if not archive.exists() or sha256(archive) != RELEASE_SHA[suffix]:
            temporary = archive.with_suffix(".part")
            with urlopen(f"{REPO}/releases/download/{tag}/{archive.name}", timeout=90) as download:
                with temporary.open("wb") as destination:
                    shutil.copyfileobj(download, destination)
            temporary.replace(archive)
        if sha256(archive) != RELEASE_SHA[suffix]:
            raise RuntimeError(f"llama.cpp archive checksum mismatch: {archive}")
        staging = directory / "llama-bin.tmp"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        if suffix.endswith(".zip"):
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(staging)
        else:
            with tarfile.open(archive) as bundle:
                # Official bundle may contain relative shared-library links.
                bundle.extractall(staging, filter="data")
        staging.rename(binaries)
    return source, next(binaries.rglob(executable)).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--quantization")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    cfg = config()
    args.output = args.output.resolve()
    args.scratch = args.scratch.resolve()
    source, binaries = toolchain(args.scratch, cfg)
    merged = args.scratch / "merged"
    base = load_base(cfg, torch.float32)
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload(safe_merge=True)
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    model.half().save_pretrained(merged, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"]).save_pretrained(merged)
    del model, base
    gc.collect()
    f16 = args.scratch / "merged-f16.gguf"
    convert = [sys.executable, str(source / "convert_hf_to_gguf.py"), str(merged),
               "--outtype", "f16", "--outfile", str(f16)]
    subprocess.run(convert, check=True)
    args.output.mkdir(parents=True, exist_ok=True)
    final = args.output / "model.gguf"
    temporary = args.output / "model.tmp.gguf"
    quant = args.quantization or cfg["quantization"]
    binary = binaries / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    subprocess.run([str(binary), str(f16), str(temporary), quant, "4"], check=True, cwd=binaries)
    with temporary.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise RuntimeError(f"Invalid GGUF header: {temporary}")
    temporary.replace(final)
    digest = sha256(final)
    (args.output / "checksums.sha256").write_text(f"{digest}  model.gguf\n", encoding="ascii")
    write_json(args.output / "manifest.json",
               {"model": final.name, "bytes": final.stat().st_size, "sha256": digest,
                "quantization": quant, "base_model": cfg["model_id"], "revision": cfg["revision"],
                "source": cfg["upstream"], "llama_tag": cfg["llama_tag"],
                "llama_commit": cfg["llama_commit"], "adapter": args.adapter.name})
    print(f"{final} sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
