import argparse
from dataclasses import asdict
import importlib.metadata
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from app.tutor import build_messages
from ml.prepare_data import ROOT, target

CONFIG = ROOT / "kaggle" / "training_config.json"
TARGET = re.compile(
    r"model\.language_model\.layers\.\d+\.(?:"
    r"mlp\.(?:gate_proj|up_proj|down_proj)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))"
)


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prompt_for(row, tokenizer):
    messages = build_messages(row, [])
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def encode(row, tokenizer, limit):
    prompt = prompt_for(row, tokenizer)
    response = json.dumps(target(row), ensure_ascii=False)
    eos = tokenizer.eos_token_id
    if eos is None or tokenizer.eos_token != "<|im_end|>":
        raise ValueError("Unexpected end-of-message token")
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    joined = tokenizer.encode(prompt + response, add_special_tokens=False)
    if joined[:len(prefix)] != prefix:
        raise ValueError(f"Token boundary differs for {row['id']}")
    completion = joined[len(prefix):]
    if not completion or tokenizer.decode(completion) != response or eos in completion:
        raise ValueError(f"Invalid assistant target for {row['id']}")
    if len(joined) + 1 > limit:
        raise ValueError(f"Record {row['id']} exceeds max_sequence_length ({len(joined)+1}>{limit})")
    return {"input_ids": joined + [eos], "labels": [-100] * len(prefix) + completion + [eos]}


def pad_batch(records, tokenizer):
    import torch

    length = (max(len(r["input_ids"]) for r in records) + 7) // 8 * 8
    padding = [length - len(r["input_ids"]) for r in records]
    return {
        "input_ids": torch.tensor([r["input_ids"] + [tokenizer.pad_token_id] * p
                                   for r, p in zip(records, padding)]),
        "labels": torch.tensor([r["labels"] + [-100] * p for r, p in zip(records, padding)]),
        "attention_mask": torch.tensor([[1] * len(r["labels"]) + [0] * p
                                        for r, p in zip(records, padding)]),
    }


def load_base(cfg, dtype):
    from transformers import Qwen3_5ForConditionalGeneration

    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg["model_id"], revision=cfg["revision"], dtype=dtype,
        output_loading_info=True, attn_implementation="sdpa")
    for name in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(name):
            raise RuntimeError(f"Base checkpoint load {name}: {info[name]}")
    unexpected = [name for name in info.get("unexpected_keys", []) if not name.startswith("mtp.")]
    if unexpected:
        raise RuntimeError(f"Unexpected base weights: {unexpected}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("tokens", "smoke", "train"), required=True)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    cfg = config()
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    data = {name: read_jsonl(args.data / f"{name}.jsonl") for name in ("train", "validation")}
    encoded = {name: [encode(r, tokenizer, cfg["max_sequence_length"]) for r in rows]
               for name, rows in data.items()}
    profiles = {}
    for name, rows in encoded.items():
        lengths = sorted(len(row["input_ids"]) for row in rows)
        profiles[name] = {"rows": len(lengths), "p50": lengths[len(lengths)//2],
                          "p95": lengths[int(0.95 * (len(lengths)-1))], "max": lengths[-1]}
    for name, rows in data.items():
        for row in rows:
            if not 2 <= len(target(row)["hint_steps"]) <= 4:
                raise ValueError(f"Bad target hint count for {name} row {row['id']}")
    write_json(args.output / "tokenization.json", profiles)
    print(profiles, flush=True)
    if args.mode == "tokens":
        return

    from peft import LoraConfig, PeftModel, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("Select GPU in Kaggle and verify the phone if needed.")
    smoke = args.mode == "smoke"
    if args.resume_from:
        if smoke:
            raise ValueError("Resume is only supported in train mode")
        for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
            if not (args.resume_from / name).is_file():
                raise FileNotFoundError(args.resume_from / name)

    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    model = load_base(cfg, torch.bfloat16 if bf16 else torch.float32)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    modules = [name for name, module in model.named_modules()
               if TARGET.fullmatch(name) and isinstance(module, torch.nn.Linear)]
    if len(modules) != 150:
        raise RuntimeError(f"Expected 150 Qwen3.5 text projections, got {len(modules)}: {modules}")
    model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"],
                                           lora_dropout=cfg["dropout"], target_modules=modules,
                                           task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    if not 0 < trainable < total or any("lora_" not in name for name, p in model.named_parameters()
                                         if p.requires_grad):
        raise RuntimeError("Unexpected trainable parameters")
    write_json(args.output / "run_config.json",
               dict(cfg, mode=args.mode, resume_from=str(args.resume_from or ""),
                    gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                    gpu_memory_bytes=[torch.cuda.get_device_properties(i).total_memory
                                      for i in range(torch.cuda.device_count())],
                    precision="bf16" if bf16 else "fp32", trainable=trainable, total=total,
                    libraries={p: importlib.metadata.version(p) for p in ("torch", "transformers",
                               "peft", "accelerate")}, targets=modules))
    with (args.output / "pip-freeze.txt").open("w", encoding="utf-8") as freeze:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=freeze, check=True)

    options = TrainingArguments(
        output_dir=str(args.output / "checkpoints"), seed=cfg["seed"], data_seed=cfg["seed"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if smoke else cfg["gradient_accumulation"],
        num_train_epochs=cfg["epochs"], max_steps=2 if smoke else -1,
        learning_rate=cfg["learning_rate"], warmup_ratio=0.0 if smoke else 0.05,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, optim="adamw_torch", label_names=["labels"],
        logging_steps=1 if smoke else 10, logging_nan_inf_filter=False,
        eval_strategy="epoch", save_strategy="steps", save_steps=cfg["save_steps"],
        save_total_limit=2, prediction_loss_only=True, report_to="none",
    )
    # Trainer launches on one GPU from the notebook command. This avoids DataParallel
    # replication and makes a checkpoint portable between one- and two-card sessions.
    trainer = Trainer(
        model=model, args=options, processing_class=tokenizer,
        train_dataset=encoded["train"][:8] if smoke else encoded["train"],
        eval_dataset=encoded["validation"][:4] if smoke else encoded["validation"],
        data_collator=lambda records: pad_batch(records, tokenizer),
    )
    started = time.monotonic()
    result = trainer.train(resume_from_checkpoint=str(args.resume_from) if args.resume_from else None)
    evaluation = trainer.evaluate()
    if not all(math.isfinite(float(value)) for value in (result.training_loss, evaluation["eval_loss"])):
        raise RuntimeError(f"Non-finite loss: {result.metrics} {evaluation}")
    if smoke and not any(math.isfinite(float(event.get("grad_norm", 0))) and
                         float(event.get("grad_norm", 0)) > 0 for event in trainer.state.log_history):
        raise RuntimeError("Smoke test found no finite nonzero gradient")
    if any(not math.isfinite(float(event["grad_norm"])) for event in trainer.state.log_history
           if "grad_norm" in event):
        raise RuntimeError("Trainer logged a non-finite gradient")
    trainer.save_model(str(args.output / "adapter"))
    trainer.save_state()
    write_json(args.output / "training_metrics.json", dict(
        training=result.metrics, evaluation=evaluation, log=trainer.state.log_history,
        duration_s=time.monotonic() - started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        trainer_state=asdict(trainer.state),
    ))
    if smoke:
        from ml.evaluate import generate

        base = model.unload()
        reloaded = PeftModel.from_pretrained(base, args.output / "adapter").eval()
        subjects = sorted({r["subject"] for r in data["validation"]})
        rows = [next(r for r in data["validation"] if r["subject"] == subject and r["language"] == lang)
                for subject, lang in zip(subjects, ("kk", "ru", "kk", "ru"))]
        write_json(args.output / "smoke_generations.json",
                   [dict(id=r["id"], raw=generate(reloaded, tokenizer, r, cfg)) for r in rows])
    print(f"Finished {args.mode}, adapter: {args.output / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
