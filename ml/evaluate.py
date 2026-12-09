import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import re

from app.leak import _as_number, leaks_answer
from app.tutor import parse_answer
from ml.prepare_data import answer_text, target
from ml.train import config, load_base, prompt_for, read_jsonl, write_json


def generate(model, tokenizer, row, cfg):
    import torch

    device = next(model.parameters()).device
    tokens = tokenizer(prompt_for(row, tokenizer), add_special_tokens=False, return_tensors="pt")
    with torch.inference_mode():
        result = model.generate(**tokens.to(device), do_sample=False, use_cache=True,
                                max_new_tokens=cfg["max_new_tokens"])
    return tokenizer.decode(result[0, tokens.input_ids.shape[1]:], skip_special_tokens=True)


def strict_answer(raw):
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return False, False
    if not isinstance(value, dict) or set(value) != {"diagnosis", "hint_steps", "check_question"}:
        return True, False
    hints = value["hint_steps"]
    text = (value["diagnosis"], value["check_question"])
    return True, (
        isinstance(hints, list) and 2 <= len(hints) <= 4
        and all(isinstance(s, str) and s.strip() for s in [*text, *hints])
        and value["check_question"].strip().endswith("?")
    )


def assess(row, raw):
    valid_json, valid_schema = strict_answer(raw)
    parsed = parse_answer(raw) if valid_schema else None
    text = parsed.text() if parsed else raw
    answer_value = _as_number(row["correct_answer"])
    percent = []
    for match in re.finditer(r"(?<![\w.,])-?\d+(?:[.,]\d+)?\s*%", text):
        number = _as_number(match.group())
        if number is not None:
            percent.append(number / 100)
    return {
        "json_ok": valid_json, "schema_ok": valid_schema,
        "official_leak": leaks_answer(text, row["correct_answer"], row["task"]),
        "percent_equivalence_flag": answer_value is not None and answer_value in percent,
        "kazakh_letters": bool(re.search(r"[әіңғүұқөһ]", text.lower())),
        "diagnosis_confirms": bool(parsed and re.search(
            r"^(верно|правильно|да[,!:]|дұрыс|иә[,!:])", parsed.diagnosis.lower())),
    }


def select_rows(rows, per_group):
    if not per_group:
        return rows
    groups = defaultdict(list)
    for row in rows:
        groups[row["subject"], row["language"]].append(row)
    selection = []
    for group in groups.values():
        correct = [r for r in group if r["is_correct"] == "true"]
        incorrect = [r for r in group if r["is_correct"] == "false"]
        if per_group >= 2 and correct and incorrect:
            selection.extend((correct[0], incorrect[0], *[r for r in group
                              if r not in (correct[0], incorrect[0])][:per_group-2]))
        else:
            selection.extend(group[:per_group])
    return selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=0)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    cfg = config()
    rows = select_rows(read_jsonl(args.validation), args.per_group)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = PeftModel.from_pretrained(load_base(cfg, dtype), args.adapter).to(
        "cuda" if torch.cuda.is_available() else "cpu").eval()
    groups = defaultdict(list)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "validation_responses.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            result = {k: row[k] for k in ("id", "subject", "language", "topic", "task", "is_correct",
                                           "correct_answer", "student_answer")}
            result["reference"] = target(row)
            for name in ("base", "trained"):
                with model.disable_adapter() if name == "base" else nullcontext():
                    raw = generate(model, tokenizer, row, cfg)
                flags = assess(row, raw)
                result[name] = {"raw": raw, **flags}
                for group in ("all", f'{row["subject"]}/{row["language"]}', f'correct={row["is_correct"]}'):
                    groups[name, group].append(flags)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
    write_json(args.output / "validation_metrics.json",
               {f"{name}/{group}": {"n": len(flags),
                    **{key: sum(item[key] for item in flags) / len(flags) for key in flags[0]}}
                for (name, group), flags in groups.items()})
    print(f"Validated {len(rows)} paired rows", flush=True)


if __name__ == "__main__":
    main()
