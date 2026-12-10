from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer


ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (
    ROOT / "prompts" / "system.txt"
).read_text(encoding="utf-8")

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


# Формат ответа репетитора

@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {
            "diagnosis": self.diagnosis,
            "hint_steps": self.hint_steps,
            "check_question": self.check_question
        }

    def text(self) -> str:
        return " ".join([
            self.diagnosis,
            *self.hint_steps,
            self.check_question
        ])


# Загрузка примеров из train.csv

def load_fewshot(
    path: Path | None = None,
    k: int = 2
) -> list[dict]:

    path = path or ROOT / "data" / "train.csv"

    if k <= 0 or not path.exists():
        return []

    rows = []

    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row.get("ref_diagnosis")
                and row.get("is_correct", "false") == "false"
            ):
                rows.append(row)

    picked = []
    seen = set()

    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])

        if len(picked) >= k:
            break

    return picked


# Формирование запроса модели

def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\n"
        f"Предмет: {row['subject']}\n"
        f"Задача: {row['task']}\n"
        f"Верный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [
            s.strip()
            for s in row["ref_hints"].split("|")
            if s.strip()
        ],
        "check_question": row["ref_check"]
    }, ensure_ascii=False)


def build_messages(
    row: dict,
    fewshot: list[dict]
) -> list[dict]:

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    for ex in fewshot:
        messages.append({
            "role": "user",
            "content": user_message(ex)
        })

        messages.append({
            "role": "assistant",
            "content": reference_json(ex)
        })

    messages.append({
        "role": "user",
        "content": user_message(row)
    })

    return messages


# Проверка JSON

def parse_answer(raw: str) -> TutorAnswer | None:

    if not isinstance(raw, str):
        return None

    decoder = json.JSONDecoder()

    for i, char in enumerate(raw):

        if char != "{":
            continue

        try:
            data, _ = decoder.raw_decode(raw[i:])
        except json.JSONDecodeError:
            continue

        if not isinstance(data, dict):
            continue

        diagnosis = data.get("diagnosis")
        hints = data.get("hint_steps")
        check = data.get("check_question")

        if not isinstance(diagnosis, str):
            continue

        if not isinstance(check, str):
            continue

        if not isinstance(hints, list):
            continue

        diagnosis = diagnosis.strip()
        check = check.strip()

        hints = [
            h.strip()
            for h in hints
            if isinstance(h, str) and h.strip()
        ]

        hints = list(dict.fromkeys(hints))[:4]

        if not diagnosis or not check:
            continue

        if len(hints) < 2:
            continue

        return TutorAnswer(
            diagnosis,
            hints,
            check
        )

    return None


# Резервный ответ при ошибке модели

def safe_fallback(row: dict) -> TutorAnswer:

    kk = row["language"] == "kk"

    same = is_same_answer(
        row["student_answer"],
        row["correct_answer"]
    )

    if kk:

        diagnosis = (
            "Жауабың дұрыс."
            if same else
            "Жауабыңды қайта тексеру қажет."
        )

        hints = {
            "math": [
                "Қажетті математикалық ережені анықта.",
                "Амалдардың орындалу ретін тексер."
            ],

            "physics": [
                "Берілген физикалық шамаларды анықта.",
                "Формула мен өлшем бірліктерін тексер."
            ],

            "chemistry": [
                "Заттардың қасиеттерін еске түсір.",
                "Формулалар мен коэффициенттерді тексер."
            ],

            "informatics": [
                "Алгоритмнің орындалу ретін анықта.",
                "Аралық нәтижелерді тексер."
            ]
        }

        default = [
            "Тапсырманың шартын қайта оқы.",
            "Шешу қадамдарын тексер."
        ]

        check = "Қандай ережені қолдану қажет?"

    else:

        diagnosis = (
            "Твой ответ верный."
            if same else
            "Твой ответ требует проверки."
        )

        hints = {
            "math": [
                "Определи нужное математическое правило.",
                "Проверь порядок выполнения действий."
            ],

            "physics": [
                "Определи известные физические величины.",
                "Проверь формулу и единицы измерения."
            ],

            "chemistry": [
                "Вспомни свойства указанных веществ.",
                "Проверь формулы и коэффициенты."
            ],

            "informatics": [
                "Определи порядок выполнения алгоритма.",
                "Проверь промежуточные результаты."
            ]
        }

        default = [
            "Перечитай условие задачи.",
            "Проверь каждый шаг решения."
        ]

        check = "Какое правило нужно применить?"

    return TutorAnswer(
        diagnosis,
        hints.get(row["subject"], default),
        check
    )


# Защита от раскрытия правильного ответа

def remove_leaks(
    ans: TutorAnswer,
    row: dict
) -> TutorAnswer:

    correct = row["correct_answer"]
    task = row["task"]

    fallback = safe_fallback(row)

    same = is_same_answer(
        row["student_answer"],
        correct
    )

    def safe(text):
        return (
            bool(text.strip())
            and not leaks_answer(text, correct, task)
        )

    diagnosis = ans.diagnosis
    check = ans.check_question

    if same or not safe(diagnosis):
        diagnosis = fallback.diagnosis

    if not safe(check):
        check = fallback.check_question

    hints = [
        h for h in ans.hint_steps
        if safe(h)
    ]

    hints = list(dict.fromkeys(hints))

    for h in fallback.hint_steps:

        if len(hints) >= 2:
            break

        if safe(h) and h not in hints:
            hints.append(h)

    return TutorAnswer(
        diagnosis,
        hints[:4],
        check
    )


# Шаблонный backend

class RuleBackend:

    def generate(
        self,
        row: dict,
        fewshot: list[dict]
    ) -> str:

        return json.dumps(
            safe_fallback(row).to_dict(),
            ensure_ascii=False
        )


# Hugging Face backend

class HFBackend:

    def __init__(self):

        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv(
            "MODEL_ID",
            DEFAULT_MODEL_ID
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id
        )

        dtype = (
            torch.float16
            if torch.cuda.is_available()
            else torch.float32
        )

        try:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype
            )

        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=dtype
            )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = model.to(self.device).eval()

        self.max_new_tokens = int(
            os.getenv("MAX_NEW_TOKENS", "192")
        )

    def generate(
        self,
        row: dict,
        fewshot: list[dict]
    ) -> str:

        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False
            )

        return self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )


# Основной backend через llama.cpp

class LlamaCppBackend:

    def __init__(self):

        import requests

        self.session = requests.Session()

        self.url = (
            os.getenv(
                "LLAMA_URL",
                "http://127.0.0.1:8081"
            ) + "/v1/chat/completions"
        )

        self.max_tokens = int(
            os.getenv("MAX_NEW_TOKENS", "192")
        )

        self.timeout = float(
            os.getenv("LLAMA_TIMEOUT", "20")
        )

    def generate(
        self,
        row: dict,
        fewshot: list[dict]
    ) -> str:

        schema = {
            "type": "object",

            "properties": {
                "diagnosis": {
                    "type": "string"
                },

                "hint_steps": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    },
                    "minItems": 2,
                    "maxItems": 4
                },

                "check_question": {
                    "type": "string"
                }
            },

            "required": [
                "diagnosis",
                "hint_steps",
                "check_question"
            ],

            "additionalProperties": False
        }

        resp = self.session.post(
            self.url,
            timeout=(2, self.timeout),
            json={
                "messages": build_messages(
                    row,
                    fewshot
                ),

                "temperature": 0,
                "max_tokens": self.max_tokens,
                "repeat_penalty": 1.1,
                "stream": False,
                "cache_prompt": True,

                "chat_template_kwargs": {
                    "enable_thinking": False
                },

                "response_format": {
                    "type": "json_object",
                    "schema": schema
                }
            }
        )

        resp.raise_for_status()

        return (
            resp.json()["choices"][0]["message"]["content"]
            or ""
        )


BACKENDS = {
    "rule": RuleBackend,
    "hf": HFBackend,
    "llamacpp": LlamaCppBackend
}


# Основной класс репетитора

class Tutor:

    def __init__(
        self,
        backend: str | None = None,
        fewshot_k: int | None = None
    ):

        name = backend or os.getenv(
            "TUTOR_BACKEND",
            "rule"
        )

        self.backend = BACKENDS[name]()

        k = (
            int(os.getenv("FEWSHOT_K", "0"))
            if fewshot_k is None
            else fewshot_k
        )

        self.fewshot = load_fewshot(k=k)

    def answer(
        self,
        row: dict
    ) -> tuple[TutorAnswer | None, str]:

        raw = ""

        try:

            raw = self.backend.generate(
                row,
                self.fewshot
            )

            parsed = parse_answer(raw)

            if parsed is None:

                print(
                    "[FALLBACK] Invalid model output",
                    flush=True
                )

                parsed = safe_fallback(row)

        except Exception as exc:

            print(
                f"[FALLBACK] {type(exc).__name__}: {exc}",
                flush=True
            )

            parsed = safe_fallback(row)

        parsed = remove_leaks(parsed, row)

        if (
            len(parsed.hint_steps) < 2

            or leaks_answer(
                parsed.text(),
                row["correct_answer"],
                row["task"]
            )
        ):

            parsed = remove_leaks(
                safe_fallback(row),
                row
            )

        if (
            not parsed.diagnosis
            or not parsed.check_question
            or len(parsed.hint_steps) < 2
            or leaks_answer(
                parsed.text(),
                row["correct_answer"],
                row["task"]
            )
        ):
            print(
                "[GUARD] No validated safe answer",
                flush=True
            )
            return None, raw

        return parsed, raw
