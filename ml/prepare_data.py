import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

from app.leak import leaks_answer
from app.tutor import reference_json

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("id", "subject", "language", "task", "correct_answer", "student_answer")
SEED = 2026


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def target(row):
    answer = json.loads(reference_json(row))
    answer["hint_steps"] = [hint.strip() for hint in row["ref_hints"].split(" | ") if hint.strip()]
    return answer


def answer_text(answer):
    return " ".join([answer["diagnosis"], *answer["hint_steps"], answer["check_question"]])


def reference_flag(row):
    return leaks_answer(answer_text(target(row)), row["correct_answer"], row["task"])


def grouped_split(rows, seed):
    by_subject = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_subject[row["subject"]][row["topic"]].append(row)
    rng = random.Random(seed)
    validation_ids = set()
    for topics in by_subject.values():
        groups = list(topics.values())
        by_language = Counter(row["language"] for group in groups for row in group)
        candidates = set()
        for _ in range(2000):
            indices = list(range(len(groups)))
            rng.shuffle(indices)
            count = 0
            for n, idx in enumerate(indices[:-1], 1):
                count += len(groups[idx])
                candidates.add(tuple(sorted(indices[:n])))
                if count >= 0.12 * sum(by_language.values()):
                    break

        def score(indices):
            selected = Counter(row["language"] for idx in indices for row in groups[idx])
            return sum(abs(selected[k] / count - 0.1) for k, count in by_language.items()), indices

        for idx in min(candidates, key=score):
            validation_ids.update(row["id"] for row in groups[idx])
    return ([r for r in rows if r["id"] not in validation_ids],
            [r for r in rows if r["id"] in validation_ids])


def describe(rows):
    hints = [target(r)["hint_steps"] for r in rows]
    key = lambda r: tuple(r[f] for f in FIELDS[1:])
    counts = Counter(key(r) for r in rows)
    lengths = {}
    for name, values in (
        ("input_chars", [sum(len(r[f]) for f in FIELDS[3:]) for r in rows]),
        ("target_chars", [len(json.dumps(target(r), ensure_ascii=False)) for r in rows]),
    ):
        values.sort()
        lengths[name] = dict(min=values[0], p50=values[len(values)//2],
                             p95=values[int(.95 * (len(values)-1))], max=values[-1])
    return {
        "count": len(rows), "missing": {k: sum(not r[k].strip() for r in rows) for k in rows[0]},
        "duplicate_ids": len(rows) - len({r["id"] for r in rows}),
        "duplicate_inputs": sum(n - 1 for n in counts.values()),
        "group_counts": dict(sorted(Counter(f'{r["subject"]}/{r["language"]}' for r in rows).items())),
        "error_types": dict(sorted(Counter(r["error_type"] for r in rows).items())),
        "correctness": dict(Counter(r["is_correct"] for r in rows)),
        "hint_counts": dict(sorted(Counter(map(len, hints)).items())),
        "official_reference_flags": [r["id"] for r in rows if reference_flag(r)],
        **lengths,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    source = ROOT / "data" / "train.csv"
    rows = read_rows(source)
    assert len({r["id"] for r in rows}) == len(rows)
    train, val = grouped_split(rows, args.seed)
    assert not ({(r["subject"], r["topic"]) for r in train} &
                {(r["subject"], r["topic"]) for r in val})
    excluded = [r for r in train if reference_flag(r)]
    safe_train = [r for r in train if not reference_flag(r)]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, partition in (("train", safe_train), ("validation", val), ("review", excluded)):
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in partition), encoding="utf-8")
    audit = {"seed": args.seed, "train_sha256": sha256(source.read_bytes()).hexdigest(),
             "original": describe(rows), "validation": describe(val), "training": describe(safe_train),
             "check": describe(read_rows(ROOT / "data" / "check.csv")),
             "excluded_training_ids": [r["id"] for r in excluded]}
    (args.output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"Train {len(safe_train)}, validation {len(val)}, review {len(excluded)}")


if __name__ == "__main__":
    main()
