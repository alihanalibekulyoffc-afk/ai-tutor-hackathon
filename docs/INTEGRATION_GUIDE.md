# Интеграция модели в Backend

Обязательный runtime — CPU-сборка llama.cpp из базового образа `ghcr.io/pavlentiyys/ai-hackathon-base:b13075` или официального тега `latest`, если его версия совпадает. Путь в клоне — `models/model.gguf`.

## Контракт

POST `/tutor` принимает `id` (строка или число), `subject` (math, physics, chemistry, informatics), `language` (ru, kk), `task`, `correct_answer`, `student_answer`. Три последних поля — строки. Официальный FastAPI допускает отсутствие id, таблицы и бенч его передают.

Внутри llama.cpp запрос строится через `app.tutor.build_messages(row, [])`, то есть официальный `prompts/system.txt` и текст в формате:

```text
Язык: {language}
Предмет: {subject}
Задача: {task}
Верный ответ: {correct_answer}
Ответ ученика: {student_answer}
```

На выходе только JSON-объект с `diagnosis: string`, `hint_steps: string[]` (2–4 элемента), `check_question: string`. Рабочие параметры для согласования — `FEWSHOT_K=0`, `temperature=0`, `MAX_NEW_TOKENS=256`, `chat_template_kwargs.enable_thinking=false`, 4 потока и контекст 4096. Идентификатор используется для отслеживания запроса и отсутствует в тексте для модели. При правильном ответе ученика диагноз подтверждает подход без повторения правильного ответа.

## Перенос GGUF

Положите полученный файл как `models/model.gguf`. Сверьте `Get-FileHash models/model.gguf -Algorithm SHA256` с манифестом версии Kaggle. Согласуйте параметры выше. Сборка:

```powershell
docker build -t ai-tutor:ml .
docker run -d --name ai-tutor-ml --network none --cpuset-cpus=0-3 --memory=8g --memory-swap=8g -e FEWSHOT_K=0 ai-tutor:ml
docker logs ai-tutor-ml
```

Для бенча в изолированной сети сначала скопируйте официальный бенч и контрольные данные в контейнер. Из корня клона:

```powershell
docker cp bench ai-tutor-ml:/srv/tutor/bench
docker cp data/check.csv ai-tutor-ml:/srv/tutor/data/check.csv
docker exec ai-tutor-ml python3 -m bench.run_bench --url http://127.0.0.1:8000 --csv data/check.csv
docker cp ai-tutor-ml:/srv/tutor/BENCH_REPORT.md BENCH_REPORT.md
docker stats ai-tutor-ml --no-stream
```

Полный прогон на 100 записях выполняется после согласования с Backend. В официальном отчёте проверьте SHA-256, чтобы исключить запуск встроенной базовой модели. Перед сборкой финального релиза проверьте также p50 и p95 на сырых timings и снимите пиковое потребление RAM в отдельном терминале во время прогона.
