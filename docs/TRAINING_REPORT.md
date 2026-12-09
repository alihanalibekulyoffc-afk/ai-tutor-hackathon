# Обучение

Приватный [Kaggle Notebook](https://www.kaggle.com/code/madiyar123zxc/qwen35-tutor-kz/edit). Версия 1 запущена в режиме **Save & Run All** как `Smoke - LoRA and GGUF b13075`. Отдельный статус текущей версии хранится в корневом `PROGRESS.md`.

Конфигурация полного запуска находится в `kaggle/training_config.json`. LoRA r=16, alpha=32, dropout=0.05, learning rate 1e-4, 2 эпохи, batch 1, gradient accumulation 8, лимит 1024, seed 2026. В smoke 2 шага и небольшой набор из 8 обучающих строк. Расчётная конфигурация ещё требует результатов GPU.

Артефакты каждого запуска включают `run_config.json`, `pip-freeze.txt`, `training_metrics.json`, `adapter/`, для полного обучения `checkpoints/`. GGUF и SHA-256 находятся в `models/`. Итоговые показатели добавляются после чтения файлов Output.
