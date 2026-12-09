# Обучение

Приватный [Kaggle Notebook](https://www.kaggle.com/code/madiyar123zxc/qwen35-tutor-kz/edit). Версия 1 запущена в режиме **Save & Run All** как `Smoke - LoRA and GGUF b13075`. Отдельный статус текущей версии хранится в корневом `PROGRESS.md`.

Конфигурация полного запуска находится в `kaggle/training_config.json`. LoRA r=16, alpha=32, dropout=0.05, learning rate 1e-4, 2 эпохи, batch 1, gradient accumulation 8, лимит 1024, seed 2026. В smoke 2 шага и небольшой набор из 8 обучающих строк. Расчётная конфигурация ещё требует результатов GPU.

Артефакты каждого запуска включают `run_config.json`, `pip-freeze.txt`, `training_metrics.json`, `adapter/`, для полного обучения `checkpoints/`. GGUF и SHA-256 находятся в `models/`. Итоговые показатели добавляются после чтения файлов Output.

Актуальный запуск полной конфигурации — [версия 4, ID 380468596](https://www.kaggle.com/code/madiyar123zxc/qwen35-tutor-kz/log?scriptVersionId=380468596). В GPU-сессии действует обязательная предварительная проверка обучения, адаптера, экспорта и генерации. №1 и №2 останавливались до получения пригодного адаптера. В №2 T4 FP16 дала NaN при обратном проходе, поэтому №4 использует FP32 на T4.

Smoke версии 4: train loss 1,852 и 1,622, grad norm 9,783 и 9,329, eval loss 1,933 на 4 записях, два шага тренировки за 6,69 с. Подтверждены сохранение и повторная загрузка адаптера, восемь ответов от тестового GGUF в llama.cpp b13075. На 255,7 с Kaggle начала полноценное SFT. Эти значения относятся к smoke.
