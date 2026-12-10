# Обучение Qwen3.5-0.8B

[Версия 4, ID 380468596](https://www.kaggle.com/code/madiyar123zxc/qwen35-tutor-kz/log?scriptVersionId=380468596) завершилась за 9413,5 с. Trainer выполнил 456 шагов за 5458,236 с. Средний training loss 0,28147, итоговый eval loss 2,75379.

База `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`. LoRA FP32 на одной T4, ранг 16, alpha 32, dropout 0,05, learning rate 1e-4, 2 эпохи, batch 1, накопление 8, seed 2026, ограничение последовательности 1024. Полный конфиг в `kaggle/training_config.json`; фактические версии в `train/run_config.json`, `train/pip-freeze.txt`. В GPU-сессии проверены два шага FP32, повторная загрузка адаптера, экспорт и генерация.

Артефакты версии 4 находятся в `train/adapter`, `train/checkpoints/checkpoint-450`, `train/checkpoints/checkpoint-456`, `train/models`, `train/gguf`, `train/validation`. Идентификатор и хеш локального файла внесены в `artifacts/manifest.json`.
