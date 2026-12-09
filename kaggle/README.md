# Kaggle

Откройте [существующий приватный Notebook](https://www.kaggle.com/code/madiyar123zxc/qwen35-tutor-kz/edit). Через **File → Import Notebook → File → Browse Files → Import** загрузите `train_qwen35.ipynb`. Установите **GPU T4 x2** и **Internet on** в **Session options**. Профиль с одной совместимой GPU подходит. По умолчанию полное обучение использует одну карту.

**Save Version → Save & Run All (Commit) → Save** запускает отдельную облачную версию. Её можно наблюдать через **Show Versions**, а выходные файлы — во вкладке **Output** открытой версии. Полное обучение пишет в `/kaggle/working/train`. Для smoke используйте `python -m kaggle.build_notebook --mode smoke --output ../qwen35-smoke.ipynb` из checkout. После изменения Python-кода пересоберите обе версии. Notebook встраивает ML-исходники и хеш, а данные и официальный Backend клонирует по закреплённому commit.

Для возобновления добавьте успешно сохранённую предыдущую версию как Input через **Add Input → Notebook Output**. Найдите `train/checkpoints/checkpoint-N` с `adapter_model.safetensors`, `trainer_state.json`, `optimizer.pt`, `scheduler.pt` и сохранённым RNG. Пропишите абсолютный путь `/kaggle/input/…/train/checkpoints/checkpoint-N` в `RESUME_FROM` первой ячейки. Оставьте тот же seed, конфигурацию и режим train. Если предыдущая версия аварийно завершилась и Output недоступен, локальные файлы внутри её GPU-сессии могут пропасть.

По умолчанию `RUN_SMOKE_GATE=True`: train-версия с нуля проверяет два шага SFT, повторную загрузку адаптера, экспорт и генерацию на той же сессии перед полным обучением. Состояние трёх проверок сохранится в `train/gate_*_status.json`. Успешное восстановление из checkpoint пропускает повторную проверку.
