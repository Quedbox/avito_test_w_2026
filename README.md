# Ранжирование объявлений Avito

Решение конкурса на точный NDCG@10: временная валидация, признаки запросов и истории пользователя, текстовая релевантность BGE/E5, CatBoost и ансамблирование. Все данные и вычисления остаются локальными.

## Готовые результаты

- Основной файл для отправки: [submission-top10.txt](artifacts/final/submission-top10.txt).
- Резервный E5-ансамбль: [backup-top10.txt](artifacts/final/backup-top10.txt).
- Оценки всех пар: `artifacts/final/submission.csv` и `backup.csv`.
- Описание экспериментов и ограничений: [reports/solution.md](reports/solution.md).
- Архив исходников: `artifacts/final/solution-source.zip`.

Файлы упакованы неизменённым официальным `scripts/pack_submission.py`. На платформу они автоматически не отправляются. Обученные модели и промежуточные результаты сохранены в `artifacts/experiments/`; веса текстовых моделей — в `.cache/huggingface/`. Эти каталоги не входят в Git и архив исходников.

## Установка и данные

Команды выполняются в PowerShell из корня проекта. Основное окружение использует Python 3.13 и зафиксированные зависимости из `uv.lock`.

```powershell
$env:UV_CACHE_DIR = "$PWD/.cache/uv"
uv sync --frozen
uv run --frozen python -m avito_rank.prepare --convert
```

В `data/raw/` должны лежать файлы организаторов: `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `README.md`. Конвертация сохраняет исходные данные и проверяет ключи, типы, дни и соответствие sample/test. Если Parquet уже существует, повторная конвертация не требуется.

## Повторное получение финального файла

При наличии сохранённых моделей и признаков:

```powershell
uv run --frozen python scripts/predict_champion.py
# Резервное решение:
uv run --frozen python scripts/predict_champion.py --selection configs/backup.json --stem backup
```

Параметры моделей, выбранное число деревьев и веса ансамблей находятся в `configs/champion.json` и `configs/backup.json`. Скрипт проверяет их соответствие сохранённым моделям, объединяет прогнозы по ключам, запускает официальный упаковщик и сохраняет результат в `artifacts/final/`.

Для повторного обучения с теми же параметрами:

```powershell
uv run --frozen python scripts/predict_champion.py --refit
```

GPU-обучение может незначительно отличаться между запусками. Повторный inference сохранённых моделей проверен на точное совпадение упакованного ранжирования.

## Извлечение текстовых признаков с нуля

Для PyTorch используется отдельное окружение, чтобы не менять зависимости основного проекта. На этой машине проверена RTX 5060 Ti 8 ГБ и CUDA 12.8.

```powershell
uv venv .venv-semantic --python .venv/Scripts/python.exe
uv pip install --python .venv-semantic/Scripts/python.exe torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-semantic/Scripts/python.exe -r requirements/semantic-windows.txt
uv pip install --python .venv-semantic/Scripts/python.exe -e . --no-deps
$env:HF_HOME = "$PWD/.cache/huggingface"
$env:HF_HUB_DISABLE_TELEMETRY = '1'

# Загрузка фиксированных версий, признаки, обучение и упаковка:
uv run --frozen python scripts/predict_champion.py --refit --prepare-neural
# Полное воспроизведение резерва:
uv run --frozen python scripts/predict_champion.py --selection configs/backup.json --stem backup --refit --prepare-neural
```

Открытые предобученные модели разрешены. Используются `BAAI/bge-reranker-v2-m3` (Apache-2.0) и `intfloat/multilingual-e5-small` (MIT); точные ревизии заданы в `src/avito_rank/config.py`. Длина входа ограничена 96 токенами. Тексты запросов и объявлений обрабатываются локально. BGE рассчитывается для всех кандидатов, E5 использует префиксы query/passage и нормированные эмбеддинги.

## Метрика и валидация

Gain равен `target`: 0, 1 или 3. Скидка — `log2(position + 1)`, учитываются первые 10 позиций. При равных оценках объявления сортируются лексикографически по `item_id`. Среднее вычисляется по запросам с положительным IDCG; экспоненциальный gain не используется.

Фолды DEV: день 0 → день 2 и дни 0–1 → день 3. Между обучением и проверкой оставлен один день для 24-часового окна меток. Число деревьев, модели и веса выбираются по среднему двух DEV-фолдов. День 4 проверяется один раз после фиксации решения; финальное обучение использует дни 0–4, тест — дни 8–12.

Оговорка: при исследовании были просмотрены важности признаков первой резервной модели, обученной на днях 0–4. Метрика дня 4 не использовалась для подбора, однако поздняя проверка не считается полностью независимой от исследовательской диагностики. История пользователя в тесте зафиксирована заранее и отличается от скользящей истории обучения; это дополнительный риск переноса.

Относительные признаки рассчитываются по полным спискам кандидатов до фильтрации обучающих групп. Валидационные запросы не фильтруются. Словари TF-IDF/BM25 обучаются только на разрешённых днях фолда. ID, день, целевая переменная и исходный текст не входят в табличную матрицу.

## Анализ и эксперименты

Основные исполняемые ноутбуки:

1. [00_data_audit.ipynb](notebooks/00_data_audit.ipynb) — схема, ключи, пропуски и распределения.
2. [01_query_target_pctr.ipynb](notebooks/01_query_target_pctr.ipynb) — запросы, редкие метки и pCTR.
3. [02_item_user_history.ipynb](notebooks/02_item_user_history.ipynb) — пересечение объявлений и история.
4. [03_text_relevance.ipynb](notebooks/03_text_relevance.ipynb) — текстовые сигналы.
5. [04_drift_validation.ipynb](notebooks/04_drift_validation.ipynb) — временной сдвиг и схема проверки.
6. [05_baselines_features.ipynb](notebooks/05_baselines_features.ipynb) — сравнение моделей и кривые обучения.

Таблицы в `reports/`: `experiments.csv` содержит все измеренные контрольные точки, `selected_models.csv` — выбранные итерации, `blends.csv` и `blend_trials.csv` — ансамбли и сетки весов. Оценки OOF и модели отдельных запусков хранятся в `artifacts/experiments/`. Для нейросетевого эксперимента столбец `trees` означает полные проходы оптимизатора; единица счётчика указана в конфигурации запуска.

```powershell
uv run --frozen python -m avito_rank.audit
uv run --frozen python -m avito_rank.review
uv run --frozen python scripts/make_notebooks.py --refresh
uv run --frozen python scripts/execute_notebooks.py

# Пример нового эксперимента: имя должно быть уникальным.
uv run --frozen python -m avito_rank.train dev --name my_experiment --model cat_poisson --block bge --iterations 1200 --depth 4 --gpu --drop-recency --learning-rate 0.04 --l2 10
```

Код разделён на загрузку и проверку данных, признаки, метрику, обучение и упаковку. Технические протоколы находятся в игнорируемом `artifacts/metadata/`. Исходная работа до развития решения сохранена в локальном архиве `artifacts/initial_snapshot_20261220_122757/`.

## Проверки

```powershell
uv run --frozen pytest -q
uv run --frozen ruff check .
uv run --frozen python scripts/verify_inference.py
uv run --frozen python scripts/verify_final_submission.py
```

Проверяются точная метрика и ничьи, граница top-10, запросы без действий, ключи, временные разрывы, преобразования ансамбля и официальный формат. Полная проверка submission сопоставляет CSV с test, повторно упаковывает его и проверяет все декодированные индексы top-10.

## Измеренное качество

| Решение | День 2 | День 3 | Среднее DEV | День 4 |
| --- | --- | --- | --- | --- |
| pCTR | 0.281075 | 0.262061 | 0.271568 | 0.263564 |
| champion_seedmix | 0.314804 | 0.303205 | 0.309004 | 0.300741 |
| blend_e5_compact | 0.309537 | 0.297777 | 0.303657 | — |

Подробности и ограничения: [описание решения](reports/solution.md). Качество скрытого теста пока неизвестно.
