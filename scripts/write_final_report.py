"""Собрать описание решения из сохранённых результатов экспериментов."""

import argparse
import json
from pathlib import Path

import pandas as pd

from avito_rank import config as C


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def dev_scores(name):
    path = C.RUNS / name
    if (path / "blend.json").exists():
        return dict(zip(C.DEV, read(path / "blend.json")["folds"]))
    spec = read(path / "best.json")
    rows = pd.read_csv(path / "cv.csv")
    rows = rows[rows.trees.eq(spec["iterations"])]
    return dict(zip(rows.fold, rows.ndcg))


def table(rows, columns):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|")

    return (
        "| "
        + " | ".join(columns)
        + " |\n| "
        + " | ".join(["---"] * len(columns))
        + " |\n"
        + "\n".join(
            "| " + " | ".join(cell(row.get(col)) for col in columns) + " |"
            for row in rows
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backup", required=True)
    args = parser.parse_args()
    selection = read(C.CHAMPION_CONFIG)
    champion = selection["champion"]
    holdout = read(C.RUNS / champion / "holdout_metadata.json")
    manifest = read(C.ARTIFACTS / "final" / "submission_manifest.json")
    verification = read(C.METADATA / "submission_verification.json")
    inference = read(C.METADATA / "inference_verification.json")
    if not inference["packed_ranking_exact"]:
        raise ValueError("Повторный inference изменил финальное ранжирование")
    dev, backup = dev_scores(champion), dev_scores(args.backup)
    source = pd.read_csv(C.REPORTS / "experiments.csv")
    baseline = source.groupby("fold").pctr.first().to_dict()
    scores = [
        {
            "model": "pCTR",
            **baseline,
            "mean": sum(baseline.values()) / 2,
            "day4": holdout["pctr"],
        },
        {
            "model": champion,
            **dev,
            "mean": sum(dev.values()) / 2,
            "day4": holdout["ndcg"],
        },
        {
            "model": args.backup,
            **backup,
            "mean": sum(backup.values()) / 2,
            "day4": None,
        },
    ]
    comparison = table(
        [
            {
                "Решение": r["model"],
                "День 2": r["d2"],
                "День 3": r["d3"],
                "Среднее DEV": r["mean"],
                "День 4": r["day4"],
            }
            for r in scores
        ],
        ["Решение", "День 2", "День 3", "Среднее DEV", "День 4"],
    )
    spec = selection["specification"]
    weights = dict(zip(spec.get("members", [champion]), spec.get("weights", [1.0])))
    members = table(
        [
            {
                "Модель": name,
                "Функция потерь": s["kind"],
                "Признаки": s["block"],
                "Деревья": s["iterations"],
                "Глубина": s["depth"],
                "Seed": s.get("seed", 42),
                "Вес": weights[name],
            }
            for name, s in selection["member_specs"].items()
        ],
        ["Модель", "Функция потерь", "Признаки", "Деревья", "Глубина", "Seed", "Вес"],
    )
    timing = [
        read(p)
        for pattern in ["e5_*_d*.json", "bge96_*_d*.json"]
        for p in C.CACHE.glob(pattern)
    ]
    experiment_minutes = source.groupby(["run", "fold"]).seconds.max().sum() / 60
    neural_minutes = sum(r.get("seconds", 0) for r in timing) / 60
    report = f"""# Решение задачи ранжирования Avito

## Качество и выбор модели

{comparison}

DEV — среднее двух временных фолдов с одинаковым весом. Параметры и веса зафиксированы до вычисления NDCG дня 4. Резервное решение выбрано по DEV и отдельно на дне 4 не оценивалось. Метрика скрытого теста неизвестна; автоматической отправки на платформу не было.

**Ограничение валидации.** Во время исследования были просмотрены важности признаков первой резервной модели, обученной на днях 0–4. Метрика дня 4 не использовалась для выбора моделей или весов, однако этот день нельзя считать полностью независимым от исследовательской диагностики. Его результат — поздняя временная проверка с указанной оговоркой. Интервалы парного bootstrap по DEV описательные: они рассчитаны после выбора решения и предполагают независимость запросов.

## Финальная конфигурация

{members}

Преобразование оценок перед смешиванием: `{spec.get("mode", "raw")}`. Для `rank` используется процентиль оценки внутри полного списка кандидатов запроса; затем оценки складываются с указанными весами. Полные параметры — `configs/champion.json`, резерв — `configs/backup.json`. Расширенный ансамбль из пяти моделей дал 0,309098 против 0,309004, но ухудшил один фолд; прирост слишком мал для добавления ещё одной модели.

Poisson-модели предсказывают нормированный gain `target / IDCG@10` с фиксированным смещением `log(pCTR / sum_query(pCTR))`. IDCG используется только для обучающей метки и оценки. MultiClass предсказывает ожидаемый gain `P(1) + 3·P(3)`. Относительные признаки строятся по полному запросу до исключения неактивных обучающих групп. На валидации и в тесте кандидаты не фильтруются. В признаки не попадают ID, день, целевая переменная и исходные тексты.

Метрика: линейный gain 0/1/3, скидка `log2(position + 1)`, первые 10 позиций. При равных оценках используется лексикографический порядок `item_id`. В среднее входят только запросы с положительным IDCG. Экспоненциальный gain не используется.

## Данные и признаки

Обучение: 3 241 272 пары, 95 040 запросов, дни 0–4. Тест: 979 632 пары, 29 368 запросов, дни 8–12. Ключи уникальны, состав test и sample_submission совпадает. Валидация: обучение на дне 0 → день 2; обучение на днях 0–1 → день 3. Поздняя проверка: обучение на днях 0–2 → день 4. Разрыв в один день защищает 24-часовое окно меток. Финальные модели обучены на днях 0–4.

В днях 0–3 действия встречаются у 24 895 из 75 956 запросов (32,78%); контактов всего 1 249 строк. Базовые признаки дополнены рангами, долями, отступами pCTR от максимума и медианы, относительными ценами и возрастом, историей просмотров, индикаторами пропусков, совпадениями слов и числовых токенов. Проверены TF-IDF/BM25, обучаемые только на разрешённой части фолда. Открытые E5 и BGE разрешены правилами по подтверждению владельца проекта и работают полностью локально, без отправки текстов в API. Версии весов зафиксированы в `config.py`: E5 — MIT, BGE — Apache-2.0; длина входа 96 токенов. BGE оценивает все пары.

История пользователя есть в 74,21% строк train и 77,24% test. В тесте она зафиксирована до начала периода; медианная давность просмотра растёт примерно с 47 до 139 часов. Это риск переноса. Поэтому отдельно проверено исключение признаков давности. Только 11,71% строк теста относятся к объявлениям, встречавшимся в train; статистики прошлых меток по объявлениям не улучшили DEV. Нулевые цены и крайние значения сохранены с логарифмическими/относительными преобразованиями. Исходный pCTR остаётся float64; ограничение применяется только к производным логарифмам.

## Эксперименты и воспроизведение

Измерено {source.run.nunique()} конфигураций одиночных моделей. Результаты и контрольные точки — `experiments.csv`, выбранные итерации — `selected_models.csv`, ансамбли — `blends.csv`, сетки весов — `blend_trials.csv`. Проверены CatBoost, LightGBM, XGBoost, несколько pointwise и ranking-функций потерь, отключение истории, глубины, регуляризация и seed. Нейросеть на пересечениях признаков переобучалась: ошибка на обучении снижалась, DEV NDCG ухудшался; в финал она не включена. Слабые измеренные результаты сохранены.

Суммарное записанное время DEV-фолдов — {experiment_minutes:.1f} мин, включая загрузку признаков и контрольные точки; извлечение нейронных признаков — {neural_minutes:.1f} мин. Оборудование: 15,6 ГБ RAM, 12 логических CPU, RTX 5060 Ti 8 ГБ; используется 6 CPU-потоков. Тяжёлые GPU-задачи выполнялись последовательно. Повторное GPU-обучение может немного отличаться; сохранённые модели воспроизводят упакованное ранжирование точно.

Запуск описан в README. Шесть основных ноутбуков исполнены с сохранёнными результатами. Статические графики просмотрены; проверка полного HTML-представления недоступна в текущем браузерном инструменте. Служебные протоколы хранятся локально в `artifacts/metadata/`.

## Файлы для отправки

- Основной: `artifacts/final/submission-top10.txt`.
- Резерв: `artifacts/final/backup-top10.txt` (E5-ансамбль `{args.backup}`).
- Исходные оценки: `artifacts/final/submission.csv` и `backup.csv`.
- Исходный код и документация: `artifacts/final/solution-source.zip`.

Проверены все {manifest["rows"]:,} пар и {manifest["queries"]:,} запросов: совпадение ключей, конечность оценок, соответствие CSV упакованному файлу, уникальность и границы всех декодированных индексов top-10. Использован неизменённый официальный упаковщик. Повторный запуск сохранённых моделей дал тот же упакованный файл. Заголовок: `{verification["header"]}`. SHA256 основного файла: `{verification["packed_sha256"]}`.

Первым следует отправить основной файл. Резерв сохранён для отдельной попытки с другим семантическим сигналом. Публичная метрика заполняется в `submissions.csv` только после фактической отправки.
"""
    (C.REPORTS / "solution.md").write_text(report, encoding="utf8")
    pd.DataFrame(scores).to_csv(C.REPORTS / "final_scores.csv", index=False)
    pd.DataFrame(
        [
            {
                "run": champion,
                "file": "artifacts/final/submission-top10.txt",
                "status": "prepared_not_submitted",
                "public_ndcg": None,
            },
            {
                "run": args.backup,
                "file": "artifacts/final/backup-top10.txt",
                "status": "backup_not_submitted",
                "public_ndcg": None,
            },
        ]
    ).to_csv(C.REPORTS / "submissions.csv", index=False)
    readme_path = C.ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf8")
    marker = "\n## Измеренное качество\n"
    readme = (
        readme.split(marker)[0]
        + marker
        + "\n"
        + comparison
        + "\n\nПодробности и ограничения: [описание решения](reports/solution.md). Качество скрытого теста пока неизвестно.\n"
    )
    readme_path.write_text(readme, encoding="utf8")
    print("Описание решения сохранено", flush=True)


if __name__ == "__main__":
    main()
