"""Generate aggregate-only analytical notebooks; preserve existing notebooks."""

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
SETUP = """get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from avito_rank import config as C
plt.rcParams.update({'figure.figsize': (9, 4.5), 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
pd.set_option('display.max_rows', 20)
pd.set_option('display.max_columns', 12)
pd.set_option('display.precision', 6)
"""


def write(name, title, summary, data, results, takeaways):
    path = OUT / name
    if path.exists() and "--refresh" not in sys.argv:
        print("Preserved", path)
        return
    cells = [
        nbf.v4.new_markdown_cell("# " + title + "\n\n## Главное"),
        nbf.v4.new_code_cell(SETUP),
        nbf.v4.new_code_cell(summary),
        nbf.v4.new_markdown_cell(
            "## Задача и методика\n\nИсточник: предоставленные данные конкурса и агрегированные таблицы в `reports/`. Используется точный NDCG@10 с линейным gain: запросы без положительных меток исключаются из среднего, при равных оценках объявления сортируются лексикографически по item_id. Два временных фолда DEV: обучение на дне 0, проверка на дне 2; обучение на днях 0–1, проверка на дне 3. Между обучением и проверкой оставлен день для 24-часового окна целевой переменной. День 4 используется для поздней проверки после фиксации решения.\n\n### Допущения и ограничения\nСписки кандидатов каждого запроса сохраняются целиком. История пользователя в тесте зафиксирована до дней 8–12. Сравнения описывают наблюдаемые различия и не устанавливают причинность. При исследовании были просмотрены важности признаков первой резервной модели, обученной на всех тренировочных днях. Поэтому день 4 не считается полностью независимой слепой оценкой; его метрика не используется для выбора моделей или весов. Подробности приведены в `reports/solution.md`."
        ),
        nbf.v4.new_markdown_cell("## Данные"),
        nbf.v4.new_code_cell(data),
        nbf.v4.new_markdown_cell("## Результаты"),
    ]
    for title_cell, code in results:
        cells.extend(
            [nbf.v4.new_markdown_cell("### " + title_cell), nbf.v4.new_code_cell(code)]
        )
    cells.append(nbf.v4.new_markdown_cell("## Выводы\n\n" + takeaways))
    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3 (avito)",
                "language": "python",
                "name": "python3",
            }
        },
    )
    nbf.validate(nb)
    nbf.write(nb, path)
    print("Created", path)


write(
    "01_query_target_pctr.ipynb",
    "Запросы, целевая переменная и pCTR",
    """summary = pd.read_csv(C.REPORTS/'query_summary.csv')
display(Markdown(f"Положительные метки редки: **{summary.active.sum():,} запросов с действиями из {summary.queries.sum():,} запросов всего** за дни 0–3. NDCG pCTR равен **{summary.loc[summary.day.eq(2), 'pctr_ndcg'].iloc[0]:.6f}** на дне 2 и **{summary.loc[summary.day.eq(3), 'pctr_ndcg'].iloc[0]:.6f}** на дне 3."))""",
    """display(summary)
queries = pd.read_parquet(C.CACHE/'query_audit.parquet')
calibration = pd.read_csv(C.REPORTS/'calibration.csv')""",
    [
        (
            "Количество кандидатов в запросе",
            """fig, ax=plt.subplots()
ax.hist(queries['size'],bins=35,color='#2166ac',edgecolor='white')
ax.set(title='Кандидаты на запрос, тренировочные дни 0–3',xlabel='Число кандидатов',ylabel='Число запросов')
plt.tight_layout(); plt.show()""",
        ),
        (
            "Частота действий по децилям pCTR",
            """fig, ax=plt.subplots()
for day, group in calibration.groupby('day'):
    ax.plot(group.pctr_mean,group.any_rate,marker='o',label=f'День {day}')
ax.set(title='Частота открытия или контакта в зависимости от pCTR',xlabel='Средний pCTR в дециле каждого дня',ylabel='Наблюдаемая доля target > 0')
ax.legend(); ax.grid(alpha=.2); plt.tight_layout(); plt.show()""",
        ),
        (
            "Редкие контакты и результаты запросов",
            """display(queries.groupby('day').agg(queries=('size','size'),mean_candidates=('size','mean'),mean_positive_items=('positive','mean'),contacts=('contacts','sum'),active_fraction=('idcg',lambda s:s.gt(0).mean())))""",
        ),
    ],
    "Целевая метрика одинаково взвешивает активные запросы. Относительные признаки рассчитываются до фильтрации обучающих групп. Монотонная калибровка pCTR сама по себе не меняет порядок внутри запроса; полезность дополнительных сигналов проверяется на обоих DEV-фолдах.",
)

write(
    "02_item_user_history.ipynb",
    "Пересечение объявлений и история пользователей",
    """overlap = pd.read_csv(C.REPORTS/'overlap.csv').iloc[0]
display(Markdown(f"**{int(overlap.overlap_items):,}** уникальных объявлений встречаются и в train, и в test; **{overlap.warm_test_rows/overlap.test_rows:.1%}** строк теста относятся к таким объявлениям. История пользователей в тесте содержит только события до тестового периода."))""",
    """drift=pd.read_csv(C.REPORTS/'drift.csv')
flags=pd.read_csv(C.REPORTS/'user_flags.csv')
display(pd.read_csv(C.REPORTS/'overlap.csv'))""",
    [
        (
            "Доступность истории пользователя",
            """history=flags.groupby(['split','day']).apply(lambda g: pd.Series({'history_present':g.loc[g.user_history_present.eq(1),'rows'].sum()/g.rows.sum(),'known_user':g.loc[g.user_known.eq(1),'rows'].sum()/g.rows.sum()}),include_groups=False).reset_index()
fig, ax=plt.subplots()
for split,g in history.groupby('split'):
    ax.plot(g.day,g.history_present,marker='o',label=f'{"Обучение" if split == "train" else "Тест"}: история')
ax.set(title='Доля строк с историей пользователя по дням',xlabel='Относительный день',ylabel='Доля строк',ylim=(0,1))
ax.legend(); plt.tight_layout(); plt.show()
display(history)""",
        ),
        (
            "Пропуски сохраняются отдельным сигналом",
            """display(drift.pivot_table(index='column',columns=['split','day'],values='missing').round(4))""",
        ),
    ],
    "Пропуски представлены отдельными индикаторами. Проверена модель без истории пользователя; её качество ниже. В тесте история зафиксирована заранее, поэтому переносимость сигналов давности остаётся риском. Статистики по объявлениям допустимы только по более ранним меткам.",
)

write(
    "03_text_relevance.ipynb",
    "Текстовая релевантность",
    """probe=pd.read_csv(C.REPORTS/'lexical_probe.csv')
display(Markdown('Лексические оценки сравниваются на выборке из 2 000 целых запросов каждого дня. Их сочетание с pCTR проверяется на полных DEV-фолдах. Исходные запросы и заголовки здесь не выводятся.'))""",
    """display(probe.pivot(index='feature',columns='day',values='ndcg'))""",
    [
        (
            "Текстовые сигналы и pCTR на одинаковых запросах",
            """fig, ax=plt.subplots(figsize=(9,5.5))
labels={'coverage':'Покрытие слов запроса','digit_coverage':'Совпадение чисел','jaccard':'Коэффициент Жаккара','pctr':'pCTR'}
for (feature,g),marker in zip(probe.groupby('feature'),['o','s','^','D']):
    ax.plot(g.day,g.ndcg,marker=marker,label=labels[feature])
ax.set(title='Точный NDCG@10 лексических сигналов на выборке запросов',xlabel='Тренировочный день',ylabel='Средний NDCG@10')
ax.set_xticks(sorted(probe.day.unique()))
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
ax.grid(alpha=.2); plt.tight_layout(); plt.show()""",
        ),
        (
            "Сравнение признаков на полной валидации",
            """models=pd.read_csv(C.REPORTS/'selected_models.csv')
display(models.head(15))""",
        ),
    ],
    "Нормализация учитывает Unicode и маркеры скрытых контактов. Используются совпадения слов и номеров моделей, символьный и словный TF-IDF, BM25. Словари обучаются только на разрешённой части каждого фолда. E5 и BGE работают локально с зафиксированными версиями весов.",
)

write(
    "04_drift_validation.ipynb",
    "Временная валидация и сдвиг распределений",
    """display(Markdown(f"Фолды DEV: `{C.DEV}`. Поздняя проверка: `{C.HOLDOUT}`. Финальное обучение: `{C.FINAL}`; дни теста: `{C.TEST_DAYS}`. Выбор моделей и весов ансамбля основан только на DEV-прогнозах."))""",
    """drift=pd.read_csv(C.REPORTS/'drift.csv')
display(drift.pivot_table(index='column',columns=['split','day'],values='median'))""",
    [
        (
            "Изменение pCTR во времени",
            """fig, ax=plt.subplots()
for split,g in drift[drift.column.eq('pctr')].groupby('split'):
    ax.plot(g.day,g['median'],marker='o',label='Обучение' if split == 'train' else 'Тест')
    ax.fill_between(g.day,g.p05,g.p95,alpha=.12)
ax.set(title='Распределение предоставленного pCTR по дням',xlabel='Относительный день',ylabel='pCTR: медиана и 5–95-й процентили')
ax.legend(); plt.tight_layout(); plt.show()""",
        ),
        (
            "Давность просмотров пользователя",
            """fig, ax=plt.subplots()
for split,g in drift[drift.column.eq('user_item_hours_since_view')].groupby('split'):
    ax.plot(g.day,g['median'],marker='o',label='Обучение' if split == 'train' else 'Тест')
ax.set(title='Давность последнего просмотра объявления, без пропусков',xlabel='Относительный день',ylabel='Медианное число часов с просмотра')
ax.legend(); plt.tight_layout(); plt.show()""",
        ),
    ],
    "Разрыв между обучением и проверкой защищает 24-часовое окно меток. Зафиксированная история в тесте отличается от скользящей истории обучения. Для выбранного решения проводится одна поздняя проверка на дне 4; модели и веса по её результату не подбираются.",
)

write(
    "05_baselines_features.ipynb",
    "Модели, признаки и выбор решения",
    """import json
selected=pd.read_csv(C.REPORTS/'selected_models.csv')
selection=json.loads(C.CHAMPION_CONFIG.read_text())
blend_scores=dict(zip(C.DEV,selection['specification']['folds']))
best=selected.iloc[0]
display(Markdown(f"Финальный ансамбль: **{selection['champion']}**, средний NDCG@10 двух DEV-фолдов **{selection['specification']['ndcg']:.6f}**. Лучшая одиночная модель: **{best['run']}**, **{best['mean']:.6f}**. Поздняя проверка и ограничения описаны в `reports/solution.md`."))""",
    """experiments=pd.read_csv(C.REPORTS/'experiments.csv')
display(selected.head(20))""",
    [
        (
            "Кривые обучения на временных фолдах",
            """top=selected['run'].head(6)
fig, axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
for ax,fold in zip(axes,['d2','d3']):
    rows=experiments[experiments.run.isin(top)&experiments.fold.eq(fold)]
    for run,g in rows.groupby('run'):
        ax.plot(g.trees,g.ndcg,marker='.',label=run)
    ax.axhline(rows.pctr.iloc[0],color='black',linestyle='--',label='pCTR')
    ax.axhline(blend_scores[fold],color='#006d2c',linestyle=':',linewidth=2,label='Финальный ансамбль')
    ax.set(title=f'Валидация {fold}',xlabel='Число итераций обучения',ylabel='Точный NDCG@10')
axes[1].legend(fontsize=8); plt.tight_layout(); plt.show()""",
        ),
        (
            "Выбранные параметры и прирост метрики",
            """display(experiments[experiments.selected][['run','fold','trees','ndcg','pctr','delta','objective','features']].sort_values(['run','fold']).tail(30))""",
        ),
        (
            "Зафиксированное решение и поздняя проверка",
            """scores=pd.read_csv(C.REPORTS/'final_scores.csv')
display(scores.rename(columns={'model':'Решение','d2':'День 2','d3':'День 3','mean':'Среднее DEV','day4':'День 4'}))
display(Markdown('Веса и параметры зафиксированы до оценки дня 4. Резерв проверен только на DEV. День 4 не считается полностью независимым от исследовательской диагностики: ранее были просмотрены важности признаков первой модели на всех тренировочных днях.'))
display(pd.read_csv(C.REPORTS/'paired_champion_seedmix_vs_blend_e5_compact.csv').rename(columns={'model':'Модель','reference':'Сравнение','fold':'Фолд','active_queries':'Активных запросов','delta':'Прирост NDCG','lower_95':'Нижняя граница 95%','upper_95':'Верхняя граница 95%','bootstrap_repeats':'Повторов bootstrap'}))""",
        ),
    ],
    "Число деревьев выбирается по среднему NDCG двух временных DEV-фолдов. Небольшие различия проверяются парным bootstrap по запросам. В таблицах сохранены и слабые эксперименты. Качество на скрытом тесте неизвестно.",
)
