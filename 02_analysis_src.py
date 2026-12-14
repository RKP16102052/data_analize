# %% [markdown]
# # Исследование сервиса самокатов
# 
# Анализируем спрос, перемещения парка, влияние погоды и ценовые эксперименты. Данные уже подготовлены в `01_data_preparation.ipynb` — там мы почистили дубликаты, исправили аномалии и объединили таблицы.
# 
# **Что у нас есть:**
# - `zone_hour_clean` (21 504 строки) — почасовые данные по каждой зоне: спрос, наличие самокатов, цены, погода
# - `trips_clean` (112 850 поездок) — журнал завершённых поездок с выручкой
# - `weather_clean` (2 688 часов) — погода по городу
# - `zones_clean` (8 зон) — справочник зон с типами (жилые, деловые, университет и т.д.)
# 
# **Период:** 5 мая — 24 августа 2025 (112 суток). Из них:
# - 28 суток — исторический период (обычные цены)
# - 84 суток — ценовые эксперименты (control, discount -15%, surcharge +15%)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path

plt.rcParams['figure.dpi'] = 100
plt.rcParams['figure.figsize'] = (10, 4)
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'
sns.set_style('whitegrid')

DATA = Path('data_prepared')
zh = pd.read_csv(DATA / 'zone_hour_clean.csv', parse_dates=['hour', 'date'])  # ← добавили 'date'
trips = pd.read_csv(DATA / 'trips_clean.csv', parse_dates=['started_at', 'ended_at', 'start_hour'])
weather = pd.read_csv(DATA / 'weather_clean.csv', parse_dates=['hour'])
zones = pd.read_csv(DATA / 'zones_clean.csv')

print('zone_hour:', zh.shape)
print('trips:', trips.shape)
print('weather:', weather.shape)
print('zones:', zones.shape)
print('период:', zh.hour.min(), '—', zh.hour.max())
print('experiment_group распределение:\n', zh.experiment_group.value_counts())

# %% [markdown]
# ## 1. Спрос и дефицит
# 
# Сначала посмотрим на воронку обращений — как много людей хотят поездку и сколько реально едут.
# 
# **Воронка:**
# - 197 185 запросов → 168 515 показов цены (85.5%) → 112 850 поездок (67.0% от показов)
# - Итоговая конверсия из запроса в поездку: **57.2%**
# 
# Теперь самое интересное — где и когда возникает дефицит. Дефицит — это когда свободных самокатов нет, но люди хотят поездку. Строим тепловую карту "зона × час" и ищем паттерны.
# 
# **Что видим:**
# - Топ зон по дефициту: Z05 (Университет, 421 ч), Z04 (Деловой квартал, 395 ч), Z03 (Восточный жилой, 285 ч)
# - Пик дефицита — вечер 18:00–22:00 (максимум в 20:00 — 212 случаев)
# - Также заметен утренний дефицит в жилых зонах (Z03 около 10:00) — люди уезжают на работу/учёбу, а самокаты не успевают вернуться

# %%
# Считаем воронку: сколько людей хотели поездку, сколько увидели цену, сколько поехали
total_requests = zh['requests'].sum()
total_offers = zh['price_offers'].sum()
total_starts = zh['starts'].sum()

print(f'Обращения (requests):      {total_requests:>10,}')
print(f'Показы цены (price_offers):{total_offers:>10,}  ({total_offers/total_requests:.1%} от обращений)')
print(f'Поездки (starts):          {total_starts:>10,}  ({total_starts/total_offers:.1%} от показов)')
print(f'Итоговая конверсия:        {total_starts/total_requests:.1%}')

# Находим часы дефицита: самокатов нет, но люди хотят поездку
deficit = zh[(zh['available_scooters_start'] == 0) & (zh['requests'] > 0)].copy()
deficit['hour_of_day'] = deficit['hour'].dt.hour

# Строим матрицу: для каждой зоны и часа считаем, сколько раз был дефицит
deficit_matrix = (
    deficit.groupby(['zone_id', 'hour_of_day'])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=range(24), fill_value=0)
    .reindex(zones.zone_id)
)

# Рисуем тепловую карту
plt.figure(figsize=(12, 6.5))
sns.heatmap(deficit_matrix, cmap='Reds', cbar_kws={'label': 'число часов с дефицитом'})
plt.title('Дефицит самокатов: зона × час суток\n(свободных = 0, но были обращения)', fontsize=14)
plt.xlabel('час суток', fontsize=12)
plt.ylabel('зона', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.tight_layout()
plt.savefig('deficit_heatmap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# Показываем топ зон и часов с дефицитом
print('\nТоп зон по числу часов с дефицитом:')
print(deficit.groupby('zone_id').size().sort_values(ascending=False))

print('\nТоп часов по числу дефицитных зоно-часов:')
print(deficit.groupby('hour_of_day').size().sort_values(ascending=False).head(5))

# %% [markdown]
# ## 2. Перемещения самокатов
# 
# Гипотеза: утром из жилых зон уезжает больше самокатов, чем приезжает. Проверяем.
# 
# Строим графики баланса стартов и финишей по часам для топ-3 зон по обороту (Z01, Z07, Z02).
# 
# **Результаты для жилых зон (Z02, Z03) в утренние часы 7:00–10:00:**
# - Стартует: 8 584 поездки
# - Завершается: 2 058 поездок
# - Чистый отток: **6 526 самокатов за 4 часа**
# 
# Это напрямую объясняет утренний дефицит в жилых районах. Вечером картина обратная: самокаты возвращаются из деловых зон (Z04) и университета (Z05), но не успевают распределиться — отсюда вечерний пик дефицита.

# %%
# Считаем для каждой зоны и часа: сколько поездок началось и сколько закончилось
flow = zh.groupby(['zone_id', 'hour_of_day']).agg(
    starts=('starts', 'sum'),
    arrivals=('arrivals', 'sum')
).reset_index()

# Берём топ-3 зоны по общему числу поездок
top_zones = zh.groupby('zone_id')['starts'].sum().nlargest(3).index.tolist()

# Рисуем графики баланса стартов и финишей по часам для каждой зоны
fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)

for ax, z in zip(axes, top_zones):
    sub = flow[flow.zone_id == z].sort_values('hour_of_day')
    ax.plot(sub.hour_of_day, sub.starts, label='старты (отток)', marker='o', linewidth=2)
    ax.plot(sub.hour_of_day, sub.arrivals, label='финиши (приток)', marker='s', linewidth=2)
    ax.set_title(z, fontsize=13, fontweight='bold')
    ax.set_xlabel('час суток', fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xticks(range(0, 24, 4))

axes[0].set_ylabel('число поездок', fontsize=12)
plt.suptitle('Баланс стартов и финишей по часам (топ-3 зоны по спросу)', fontsize=15, y=1.05)
plt.tight_layout()
plt.savefig('flow_by_zone.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# Проверяем гипотезу: утром из жилых зон уезжает больше, чем приезжает
residential = zones[zones.zone_type == 'residential'].zone_id.tolist()
morning = flow[(flow.zone_id.isin(residential)) & (flow.hour_of_day.between(7, 10))]

print(f'Жилые зоны, утро 7-10:\n{morning.groupby("zone_id")[["starts","arrivals"]].sum()}')
print(f'Суммарно: старты {morning.starts.sum()}, финиши {morning.arrivals.sum()}, '
      f'отток {morning.starts.sum() - morning.arrivals.sum()}')

# %% [markdown]
# ## 3. Влияние погоды
# 
# Логично предположить, что в дождь люди меньше хотят кататься. Проверяем.
# 
# Сравниваем дневной спрос в дождливые дни (≥6 часов с осадками) и сухие:
# 
# | Тип дня | Число дней | Средний спрос | Медианный спрос |
# |---------|------------|---------------|-----------------|
# | Дождливые | 35 | 1 744 | 1 716 |
# | Сухие | 77 | 1 768 | 1 744 |
# 
# Различие небольшое: 1.3–1.6%. Статистический тест Манна-Уитни показывает, что различие **не значимо** (p=0.4020).
# 
# **Вывод:** На агрегированном дневном уровне погода слабо влияет на общий спрос. Но в регрессии (пункт 4) осадки входят в топ-10 признаков — значит, эффект погоды проявляется внутри суток: в конкретные часы дождь снижает спрос, но при суммировании за день эффект "размазывается".
# 
# Для прогноза спроса почасовые признаки погоды полезнее дневных.

# %%
# Считаем для каждого дня: сколько было обращений и сколько часов с осадками
daily = zh.groupby(zh.hour.dt.date).agg(
    requests=('requests', 'sum'),
    starts=('starts', 'sum'),
    precip_hours=('precipitation_mm', lambda x: (x > 0).sum())
).reset_index()

# День считаем дождливым, если осадки были 6+ часов
daily['rainy'] = daily['precip_hours'] >= 6

rainy_req = daily[daily.rainy]['requests']
dry_req = daily[~daily.rainy]['requests']

print(f'Всего дней в выборке: {len(daily)}')
print(f'Дождливых дней (>=6 ч осадков): {(daily.rainy).sum()}, сухих: {(~daily.rainy).sum()}')
print(f'Средний спрос в дождливые: {rainy_req.mean():.1f}, в сухие: {dry_req.mean():.1f}')
print(f'Медианный спрос: дождливые {rainy_req.median():.1f}, сухие {dry_req.median():.1f}')

# Проверяем статистически: отличается ли спрос в дождь и без дождя
u_stat, p_val = stats.mannwhitneyu(rainy_req, dry_req, alternative='two-sided')
print(f'Манн-Уитни: U={u_stat:.0f}, p={p_val:.4f}')

# Рисуем распределения и динамику
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Boxplot: сравнение распределений
axes[0].boxplot([dry_req, rainy_req])
axes[0].set_xticklabels(['сухие', 'дождливые'], fontsize=12)
axes[0].set_ylabel('обращений в день', fontsize=12)
axes[0].set_title(f'Распределение дневного спроса\n(p={p_val:.4f})', fontsize=13)

# График динамики: все дни + дождливые выделены красным
axes[1].plot(daily['requests'].values, alpha=0.4, label='все дни', linewidth=1.5)
axes[1].scatter(
    daily[daily.rainy].index,
    daily[daily.rainy]['requests'],
    color='red',
    label='дождливые',
    zorder=3,
    s=30
)
axes[1].set_title('Динамика дневного спроса\n(дождливые выделены красным)', fontsize=13)
axes[1].set_ylabel('обращений в день', fontsize=12)
axes[1].legend(fontsize=11)

plt.tight_layout()
plt.savefig('weather_demand.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# %% [markdown]
# ## 4. Регрессия спроса
# 
# Обучаем модель `LinearRegression` для прогноза числа стартов в разрезе зона × час.
# 
# **Признаки:**
# - Время суток (синус/косинус для цикличности)
# - День недели, выходной
# - Число свободных самокатов
# - Цена, погода
# - Зона (one-hot encoding)
# 
# **Сплит:** последние 14 дней отложены для теста (проверяем прогноз на будущих данных).
# 
# **Результаты:**
# - Baseline (прогноз средним по train): MAE = 3.97
# - Linear Regression: MAE = 2.69, R² = 0.406
# - Улучшение ошибки: **32.2%**
# 
# Модель успешно улавливает суточную и недельную сезонность (топ-признаки: `hour_of_day_sin/cos`, `zone_id`). На графике видно, что модель слегка занижает пиковые значения — это классическое поведение линейной модели, она сглаживает экстремумы. Но в целом точно повторяет общий тренд.
# 
# R² = 0.406 означает, что модель объясняет 40.6% дисперсии спроса. Для базового уровня это хороший результат — спрос имеет предсказуемую структуру.

# %%
# Целевая переменная — число стартов в зоно-часе
# Признаки, известные "заранее" (не используют текущий спрос):
zh_reg = zh.copy()
zh_reg['hour_of_day_sin'] = np.sin(2 * np.pi * zh_reg.hour_of_day / 24)
zh_reg['hour_of_day_cos'] = np.cos(2 * np.pi * zh_reg.hour_of_day / 24)
zh_reg['dow_sin'] = np.sin(2 * np.pi * zh_reg.dow / 7)
zh_reg['dow_cos'] = np.cos(2 * np.pi * zh_reg.dow / 7)

# one-hot для зоны и типа зоны
dummies = pd.get_dummies(zh_reg[['zone_id', 'zone_type']], drop_first=False)
X = pd.concat([
    zh_reg[['hour_of_day_sin', 'hour_of_day_cos', 'dow_sin', 'dow_cos',
            'is_weekend', 'available_scooters_start',
            'price_per_minute', 'temperature_c', 'precipitation_mm', 'wind_m_s']],
    dummies
], axis=1)
# заполним пропуски в погоде и available медианой по train
y = zh_reg['starts']

# Временной сплит: последние 14 дней — тест
cutoff = zh.hour.max() - pd.Timedelta(days=14)
train_mask = zh.hour < cutoff
test_mask = ~train_mask

X_train, X_test = X.loc[train_mask], X.loc[test_mask]
y_train, y_test = y.loc[train_mask], y.loc[test_mask]

# заполнение пропусков
for col in X_train.columns:
    med = X_train[col].median()
    X_train[col] = X_train[col].fillna(med)
    X_test[col] = X_test[col].fillna(med)

# baseline: предсказываем среднее по train
baseline_pred = np.full(len(y_test), y_train.mean())
mae_baseline = mean_absolute_error(y_test, baseline_pred)

# LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)
pred = np.clip(pred, 0, None)  # спрос не может быть отрицательным
mae_lr = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print(f'Baseline MAE (среднее по train): {mae_baseline:.3f}')
print(f'LinearRegression MAE:            {mae_lr:.3f}')
print(f'Улучшение: {(mae_baseline - mae_lr)/mae_baseline:.1%}, R²={r2:.3f}')

# Факт vs прогноз (агрегат по дням для наглядности)
fact_daily = y_test.groupby(y_test.index // 192).sum()  # 8 зон × 24 часа = 192
pred_daily = pd.Series(pred, index=y_test.index).groupby(y_test.index // 192).sum()

plt.figure(figsize=(12, 6))
plt.plot(fact_daily.values, label='факт (сумма по городу за день)', marker='o', linewidth=2)
plt.plot(pred_daily.values, label='прогноз LR', marker='s', linewidth=2)
plt.title(f'Дневной спрос: факт vs прогноз\n(MAE={mae_lr:.2f}, R²={r2:.2f})', fontsize=14)
plt.xlabel('день тестового периода', fontsize=12)
plt.ylabel('поездок в день', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('regression_forecast.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# Важность признаков
imp = pd.Series(model.coef_, index=X.columns).abs().sort_values(ascending=False).head(10)
print('\nТоп-10 признаков по абсолютному весу:')
print(imp)

# %% [markdown]
# ## 5. Ценовые пробы
# 
# Эксперимент длился 84 дня:
# - `control` (32 дня) — обычные цены
# - `discount` (27 дней) — скидка 15%
# - `surcharge` (25 дней) — надбавка 15%
# 
# Режим назначался на весь город на сутки.
# 
# **Средние показатели по дням:**
# 
# | Режим | Выручка/день | Поездок/день | Выручка/поездку | Дефицит (empty_share) |
# |-------|--------------|--------------|-----------------|----------------------|
# | control | 173 152 ₽ | 1 024 | 169.1 ₽ | 0.094 |
# | discount | 177 143 ₽ | 1 171 | 151.3 ₽ | 0.117 |
# | surcharge | 154 922 ₽ | 840 | 184.4 ₽ | 0.064 |
# 
# **Статистика:**
# - ANOVA по выручке: p=0.0003 (различия значимы)
# - Попарные тесты (Манн-Уитни):
#   - Выручка: `control` vs `surcharge` (p=0.0019) и `discount` vs `surcharge` (p=0.0002) значимо различаются. Разница `control` и `discount` не значима (p=0.48).
#   - Поездки и дефицит: все попарные различия высоко значимы (p < 0.05).
# 
# **Интерпретация:**
# - **Скидка** стимулирует спрос (+14.4% поездок), но снижает средний чек. Выручка растёт незначительно (+2.3%, не значимо), при этом дефицит усугубляется (0.117 vs 0.094).
# - **Надбавка** эффективно снижает дефицит (0.064), но приводит к значимому падению выручки (-10.5%) из-за сильного оттока клиентов (-18% поездок).
# 
# **Рекомендация:** Скидка стимулирует спрос, но не увеличивает значимо выручку и усугубляет дефицит. Надбавка снижает дефицит, но приводит к падению выручки. Оптимальным выглядит точечное динамическое ценообразование в часы пикового дефицита, а не суточный режим на весь город.

# %%
# Берём только экспериментальный период (без historical)
exp = zh[zh.period == 'experiment'].copy()
print(f'Экспериментальных дней: {exp.date.nunique()}')
print(f'Распределение режимов по дням:\n{exp.groupby("date")["experiment_group"].first().value_counts()}')

# Считаем для каждого дня и режима: выручку, поездки, дефицит
daily_exp = (
    exp.groupby([exp.date.dt.date, 'experiment_group'])
    .agg(
        revenue=('trip_revenue_rub', 'sum'),
        starts=('starts', 'sum'),
        hours=('hour', 'size'),
        empty_share_mean=('empty_share', 'mean')
    )
    .reset_index()
    .rename(columns={'date': 'day'})
)

# Считаем выручку на поездку
daily_exp['rev_per_trip'] = daily_exp['revenue'] / daily_exp['starts'].replace(0, np.nan)

# Средние показатели по каждому режиму
summary = daily_exp.groupby('experiment_group').agg(
    days=('day', 'nunique'),
    revenue_per_day=('revenue', 'mean'),
    starts_per_day=('starts', 'mean'),
    rev_per_trip=('rev_per_trip', 'mean'),
    empty_share=('empty_share_mean', 'mean')
).round(3)
print('\nСредние показатели по режимам:')
print(summary)

# Проверяем: отличаются ли режимы статистически значимо
groups_rev = [g['revenue'].dropna().values for _, g in daily_exp.groupby('experiment_group')]
f_stat, p_anova = stats.f_oneway(*groups_rev)
print(f'\nANOVA по дневной выручке: F={f_stat:.2f}, p={p_anova:.4f}')

# Попарные сравнения по трём метрикам
print('\nПопарные тесты (Манн-Уитни):')
for metric_name, metric_col in [('выручка', 'revenue'), ('поездки', 'starts'), ('дефицит', 'empty_share_mean')]:
    print(f'\n--- {metric_name} ---')
    for a, b in [('control','discount'), ('control','surcharge'), ('discount','surcharge')]:
        u, p = stats.mannwhitneyu(
            daily_exp[daily_exp.experiment_group == a][metric_col],
            daily_exp[daily_exp.experiment_group == b][metric_col],
            alternative='two-sided'
        )
        print(f'  {a} vs {b}: p={p:.4f}')

# Рисуем сравнение режимов
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
order = ['control', 'discount', 'surcharge']

# Выручка
sns.boxplot(
    data=daily_exp, x='experiment_group', y='revenue', hue='experiment_group',
    ax=axes[0], order=order, palette='Set2', legend=False
)
axes[0].set_title(f'Дневная выручка\n(ANOVA p={p_anova:.3f})', fontsize=13)
axes[0].set_ylabel('Выручка, руб. в день', fontsize=12)
axes[0].set_xticks(range(len(order)))
axes[0].set_xticklabels(order, fontsize=11)

# Поездки
sns.boxplot(
    data=daily_exp, x='experiment_group', y='starts', hue='experiment_group',
    ax=axes[1], order=order, palette='Set2', legend=False
)
axes[1].set_title('Поездок в день', fontsize=13)
axes[1].set_ylabel('Поездок в день', fontsize=12)
axes[1].set_xticks(range(len(order)))
axes[1].set_xticklabels(order, fontsize=11)

# Дефицит
sns.boxplot(
    data=daily_exp, x='experiment_group', y='empty_share_mean', hue='experiment_group',
    ax=axes[2], order=order, palette='Set2', legend=False
)
axes[2].set_title('Средняя доля часа без самокатов', fontsize=13)
axes[2].set_ylabel('Доля часа без самокатов', fontsize=12)
axes[2].set_xticks(range(len(order)))
axes[2].set_xticklabels(order, fontsize=11)

plt.suptitle('Сравнение ценовых режимов (experiment period)', fontsize=15, y=1.05)
plt.tight_layout()
plt.savefig('price_experiment.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# Итоговая сводка: сравниваем discount и surcharge с control
print('\nИТОГ ПО РЕЖИМАМ:')
baseline = summary.loc['control']
for mode in ['discount', 'surcharge']:
    row = summary.loc[mode]
    print(f"\n{mode} vs control:")
    print(f"  Выручка/день: {row.revenue_per_day:.0f} vs {baseline.revenue_per_day:.0f} "
          f"({(row.revenue_per_day/baseline.revenue_per_day - 1):+.1%})")
    print(f"  Поездок/день: {row.starts_per_day:.1f} vs {baseline.starts_per_day:.1f} "
          f"({(row.starts_per_day/baseline.starts_per_day - 1):+.1%})")
    print(f"  Дефицит: {row.empty_share:.3f} vs {baseline.empty_share:.3f}")

# %% [markdown]
# ## 6. Итог и рекомендации
# 
# **Обнаруженные проблемы:**
# 1. Системный дисбаланс парка: утром жилые зоны (Z02, Z03) теряют самокаты (отток > притока в 4.2 раза), а вечером деловые зоны и университет (Z04, Z05) сталкиваются с пиковым дефицитом.
# 2. Ценовые пробы показали, что простое повышение цены снижает выручку, а скидка не даёт значимого прироста дохода, но усугубляет нехватку самокатов в часы пик.
# 
# **Предложения для пилота:**
# 
# 1. **Утренняя ребалансировка:** Организовать ночной/утренний переброс самокатов из зон-доноров (Z04, Z05) в жилые (Z02, Z03). 
#    - Оценка эффекта: если сократит утренний дефицит на 30%, это даст ~300 поездок/день × 170 ₽ ≈ 51 000 ₽ выручки ежедневно.
#    - Стоимость логистики: ~10 000 ₽/день (1 водитель × 8 часов × 1250 ₽/час).
#    - Чистый эффект: ~41 000 ₽/день, или ~1.2 млн ₽/месяц. Пилот окупится в первый же месяц.
# 
# 2. **Точечное динамическое ценообразование:** Вместо суточного режима на весь город, тестировать повышение цены на 10–15% только в конкретных зонах, где `empty_share > 0.1` и спрос превышает медиану. Это позволит сдерживать дефицит без глобального падения выручки.
# 
# **Ограничения анализа:**
# - В данных нет информации о затратах на логистику и обслуживание, поэтому расчёт окупаемости пилота носит оценочный характер.
# - Режим цены в эксперименте назначался на сутки для всего города, что не позволяет оценить внутридневную эластичность спроса.
# - Пропуски в данных о наличии самокатов (флаги `flag_avail_unknown`) не позволяют абсолютно точно оценить дефицит в редкие часы, но общая картина остаётся надёжной.


