import pandas as pd, numpy as np
from pathlib import Path
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)
RAW = Path('data_raw'); OUT = Path('data_prepared'); OUT.mkdir(exist_ok=True)
START, END = pd.Timestamp('2025-05-05'), pd.Timestamp('2025-08-25')
EXPERIMENT_FROM = pd.Timestamp('2025-06-02')
N_HOURS = 112 * 24
zones = pd.read_csv(RAW/'zones.csv', dtype=str)
trips = pd.read_csv(RAW/'trips.csv', dtype={'trip_id': str, 'origin_zone_id': str, 'destination_zone_id': str})
zh = pd.read_csv(RAW/'zone_hour.csv', dtype={'zone_id': str})
weather = pd.read_csv(RAW/'weather.csv')
log = []
def note(table, issue, n, decision):
    log.append(dict(table=table, issue=issue, affected=n, decision=decision))
print({k: v.shape for k, v in dict(zones=zones, trips=trips, zone_hour=zh, weather=weather).items()})

print(zones.to_string())
bad_id = (zones.zone_id != zones.zone_id.str.strip().str.upper()).sum()
zones['zone_id'] = zones.zone_id.str.strip().str.upper()
zones['zone_type'] = zones.zone_type.str.strip().str.lower()
zones['zone_name'] = zones.zone_name.str.strip()
assert zones.zone_id.is_unique and len(zones) == 8
note('zones', 'регистр и пробелы в zone_id, регистр в zone_type', int(bad_id + (pd.read_csv(RAW/'zones.csv').zone_type.str.strip() != zones.zone_type).sum()), 'привели к верхнему регистру zone_id и нижнему zone_type; правило источника: регистр и пробелы не значимы')
ZONES = set(zones.zone_id)

zh['hour'] = pd.to_datetime(zh.hour)
zh['record_updated_at'] = pd.to_datetime(zh.record_updated_at)
zh['zone_id'] = zh.zone_id.str.strip().str.upper()
zh['experiment_group'] = zh.experiment_group.str.strip().str.lower()
assert set(zh.zone_id) <= ZONES
n_raw = len(zh)
exact = zh.duplicated().sum()
multi = zh.duplicated(['hour', 'zone_id'], keep=False)
changed = (zh[multi].groupby(['hour', 'zone_id'])[['requests', 'price_offers']].nunique().gt(1).any(axis=1)).sum()
print('строк:', n_raw, ' ожидается пар час×зона:', N_HOURS * 8, ' уникальных пар:', zh.drop_duplicates(['hour','zone_id']).shape[0])
print('повторов ключа:', int(zh.duplicated(['hour','zone_id']).sum()), ' из них полных копий:', int(exact), ' ключей с изменившимися счётчиками:', int(changed))
print(zh[multi].sort_values(['hour','zone_id','record_updated_at']).groupby(['hour','zone_id']).filter(lambda g: g.requests.nunique() > 1).head(6)[['hour','zone_id','requests','price_offers','record_updated_at']].to_string())

last = zh.sort_values('record_updated_at', kind='stable').drop_duplicates(['hour','zone_id'], keep='last')
first = zh.sort_values('record_updated_at', kind='stable').drop_duplicates(['hour','zone_id'], keep='first')
naive = zh.requests.sum()
print(f'requests: все строки={naive}, последняя версия={last.requests.sum()}, первая версия={first.requests.sum()}')
print(f'price_offers: все строки={zh.price_offers.sum()}, последняя={last.price_offers.sum()}, первая={first.price_offers.sum()}')
zh = last.sort_values(['hour','zone_id']).reset_index(drop=True)
assert len(zh) == N_HOURS * 8 and not zh.duplicated(['hour','zone_id']).any()
note('zone_hour', 'повторы ключа (hour, zone_id): полные копии и пересчитанные версии', n_raw - len(zh), 'оставили версию с максимальным record_updated_at; сетка стала полной: 2688 часов × 8 зон')

print('available_scooters_start распределение хвоста:'); print(zh.available_scooters_start.value_counts().sort_index().tail(5).to_string())
print('empty_minutes > 60:', int((zh.empty_minutes > 60).sum()), zh.empty_minutes[zh.empty_minutes > 60].unique())
print('price_offers > requests:', int((zh.price_offers > zh.requests).sum()))
print('available > 140 (весь парк):', int((zh.available_scooters_start > 140).sum()))
print('пропусков:', zh[['available_scooters_start','price_per_minute','experiment_group']].isna().sum().to_dict())

m999 = zh.available_scooters_start == 999
mem = zh.empty_minutes > 60
zh['flag_avail_unknown'] = m999 | zh.available_scooters_start.isna()
zh['flag_empty_invalid'] = mem
zh.loc[m999, 'available_scooters_start'] = np.nan
zh.loc[mem, 'empty_minutes'] = np.nan
note('zone_hour', 'available_scooters_start = 999 (вероятный код неизвестного)', int(m999.sum()), 'заменили на NaN, флаг flag_avail_unknown')
note('zone_hour', 'пропуск available_scooters_start', int(zh.available_scooters_start.isna().sum() - m999.sum()), 'оставили NaN: неизвестно, а не ноль')
note('zone_hour', 'empty_minutes > 60 (все = 75)', int(mem.sum()), 'заменили на NaN, флаг flag_empty_invalid')
zh[['available_scooters_start','empty_minutes']].describe()

zh['date'] = zh.hour.dt.normalize()
per_day = zh.groupby('date').experiment_group.agg(lambda s: s.dropna().nunique())
print('число различных режимов в сутках:', per_day.value_counts().to_dict())
day_group = zh.groupby('date').experiment_group.agg(lambda s: s.dropna().iloc[0])
print('дни historical:', day_group[day_group == 'historical'].index.min().date(), '-', day_group[day_group == 'historical'].index.max().date())
assert (day_group[day_group.index < EXPERIMENT_FROM] == 'historical').all() and (day_group[day_group.index >= EXPERIMENT_FROM] != 'historical').all()
print(day_group[day_group.index >= EXPERIMENT_FROM].value_counts().to_dict())
mult = {'historical': 1.0, 'control': 1.0, 'discount': 0.85, 'surcharge': 1.15}
g_missing = zh.experiment_group.isna()
zh['flag_group_imputed'] = g_missing
zh['experiment_group'] = zh.date.map(day_group)
exp_price = np.floor(zh.base_price_per_minute * zh.experiment_group.map(mult) * 100 + 0.5 + 1e-9) / 100
ok = zh.price_per_minute.notna()
print('правило base×множитель (ROUND_HALF_UP) совпало в', int((np.abs(exp_price[ok] - zh.price_per_minute[ok]) < 0.006).sum()), 'из', int(ok.sum()), 'строк с ценой')
print('расхождения:'); print(zh[ok & (np.abs(exp_price - zh.price_per_minute) >= 0.006)][['hour','zone_id','base_price_per_minute','price_per_minute','experiment_group']].head())

p_missing = zh.price_per_minute.isna()
zh['flag_price_imputed'] = p_missing
zh['price_per_minute'] = zh.price_per_minute.fillna(exp_price)
note('zone_hour', 'пропущен experiment_group', int(g_missing.sum()), 'взяли режим из других часов тех же суток (назначение одно на город и сутки), флаг flag_group_imputed')
note('zone_hour', 'пропущен price_per_minute', int(p_missing.sum()), 'восстановили как base_price × множитель режима с ROUND_HALF_UP, флаг flag_price_imputed')
zh['price_ratio'] = zh.price_per_minute / zh.base_price_per_minute
print(zh.groupby('experiment_group').price_ratio.agg(['count','min','max']).round(3))

w = weather.copy(); w['hour'] = pd.to_datetime(w.hour)
n_w = len(w); w_exact = int(w.duplicated().sum())
print('полные копии строк:', w_exact, ' повторы часа без копий:', int(w.drop_duplicates().hour.duplicated().sum()))
w = w.drop_duplicates().sort_values('hour')
full = pd.date_range(START, END - pd.Timedelta(hours=1), freq='h')
missing_h = full.difference(w.hour)
print('пропущенные часы:', list(missing_h))
bad = w[(w.temperature_c > 45) | (w.precipitation_mm < 0) | (w.wind_m_s < 0)]
print(bad.to_string())
print(w[['temperature_c','precipitation_mm','wind_m_s']].describe().round(2))

valid = {'temperature_c': (-40, 45), 'precipitation_mm': (0, None), 'wind_m_s': (0, None)}
for c, (lo, hi) in valid.items():
    inval = (w[c] < lo) | ((w[c] > hi) if hi is not None else False)
    note('weather', f'невозможное значение {c}', int(inval.sum()), 'заменили на NaN')
    w.loc[inval, c] = np.nan
w = w.set_index('hour').reindex(full).rename_axis('hour').reset_index()
w['flag_hour_inserted'] = w.hour.isin(missing_h)
note('weather', 'полные копии строк', w_exact, 'удалили: повтор той же записи')
note('weather', 'отсутствуют часы (15.07 13:00-15:00)', len(missing_h), 'добавили строки с NaN, без интерполяции')
print('пропусков после очистки:', w[['temperature_c','precipitation_mm','wind_m_s']].isna().sum().to_dict(), ' строк:', len(w))

t = trips.copy()
n_t = len(t)
full_dup = int(t.duplicated().sum())
id_dup_after = int(t.drop_duplicates().trip_id.duplicated().sum())
print('строк:', n_t, ' полных копий:', full_dup, ' повторов trip_id после удаления копий:', id_dup_after)
for c in ['origin_zone_id', 'destination_zone_id']:
    print(c, 'нужна нормализация:', int((t[c] != t[c].str.strip().str.upper()).sum()))

t = t.drop_duplicates().copy()
assert t.trip_id.is_unique
note('trips', 'полные копии строк (один trip_id, все поля совпадают)', full_dup, 'удалили; повторов trip_id с различающимися полями нет')
for c in ['origin_zone_id', 'destination_zone_id']:
    fix = int((t[c] != t[c].str.strip().str.upper()).sum())
    t[c] = t[c].str.strip().str.upper()
    note('trips', f'регистр и пробелы в {c}', fix, 'нормализовали как в справочнике')
assert set(t.origin_zone_id) <= ZONES and set(t.destination_zone_id) <= ZONES
t['started_at'] = pd.to_datetime(t.started_at); t['ended_at'] = pd.to_datetime(t.ended_at)
sec = (t.ended_at - t.started_at).dt.total_seconds()
t['duration_min'] = sec / 60
t['billed_min'] = -(-sec // 60)
t['start_hour'] = t.started_at.dt.floor('h')
print('старт вне периода:', int(((t.started_at < START) | (t.started_at >= END)).sum()), ' финиш >= правой границы:', int((t.ended_at >= END).sum()))
print(t.duration_min.describe().round(2).to_string())

rate = zh.set_index(['hour', 'zone_id']).price_per_minute.round(2)
rate.index.names = ['start_hour', 'origin_zone_id']
t = t.join(rate.rename('rate_per_min'), on=['start_hour', 'origin_zone_id'], validate='m:1')
assert t.rate_per_min.notna().all(), 'есть поездки без зонально-часового тарифа'
t['revenue_expected_rub'] = (20 + t.billed_min * t.rate_per_min).round(2)
r = t.revenue_rub
case = np.select([r.isna(), np.isclose(r, t.revenue_expected_rub, atol=0.011), np.isclose(r / 100, t.revenue_expected_rub, atol=0.011), np.isclose(-r, t.revenue_expected_rub, atol=0.011)], ['missing', 'ok', 'x100', 'sign_flipped'], 'unexplained')
t['revenue_status'] = case
print(pd.Series(case).value_counts().to_string())
print(t[t.revenue_status.isin(['x100', 'sign_flipped'])].groupby('revenue_status').revenue_rub.describe().round(1))

fix = np.where(t.revenue_status == 'x100', r / 100, np.where(t.revenue_status == 'sign_flipped', -r, r))
t['revenue_clean_rub'] = pd.Series(fix, index=t.index).where(t.revenue_status != 'missing')
t['revenue_final_rub'] = t.revenue_clean_rub.fillna(t.revenue_expected_rub)
t['revenue_source'] = np.select([t.revenue_status == 'ok', t.revenue_status.isin(['x100','sign_flipped']), t.revenue_status == 'missing'], ['source', 'source_corrected', 'restored_by_rule'], 'unknown')
print(f'сумма как есть (без пропусков): {r.sum():,.0f}')
print(f'сумма после исправления x100 и знака, пропуски не заполнены: {t.revenue_clean_rub.sum():,.0f}')
print(f'сумма после восстановления пропусков по правилу: {t.revenue_final_rub.sum():,.0f}')
print(f'средняя за поездку: как есть {r.mean():.1f}, чистая {t.revenue_clean_rub.mean():.1f}, итог {t.revenue_final_rub.mean():.1f}')
print(t.revenue_source.value_counts().to_string())
note('trips', 'выручка в 100 раз больше правила', int((t.revenue_status == 'x100').sum()), 'разделили на 100 (совпало с пересчётом), revenue_source=source_corrected')
note('trips', 'выручка с обратным знаком', int((t.revenue_status == 'sign_flipped').sum()), 'сменили знак (совпало с пересчётом)')
note('trips', 'пропущена revenue_rub', int((t.revenue_status == 'missing').sum()), 'оставили revenue_clean_rub = NaN, а revenue_final_rub восстановили по правилу тарифа; различать по revenue_source')

starts = t.groupby(['start_hour', 'origin_zone_id']).size().rename('starts')
starts.index.names = ['hour', 'zone_id']
cmp = zh.set_index(['hour', 'zone_id'])[['requests', 'price_offers']].join(starts).fillna({'starts': 0})
print('поездок:', int(cmp.starts.sum()), ' показов цены:', int(cmp.price_offers.sum()), ' обращений:', int(cmp.requests.sum()))
print('часов с стартами больше показов:', int((cmp.starts > cmp.price_offers).sum()))
print('часов с показами, но без поездок:', int(((cmp.price_offers > 0) & (cmp.starts == 0)).sum()))
print('доля показов, ставших поездкой:', round(cmp.starts.sum() / cmp.price_offers.sum(), 3), ' доля обращений с показом:', round(cmp.price_offers.sum() / cmp.requests.sum(), 3))
print(cmp[cmp.starts > cmp.price_offers])

t['date'] = t.started_at.dt.normalize()
t['hour_of_day'] = t.started_at.dt.hour
t['dow'] = t.started_at.dt.dayofweek
t['is_weekend'] = t.dow >= 5
t['is_intra_zone'] = t.origin_zone_id == t.destination_zone_id
t['ends_after_period'] = t.ended_at >= END
agg_s = t.groupby(['start_hour', 'origin_zone_id']).agg(starts=('trip_id', 'size'), trip_revenue_rub=('revenue_final_rub', 'sum'), avg_duration_min=('duration_min', 'mean'))
agg_s.index.names = ['hour', 'zone_id']
agg_e = t.assign(end_hour=t.ended_at.dt.floor('h')).groupby(['end_hour', 'destination_zone_id']).size().rename('arrivals')
agg_e.index.names = ['hour', 'zone_id']
n0 = len(zh)
z = zh.join(agg_s, on=['hour', 'zone_id'], validate='1:1').join(agg_e, on=['hour', 'zone_id'], validate='1:1')
for c in ['starts', 'trip_revenue_rub', 'arrivals']:
    z[c] = z[c].fillna(0)
z = z.merge(w, on='hour', how='left', validate='m:1').merge(zones[['zone_id', 'zone_type']], on='zone_id', how='left', validate='m:1')
assert len(z) == n0
print('строк до/после соединений:', n0, len(z))
print('контроль: поездки', int(z.starts.sum()), 'из', len(t), '; выручка', round(z.trip_revenue_rub.sum()), 'из', round(t.revenue_final_rub.sum()))
print('финиши в пределах периода:', int(z.arrivals.sum()), 'из', len(t), ' (разница = поездки, завершившиеся за правой границей)')

z['period'] = np.where(z.hour < EXPERIMENT_FROM, 'historical', 'experiment')
z['hour_of_day'] = z.hour.dt.hour; z['dow'] = z.hour.dt.dayofweek; z['is_weekend'] = z.dow >= 5
z['net_flow'] = z.arrivals - z.starts
z['offer_rate'] = np.where(z.requests > 0, z.price_offers / z.requests.replace(0, np.nan), np.nan)
z['conversion'] = np.where(z.price_offers > 0, z.starts / z.price_offers.replace(0, np.nan), np.nan)
z['empty_share'] = z.empty_minutes / 60
print('requests=0 (offer_rate неопределена):', int((z.requests == 0).sum()), ' price_offers=0:', int((z.price_offers == 0).sum()))
print(z.groupby('experiment_group').agg(hours=('hour', 'size'), requests=('requests', 'mean'), starts=('starts', 'mean'), conv=('conversion', 'mean'), price_ratio=('price_ratio', 'mean')).round(3))

trips_out = t[['trip_id','started_at','ended_at','origin_zone_id','destination_zone_id','start_hour','date','hour_of_day','dow','is_weekend','is_intra_zone','ends_after_period','duration_min','billed_min','rate_per_min','revenue_rub','revenue_expected_rub','revenue_clean_rub','revenue_final_rub','revenue_source']]
trips_out.to_csv(OUT/'trips_clean.csv', index=False)
z.to_csv(OUT/'zone_hour_clean.csv', index=False)
w.to_csv(OUT/'weather_clean.csv', index=False)
zones.to_csv(OUT/'zones_clean.csv', index=False)
pd.DataFrame(log).to_csv(OUT/'decision_log.csv', index=False)
print({p.name: p.stat().st_size for p in OUT.iterdir()})

dl = pd.DataFrame(log)
dl['share'] = ''
dl.loc[dl.table == 'trips', 'share'] = (dl.affected / n_t).map('{:.2%}'.format)
dl.loc[dl.table == 'zone_hour', 'share'] = (dl.affected / n_raw).map('{:.2%}'.format)
dl.loc[dl.table == 'weather', 'share'] = (dl.affected / n_w).map('{:.2%}'.format)
pd.set_option('display.max_colwidth', 120)
