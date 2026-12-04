# Основная серия Scale100 без Q1 и router

Использовать `--scope full`. Старый режим `--scope all` остаётся доступен, но **не относится к этому запуску**.
Новый каталог результатов: `/auto/datasets/kondyurin/FinTexTS/runs/fintexts_scale100_full_v1`.
Старый общий каталог и сохранённые источники reuse не изменяются.

## План и порядок

100 акций из `scale100/official_cohort.json`, seeds **7,17,27**:

| Этап основной очереди | Конфигурации | Слоты |
| --- | ---: | ---: |
| Ценовые mean: W=10,20,40,60,80 × lags=[1,5], [1,5,20], [1,2,5,10,20] | 15 | 4500 |
| Uniform с теми же пятью окнами | 5 | 1500 |
| Исходная общая текстовая голова FiLM-baseline | 1 | 300 |
| Всего | 21 | **6300** |

Сначала заканчиваются все 15 ценовых конфигураций на всех 300 парах. Перед первой uniform
очередь автоматически сохраняет и проверяет `reports/price15_complete/REPORT.md`.
В нём есть выбор по полному validation, индивидуальные и глобальные top-1/top-2/top-3,
стабильность между seeds, ошибки по акциям и сохранённые компоненты ансамблей.
Потом очередь продолжает uniform и baseline. В итоговом отчёте добавляются сравнения
ценовых mean с uniform **того же окна**, а также baseline.
Состав ансамбля выбирается только по validation; усредняются прогнозы, затем считаются ошибки.
Все акции и seeds имеют равный вес; std — sample std между тремя seed-средними.

Полный протокол сохраняет прежние TRAIN/test, train-only scaler, временные окна,
выбор checkpoint по всему validation 2022 и настройки mean. Q1-обучения, кэш экспертов,
router и его этапы не создаются и не требуются ни inventory, ни audit, smoke или анализу.
Baseline использует существующий явно выделенный `full_validation_control`, а не Q1 selection.
Имя общего worker-файла `q1_worker.py` историческое: ему передаются **только** 300 full-baseline
задач; его Q1-ветка в этом режиме не вызывается. Новый full-baseline не требует квартальных
назначений validation. Старый формат метаданных сохранённых baseline проверяется совместимо.

Reuse остаётся строгим: настройки, исходные данные, scaler, окна/цели/даты, инициализация,
порядок TRAIN, источник SHA, checkpoint и воспроизведённые ошибки. Подтверждённые прогоны
переиспользуются; partial baseline не становится знаменателем сравнения молча.
Неполный старый mean-run сохраняется в `.interrupted-N`, новый fit — отдельная попытка;
baseline восстанавливает своё существующее last-состояние. Исходные результаты не перезаписываются.

Smoke: три одноэпоховых NVDA seed7 проверки full mean80, uniform80 и original baseline.
Они не входят в 6300. Никаких Q1 smoke, кэшей и router smoke в `full` нет.

## astra: доставка и предпусковые этапы

Новый архив обязателен: прежний `1c436922c984` не содержит изолированного full-only пути.
SHA256 нового архива приведён в ответе Codex и файле `*.tar.gz.sha256`.
Загрузить архив в `$HOME/fintexts_uploads/` и распаковать host-код:

```bash
cd "$HOME/fintexts_uploads"
ARCHIVE='FinTexTS_scale100_<SHA12>.tar.gz'
EXPECTED='SHA256_ИЗ_ОТВЕТА'
echo "$EXPECTED  $ARCHIVE" | sha256sum -c -
tar -xzf "$ARCHIVE"
PREFIX=${ARCHIVE%.tar.gz}
SCALE_SCOPE=full bash "$PREFIX/code/deploy_scale100_astra.sh" "$PWD/$ARCHIVE" "$EXPECTED"
ENVFILE="$HOME/$PREFIX.env"
source "$ENVFILE"
CTL="$SCALE_HOST_CODE/server_scale100.sh"
bash "$CTL" "$ENVFILE" plan
bash "$CTL" "$ENVFILE" inventory
bash "$CTL" "$ENVFILE" audit
bash "$CTL" "$ENVFILE" smoke
```

Installer проверяет SHA256 и все файлы сборки, наличие постоянного writable mount,
зависимости и реальное выделение памяти CUDA в существующем `kondyurin-fintexts-compare`.
Код размещается в `/workspace/variants/FinTexTS_scale100_<SHA12>` через `docker cp`;
Git в контейнере и изменение его конфигурации не нужны.
Проверять `audit.json` и логи до start; заблокированные источники останавливают очередь.

## Фоновая очередь и возобновление

```bash
bash "$CTL" "$ENVFILE" start
bash "$CTL" "$ENVFILE" status
bash "$CTL" "$ENVFILE" tail
```

После остановки очереди (не при активном процессе):

```bash
bash "$CTL" "$ENVFILE" resume
```

Start/resume повторно проверяют inventory/audit/smoke; завершённые прогоны не переобучаются.
Процесс и файловая блокировка не допускают вторую обучающую очередь.
Завершение: `ALL 6300 MAIN SLOTS VERIFIED`.

## Промежуточный отчёт параллельно с обучением

В отдельной SSH-сессии снова загрузить env и CTL. Этот этап разрешён при работающей очереди:

```bash
source "$HOME/FinTexTS_scale100_<SHA12>.env"
ENVFILE="$HOME/FinTexTS_scale100_<SHA12>.env"
CTL="$SCALE_HOST_CODE/server_scale100.sh"
bash "$CTL" "$ENVFILE" interim
bash "$CTL" "$ENVFILE" view interim
```

Каждый вызов создаёт новый неизменяемый `reports/interim_<nanoseconds>/`, не меняя
`state`, `audit`, `progress`, обучающие файлы или предыдущие отчёты и не захватывая training lock.
Читаются только атомарно опубликованные завершённые записи с проверкой хешей артефактов.
Pending/failed/активные задачи исключаются. Это snapshot на момент чтения ledger.

`coverage.csv` показывает готовность каждой из 21 конфигурации (из 300).
`per_run.csv` содержит MSE/MAE и отпечатки нормализованных ценовых окон/целей/дат.
`common_pairs.csv` и `paired_summary.csv` сравнивают каждую пару моделей **только на общих
(акция, seed)**, показывая покрытие и отдельные seed-средние. Число побед по акциям считается
только там, где готовы все три парных seed. Разные пары могут иметь разное покрытие:
их сырые средние нельзя выдавать за общий рейтинг всех 100 акций. Несовпадающие окна — ошибка.
Выбор по test не производится. Окончательный top-k требует все 15 mean и три seed.

Просмотреть автоматический отчёт по 4500 ценовым mean, как только он готов:

```bash
bash "$CTL" "$ENVFILE" view price15
```

Итоговый отчёт автоматически создаётся после всех 6300 слотов. Повторный запуск анализа
проверяет неизменность существующего завершённого отчёта:

```bash
bash "$CTL" "$ENVFILE" analyze
bash "$CTL" "$ENVFILE" view final
bash "$CTL" "$ENVFILE" archive
docker cp "$SCALE_CTR:$SCALE_OUT/scale100_results_final.tar.gz" "$HOME/fintexts_uploads/"
```

Для нового дополнительного итогового отчёта указать `--report-name final_v2`; исходный отчёт
сохраняется. `view final` по умолчанию относится к первому `reports/final/REPORT.md`.

## Локальная приёмка

План `python run_scale100.py plan --scope full` обязан показать 6300, kinds 4500/1500/300,
smoke_model_fits=3 (поле CLI: `smoke_expert_fits`) и router_fits=0.
Синтетические проверки: `python -m unittest test_scale100_full test_scale100_protocols`
с `PYTHONPATH=.:forecasting_task:tests` (Windows использует `;`).
Проверяются очередь со заглушкой, barrier отчёта, повторный resume/reuse, общий набор пар,
конкурентный read-only отчёт при занятом training lock, сохранение top-k без uniform/baseline,
а также восстановление baseline и старый Q1-протокол. Реальный расчёт — только на astra.
