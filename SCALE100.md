> ??? ??????? ?????? ???????? ????? ?? 6300 ?????? ??. [SCALE100_FULL_ONLY.md](SCALE100_FULL_ONLY.md). ???????????? `--scope full`; ??????? ?????? ?????? ???? ???????? Q1 ? router.

# FinTexTS: mean и router на официальных 100 акциях

Поставка готовится локально. Доступа к astra, её parquet, Docker и результатам
при разработке нет. Инвентаризация реальных данных, аудит reuse, CUDA smoke,
остаток fit, время, место и итоговые метрики появляются только после серверного
выполнения. Ни один серверный этап не заявляется выполненным локально.

## Исходники и изоляция

Ветка `experiment/fintexts-scale100`, отдельный worktree
`C:\project_fin\FinTexTS\worktrees\fintexts-scale100`.
Root основан на `85bfd7c21a3482e66dcc60ae20f336d728475f41`; Q1 и router
перенесены из проверенных df0fdd20a9722935fa73489cb807db9f877c7d86 / 85bfd7c.
`scale100/sources/full` — отдельный полный снимок
`c7e40d790c6480e982af5dc4f35d93188b8a994a`, включая исходные mean-grid,
mean80 extension, uniform runner и анализаторы. Он сохраняет исходный
full-validation протокол. Набор исходных SHA256 — source_versions.json.
Обе версии входят в один архив и используют существующие зависимости.

Новая реализация и адаптации имеют **новый SHA сборки**, передаваемый через
CODE_COMMIT. Старые checkpoint сохраняют свой исходный source SHA.
PACKAGE_BUILD.json связывает новый коммит, все файлы поставки и исходные версии.
DELIVERY_SHA256 хранится в manifest результата. Git внутри контейнера не нужен.
Пользовательские worktree, старые результаты и run_baselines.sh не изменяются.

## Когорта, бюджет и данные

`scale100/official_cohort.json` фиксирует 100 уникальных тикеров,
seeds 7/17/27, пять групп и исходную ревизию
EXAONE-BI/FinTexTS `6a4ce04ac3f2e8a4ae15a5826e6980b50560eb29`.
Официальная статистика с полным набором частот сохранена рядом; при её чтении
API источника до и после запроса подтвердил ту же ревизию.
Это не выбор произвольных 100 файлов из каталога.

| Серия | Конфигурации | Акции × seed | Основных слотов |
| --- | ---: | ---: | ---: |
| Полная | 15 price mean + 5 uniform + исторический baseline | 100 × 3 | 6300 |
| Q1 | 15 price mean + Q1-baseline | 100 × 3 | 4800 |
| Router | constant/price/price_text × A/C | 3 seed | 18 |
| Всего | | | **11118** |

Constant-router смешивает прогнозы экспертов. Обучаемые постоянные веса пяти
текстовых групп, HAN/Huang, MEMTO, Titans, xTime и другие backbone в очередь
не входят. Исключение только для чтения старого normal-only checkpoint,
если он был проверенным источником mean20/[1,5]; он не обучается заново.

Новые результаты:
`/auto/datasets/kondyurin/FinTexTS/runs/fintexts_week_20261129_scale100_v1`.
Полная серия: full/{cell}/{ticker}/seed{seed}/output.
Q1: q1/FiLM/{experts,controls}/{cell}/{ticker}/seed{seed}/output.
Router: router/{A,C}/{constant,price,price_text}/seed{seed}.
Отдельно inventory/audit/manifest, state, logs, smoke и reports.

Инвентаризация требует ровно официальный набор parquet, по одному на тикер;
проверяет ticker/date/дубликаты/OHLC, ровно 384 координаты каждой группы,
число исходных строк, пригодность окон и все validation-периоды. Inf
отклоняется, прежняя обработка NaN/нулевых эмбеддингов сохраняется.
Проверяется неизменность Dataset_Custom по исходному SHA256 и совпадение
окон/целей/дат/scaler у W40 и W80. При лишних или недостающих файлах
инвентаризация останавливается с их списком.

Явный `prepare-missing` использует прежний notebook pipeline: тот же источник,
MiniLM-L6-v2 revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41,
normalize_embeddings=True, batch64, среднее присутствующих категорий.
Он создаёт только недостающие файлы и не заменяет существующие.
Он не запускается автоматически и не устанавливает библиотеки.
Если datasets/sentence_transformers отсутствуют, используйте исходное окружение
подготовки эмбеддингов; не подменяйте его другой моделью.

## Протоколы

FiLM, e_layers2, seq64/label16/pred3, OHLC, пять групп, alpha0.1,
batch32, Adam lr.001, max50/patience10, train-only scaler и прежние
shuffle/generator/drop_last сохраняются. Окна mean10/20/40/60 используют
тот же 64-строчный вход, mean80 получает только прежние 16 дополнительных
реальных прошлых текстовых строк. Дата t, цены и цели сохраняются.

Основная серия: TRAIN 2019–2021, checkpoint/early stopping по всему
validation2022. Точный data_end загрузчика — **2023-12-19 exclusive**;
test определяется его прежними границами, а не новым календарным срезом.

Исторический baseline — усреднение групп с прежним per-dimension skip-NaN,
общая Linear(384→3), старый mask/anchor/blend. Отдельная явная настройка
`full_validation_control` воспроизводит эту архитектуру и выбирает checkpoint
по всему 2022 через тот же train_selected/_run_epoch. Это не uniform и не
price-only. Старый baseline без достаточных свидетельств validation отмечается
partial и получает новый корректно воспроизведённый fit в своём слоте.
Если формат старого baseline не подтверждён, его цифры не используются как
подтверждённый знаменатель. Причина и путь сохраняются в аудите.

Q1: прежний TRAIN; checkpoint экспертов и baseline только по Q1 2022.
Router и scaler его признаков — Q2–Q3; выбор router и fixed — Q4.
Все три target_dates обязаны лежать внутри периода; пересечения границ
подсчитываются. Полный 2022 для router помечается как содержащий обучение.
На стадиях Q1-аудита и cache создаются **только validation-прогнозы**.
Test-cache и test-оценка запрашиваются в анализе после сохранения решений Q4.

Router A: до 200 AdamW updates, patience20, без шага0 в выборе.
C: до1000 updates, patience100, шаг0 участвует. Один update использует
весь Q2–Q3, накапливая градиент по чанкам128 с равным весом акций;
lr.001, L2.001 один раз на update, AdamW weight_decay=0. Эксперты заморожены.
`epochs` существующего CLI означает именно число optimizer updates.
Optimizer/scheduler(None)/RNG/patience восстанавливаются из last.

B не требует fit. Его stopping rule 200/20 со шагом0 симулируется по A;
нельзя просто взять min(step0, best_A), игнорируя раннюю остановку B.
Проверяются A/C общий префикс метрик и отпечатки параметров, AdamW и
генератора на каждом update. Если нужный префикс не подтверждён,
анализ останавливается, не выдаёт B за воспроизведённый.
В A/C различаются budget, patience и допуск шага0.

## Reuse, resume и ограничения

Аудит ищет источники в указанных старых mean-grid/extension/uniform,
film_compare_50ep_v1, mean_saved_analysis_v1, Q1 и budget каталогах.
Пути и их фактическое наличие печатаются и записываются.
Специальный mean20/[1,5] разрешается прежним resolver через записи normal-only
и per_run, а не через предположение о 270 новых output в первой сетке.

Для каждого из 11118 слотов сохраняются reusable/needs_fit/blocked и причина.
Reuse проверяет args, бюджет, протокол, source SHA, artifact hashes,
текущие данные, scaler, окна/цели/даты, инициализацию и порядок батчей.
MSE воспроизводится из eval выбранного checkpoint. Отсутствующие экспортные
CSV можно восстановить без fit только при достаточных сохранённых
fingerprint и неизменных остальных артефактах. Источник не модифицируется.
Частичные исторические свидетельства не повышаются до full.
Старые routers на десяти не переиспользуются; старые Q1-эксперты могут войти
в новый проверенный пул. Кэш связывает cohort/order/checkpoints/inputs,
targets, даты, causal features, masks, group weights и компоненты.

Есть один filesystem lock на output и fail-closed проверка Docker-процессов
на host. Завершённые задачи пропускаются только после проверки хэшей.
Q1/router продолжаются с last. Исходный full runner не поддерживает
mid-epoch resume: его незавершённая попытка сохраняется, `--resume` разрешает
новую попытку того же слота с нуля. Старые файлы не удаляются.
Число 11118 — максимум различных основных слотов при старте с нуля;
прерванные попытки могут потребовать повторного времени.

Smoke: 19 одноэпоховых базовых fits (15 Q1 + Q1-baseline + full W80,
uniform W80 и full-baseline), затем 6 коротких router A/C fits для NVDA seed7.
Это отдельный smoke-каталог, не часть 11118. Проверяются CUDA-аллокация,
реальные данные, полный путь до cache/router и восстановление ошибок.
После smoke печатаются фактический остаток, измеренное время/объём и грубая
экстраполяция. Она не заменяет пилот 50 эпох/100 акций; router ETA уточняется
по реальным полным fit. Жёсткого тайм-аута или нового окружения нет.

## Анализ

Полная серия: top1/2/3 по macro Val и по акции на среднем Val трёх seeds,
фиксированный состав для каждого seed. Основной pool price15 включает все
W60/W80; дополнительно mean20 включает uniform. Сначала смешиваются
полные прогнозы 1/k, затем считается ошибка. Сохраняются ранги, regret,
0–3 совпадений seed-победителей, отрыв от второго места; 0/3 допустимо.
Наблюдаемый test-рейтинг маркируется descriptive и не влияет на выбор.

Router: Q1-baseline, equal, global/ticker top1/2/3 по Q4 отдельно каждого
seed (старое fixed-правило) и дополнительно на среднем Q4 трёх seeds.
Сохраняются A/B/C, бюджеты, веса по датам/акциям/seed и конкретные случаи
улучшения/ухудшения к fixed. Смесь компонент точно восстанавливает прогноз.
Удаление группы делается при **фиксированных** весах, не является полным
пересчётом текста через price_text-router и не называется причинным эффектом.

Val/Test MSE/MAE — per_run/per_ticker/per_seed/per_quarter и группы
original10/additional90/all100 с полным coverage. Главный процент:
100×(1−candidate/control), положительный улучшает; в общей строке отношение
средних MSE. Каждый процент имеет явный знаменатель и split.
Для price mean есть сравнение с uniform того же W.
Кварталы используют только три target_dates внутри квартала; исключения явны.
Persistence вычисляется из тех же inputs последним известным OHLC.
Есть характеристики OHLC/хвостов/текстовой доступности и similarity-proxy,
концентрация ошибок, component knockout, интервалы joint date blocks20/10/40,
2000 draws, seed7, с предварительным усреднением seeds в ticker/date.
Неполные выравнивания не пересекаются молча.

REPORT.md отвечает таблицами: сколько акций выигрывает у baseline для каждого
mean80/lags на val/test, помогает ли свой top-k и даёт ли router добавку к fixed.
Разрезы по 10/90/100, seed и кварталам видны отдельно. Test просматривался;
дополнительные акции относятся к тем же периодам, выводы исследовательские.
Вес не равен полезности группы, похожесть эмбеддингов не доказывает совпадение
новостных событий, причинных выводов о новостях не делается.

## Локальная поставка: PowerShell VS Code

Разработчик создаёт локальный коммит и архив. Ничего не публикуется автоматически.
Архив содержит оба дерева исходников, все launch-скрипты, manifest когорты,
инструкции и контрольные суммы файлов. Датасет, checkpoint и секреты исключены.
Сборщик проверяет распаковку в чистый каталог и живой CLI `plan` на 11118 слотов.

```powershell
Set-Location C:\project_fin\FinTexTS\worktrees\fintexts-scale100
git status --short
$Commit = git rev-parse HEAD
$Label = 'FinTexTS_scale100_' + $Commit.Substring(0,12)
$Package = Join-Path "$PWD\dist" ($Label + '.tar.gz')
# Архив уже собран разработчиком; если его ещё нет:
if (-not (Test-Path -LiteralPath $Package)) {
  & C:\project_fin\FinTexTS\.venv\Scripts\python.exe build_scale100_delivery.py
}
Get-FileHash -Algorithm SHA256 -LiteralPath $Package
Get-Content -LiteralPath ($Package + '.sha256')
$AstraTarget = 'kondyurin@astra' # тот же alias/адрес, что у вашего обычного SSH
$ScpOptions = @() # добавьте ваши обычные scp -P/-i/ProxyJump, если они нужны
scp @ScpOptions $Package ($Package + '.sha256') "${AstraTarget}:~/"
```

Этот scp выполняется на вашем компьютере с теми же адресом и параметрами,
что ваше обычное подключение. Новые SSH-ключи не создаются и не предполагаются.
Альтернативная публикация готовой ветки:

```powershell
git push -u origin experiment/fintexts-scale100
```

Опциональный Git-путь на astra, только если GitHub доступен:

```bash
(
  set -euo pipefail
  REPO=${FINTEXTS_REPO:?set actual existing host checkout path}
  git -C "$REPO" fetch origin experiment/fintexts-scale100
  SHA=$(git -C "$REPO" rev-parse FETCH_HEAD)
  echo "Fetched build SHA: $SHA; compare with the local delivery commit before use"
  git -C "$REPO" worktree add --detach "$HOME/fintexts_deliveries/git_$SHA" "$SHA"
)
```

Основной путь ниже не требует GitHub или .git на astra.

## Astra: развёртывание, затем inventory/audit

В начале блока задайте **два фактических значения из локального build**.
Скрипт обнаруживает Mounts через docker inspect, требует writable persistent
mount для /auto/datasets/results, проверяет зависимости, PYTHONPATH и реальную
CUDA-аллокацию. Код копируется через docker cp в отдельный каталог
/workspace/variants/FinTexTS_scale100_{SHA12}; существующий mount не предполагается.
Он не меняет образ, PyTorch, Docker-конфигурацию или права Git.

```bash
(
  set -euo pipefail
  PACKAGE="$HOME/FinTexTS_scale100_REPLACE_SHA12.tar.gz"
  EXPECTED=REPLACE_WITH_EXACT_SHA256_FROM_LOCAL_BUILD
  printf '%s  %s\n' "$EXPECTED" "$PACKAGE" | sha256sum -c -
  BOOT=$(mktemp -d "$HOME/fintexts_scale100_bootstrap_XXXXXX")
  tar -xzf "$PACKAGE" -C "$BOOT" --no-same-owner
  PREFIX=$(basename "$PACKAGE" .tar.gz)
  bash "$BOOT/$PREFIX/code/deploy_scale100_astra.sh" "$PACKAGE" "$EXPECTED"
)
```

Используйте напечатанный ENVFILE. Он содержит только пути/SHA, не секреты.
Следующие блоки выполняются в терминале astra; одну переменную ENV задайте
фактическим путём, напечатанным DEPLOY_OK.

```bash
ENV="$HOME/FinTexTS_scale100_REPLACE_SHA12.env"
source "$ENV"
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" inventory
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" audit
```

Ожидается INVENTORY для всех 100 и AUDIT reusable/needs_fit/blocked total=11118.
При проблеме STOP печатает последние строки и точный путь лога. При отсутствии
файлов сначала изучите missing/extra в inventory.json; при необходимости отдельно:

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" prepare-missing
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" inventory
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" audit
```

## Astra: smoke, основной запуск и resume

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" smoke
```

Успех: `SMOKE_OK full_W80 uniform original_baseline Q1_15_experts Q1_baseline cache A_C_routers CUDA`,
затем ESTIMATE с остатком и объёмом. При ошибке пришлите напечатанный smoke log,
а для конкретного fit — соответствующий smoke/logs/*.log. Не запускайте очередь
до успешного smoke.

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" start
```

Используется `docker exec -d` существующего контейнера: процесс не зависит
от SSH. START/OK, done/reused/failed/pending, текущая задача, время и ETA
записываются на /auto/datasets. До старта проверяется docker top с PID;
ошибка проверки не разрешает запуск второй очереди. Никаких процессов
скрипт не останавливает. При перезапуске контейнера процесс нужно продолжить:

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" resume
```

Завершённые checkpoint/cache/отчёты сверяются перед skip. При прерванном
анализе сохраните его каталог и задайте новое имя:

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" resume --report-name review2
```

## Astra: статус, анализ без обучения и архив

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" status
docker top "$SCALE_CTR" -eo pid,args
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" tail
```

Ctrl+C у tail не останавливает очередь. Компактная команда для сообщения
разработчику — строка `server_scale100.sh "$ENV" status` выше.

```bash
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" analyze --report-name review2
bash "$SCALE_HOST_CODE/server_scale100.sh" "$ENV" archive --report-name review2
docker cp "$SCALE_CTR:$SCALE_OUT/scale100_results_review2.tar.gz" "$HOME/scale100_results_review2.tar.gz"
docker cp "$SCALE_CTR:$SCALE_OUT/scale100_results_review2.tar.gz.sha256" "$HOME/scale100_results_review2.tar.gz.sha256"
```

Анализ не обучает модели; test-прогнозы могут восстанавливаться из уже
выбранных checkpoint. Итоговый архив содержит отчёт/CSV/графики/диагностику,
логи, аудит и manifest, без всех обученных checkpoint и исходного датасета.
Архив никогда не заменяется; для другой версии используйте другое имя.
Копирование результата на ваш компьютер, PowerShell с теми же SSH-настройками:

```powershell
scp @ScpOptions "${AstraTarget}:~/scale100_results_review2.tar.gz" .
scp @ScpOptions "${AstraTarget}:~/scale100_results_review2.tar.gz.sha256" .
Get-FileHash -Algorithm SHA256 .\scale100_results_review2.tar.gz
```

## Локальная приёмка

```powershell
Set-Location C:\project_fin\FinTexTS\worktrees\fintexts-scale100
$env:PYTHONPATH="$PWD;$PWD\forecasting_task;$PWD\tests"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& C:\project_fin\FinTexTS\.venv\Scripts\python.exe -m unittest -v test_scale100 test_scale100_protocols test_mean_router test_router_budget
git diff --check
& 'C:\Program Files\Git\bin\bash.exe' -n run_scale100.sh
& 'C:\Program Files\Git\bin\bash.exe' -n deploy_scale100_astra.sh
& 'C:\Program Files\Git\bin\bash.exe' -n server_scale100.sh
```

Отдельный сохранённый full source проверяется его прежними тестами
test_mean_uniform/test_mean_lag_grid/test_mean_lag_extension с рабочей
директорией scale100/sources/full и PYTHONPATH на это дерево и его tests.
Синтетические проверки, распаковка и CLI не подтверждают реальные серверные
данные, наличие всех checkpoint, доступность GPU или результаты обучения.
