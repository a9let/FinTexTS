# FiLM10: baseline shuffle и news-to-price attention

Это отдельное исследование **FiLM × прежние 10 акций**. Оно не запускает scale100, Q1,
router, кэши экспертов, другие ценовые архитектуры или mean-истории.
Основная передача — обычный **git push → git fetch origin → detached worktree**.
Архивы служат только запасным способом доставки без GitHub.

## Ветки и масштаб

| Ветка | Разрешённая основная очередь | Fits |
| --- | --- | ---: |
| experiment/film10-baseline-shuffle | original_baseline, одна общая Linear(384,3) | 30 |
| experiment/film10-news-price-gate | пять голов H(E), веса из news-to-price attention | 270 |
| experiment/film10-news-price-head | пять голов H(Z), фиксированные коэффициенты 0.2 | 270 |
| Всего | 19 конфигураций × 10 акций × 3 seed | **570** |

Обе attention-ветки создаются непосредственно от общего baseline-коммита.
Общий модуль `forecasting_task/models/NewsPriceAttention.py` и общий протокол `film10/*.py`
находятся в этом коммите и наследуются без копирования training loop. Роль очереди явно
зафиксирована в `film10/variant.json`; чужой режим `fit` в ветке отклоняется.
`build_film10_delivery.py` автоматически сравнивает контрольные суммы общих файлов трёх веток.

Когорта строго фиксирована:
**AAPL ABBV ABT ACN ADBE ADI AMAT AMD AMGN AMZN**, seed **7,17,27**.
В manifest всегда `model_type=FiLM`. Дополнительные parquet в DATA разрешены и не входят в очередь.
`FINTEXTS_COHORT_FILE` наследуемого окружения выводится при preflight, затем только для своей
очереди заменяется на `film10/cohort.json`. Manifest и проверки запрещают замену десятки на 100 акций.

Grid: W=10,20,40; d_qk=4,16,32; d_value=384; один head.
Заранее фиксированная основная точка: **W20/d16**. Smoke — AAPL/seed7, по одному одноэпоховому
прогону baseline/gate/head, отдельно от 570. Никаких NVDA checks в этой серии.

## Математика и отличия от статьи

Переносится компонент `S_N2P = CrossAtt(N,P,P)` из раздела 3.4.1
[Liao et al., Generalized Stock Price Prediction for Multiple Stocks Combined with News Fusion](https://arxiv.org/html/2603.19286v1#S3.SS4.SSS1).
Это адаптация одного направления fusion к пяти MiniLM-сводкам и FiLM,
не воспроизведение полной модели статьи с LLM/GCN/другими направлениями.

E — пять векторов **последней строки** входа `[B,5,384]`. Если в этой строке текст отсутствует,
более ранний текст не подставляется. FiLM получает прежние 64 OHLC строки, P — только их suffix W.
`age[j]=(W-1-j)/(W-1)`, от 1 у самой старой строки до 0 у последней. Возраст измерен в строках.

```
Q = E @ U,                  U: 384 -> d, bias=False
K = concat(P,age) @ R,       R:   5 -> d, bias=False
V = P @ Vproj,          Vproj:   4 -> 384, bias=False
A_price = softmax(Q @ K.T / sqrt(d), dim=price_rows)
Z = A_price @ V
present = float32_L1(E) >= 1e-6
```

Gate: `w=softmax(Linear(384,1,bias=False)(Z), dim=groups)`;
`C[g,h]=0.1*w[g]*present[g]*H_g(E[g])[h]`.
Вес умножает **всю** Linear, включая bias, после головы.

Head: `C[g,h]=0.1*0.2*present[g]*H_g(Z[g])[h]`.
Деление на пять применяется ровно один раз; обучаемого readout здесь нет.

Оба: `prediction=0.9*FiLM + 0.1*last_OHLC + sum_g C[g]`.
Поправка горизонта общая для четырёх OHLC. Маски применяются после голов;
веса групп не перенормируются по присутствующим. При всех пропусках якорь остаётся.

Baseline переиспользует `BaselineDataset` и `MatchedBaseline`: покоординатный skipna-mean
по группам **до** zero-fill, одна Linear(384,3), маска итогового исходного вектора.
При полностью пустом baseline-векторе маскируется вся текстовая ветвь вместе с якорем:
результат `0.9*FiLM`. Нули и NaN имеют разные исторические семантики.

```mermaid
flowchart LR
    X["64 normalized OHLC rows"] --> F["FiLM, unchanged"]
    X --> P["last W rows: OHLC + age"]
    E["last date: 5 MiniLM vectors"] --> Q["shared Q: 384 to d"]
    P --> K["shared K: 5 to d"]
    X --> V["last W OHLC, shared V: 4 to 384"]
    Q --> A["softmax QK transpose / sqrt d"]
    K --> A
    A --> Z["Z = A_price V: 5 x 384"]
    V --> Z
    Z --> G["gate: shared zero-initialized readout, softmax groups"]
    E --> HE["gate: five Linear heads H(E)"]
    G --> C["masked signed group contributions"]
    HE --> C
    Z --> HZ["head: five Linear heads H(Z), coefficient 0.2"]
    HZ --> C
    F --> Y["0.9 FiLM + 0.1 last OHLC + sum contributions"]
    C --> Y
```

Attention dropout=0; без новых MLP, LayerNorm, residual или Transformer blocks.
Каждая голова `Linear(384,3,bias=True)`. Alpha фиксирована, G/alpha_logit отсутствуют.

| d | Head text parameters | Gate text parameters |
| ---: | ---: | ---: |
| 4 | 8867 | 9251 |
| 16 | 13535 | 13919 |
| 32 | 19759 | 20143 |

Baseline: 1155 текстовых параметров. Buffer alpha не входит в parameter count.
Ранг совместимости <=min(d,5): d16 и d32 имеют один максимальный ранг5;
разница проверяет параметризацию/оптимизацию. Малое d само по себе не доказывает отсутствие переобучения.

## Аудит и воспроизводимость

Основа: `951b87dad96848b73ed93b3e40ae46c22f924a90`; оригинал baseline:
`db35a2dde547422b63a53c47a34a607a88ae18e3`; mean/uniform:
`c7e40d790c6480e982af5dc4f35d93188b8a994a`.
`film10/source_audit.json` фиксирует SHA и 21 неизменённый файл runner, FiLM,
финансовых layers, dataset и evidence. Исходные файлы не редактировались.
Указанные недельные PDF/XLSX/journal не найдены под своими именами в локальных Downloads;
реализация опирается на полный актуальный prompt и проверенные исходники.

TRAIN: до 2022-01-01. Validation: 2022. Test: 2023 до исходного exclusive конца 2023-12-19.
Сохранены border formulas и seq_len-overlap исходного Dataset_Custom, train-only StandardScaler.
OHLC: open,high,low,close. Цели — последние три строки seq_price_y, после конца входа.
Ни d, ни W не меняют исходные ценовые окна/цели/выборку.

Общий entry point переиспользует `run.FiLM`, `_prepare_batch`, `_run_epoch`,
`_configure_gate_sampling`; старый `run.main/parse_args` не вызывается.
Baseline выбирается явно и не подменяется групповой архитектурой из-за sampling-флага.

FiLM создаётся первым. Затем пять голов и V одинаковой формы, затем переменные Q/K.
Readout gate создаётся после них в fork_rng и обнуляется. Поэтому FiLM/головы/V совпадают
между W,d и условиями, Q/K совпадают внутри одного d. Нулевой readout сначала даёт w=0.2;
его первый шаг обучения открывает градиентный путь к Q/K/V. Это проверено тестом.

Один отдельный `torch.Generator().manual_seed(seed)` задаётся перед TRAIN и не сбрасывается
между эпохами. TRAIN: shuffle=True, drop_last=True, workers=1. Eval: shuffle=False,
drop_last=False, workers=1. Хранятся начальное состояние Generator, его SHA256 и фактический
хэш индексов каждого batch/эпохи. Размер текстового модуля не меняет эти последовательности.

Все серии: seq64/label16/pred3, batch32, Adam lr0.001/weight_decay0, **без scheduler**,
50 эпох/patience10, fixed alpha0.1, blend. Validation и диагностический test считаются
каждую эпоху, как в существующей 50-эпоховой серии. Выбор checkpoint/early stopping — только validation.

Last сохраняется атомарно после всех eval эпохи с optimizer, scheduler=None, Python/NumPy/
torch CPU/CUDA RNG, Generator, epoch, patience и выбранным best-снимком. Это позволяет восстановить
согласованный best даже после прерывания между файлами last и best. При конфликте данных,
конфига, истории или вычислительного кода старые outputs сохраняются, автоматического старта с нуля нет.
Одновременная работа одной task/серии/GPU очереди защищена locks.

Совместимость code revisions определяется совпадением scientific config, данных и нормализованных
хэшей вычислительных файлов (CRLF/LF эквивалентны). Исправление только анализатора/документации
может быть совместимым; исходный SHA run сохраняется. Manifest хранит первый SHA и отдельный
каталог code_revisions. Неподтверждённый старый global shuffle не считается новым baseline.

## Локальная работа и публикация

Все изменения изолированы в трёх worktree. Посторонние изменения и run_baselines.sh не включены.
После локальных тестов подготовлены коммиты. **Codex не выполняет git push и не запускает серверные обучения.**
Точные полные SHA и уже подставленные команды — в `dist/film10_*/RELEASE_COMMANDS.md`.

PowerShell:

```powershell
git -C C:\project_fin\FinTexTS\worktrees\film10-baseline-shuffle push -u origin experiment/film10-baseline-shuffle
git -C C:\project_fin\FinTexTS\worktrees\film10-news-price-gate push -u origin experiment/film10-news-price-gate
git -C C:\project_fin\FinTexTS\worktrees\film10-news-price-head push -u origin experiment/film10-news-price-head
```

## astra: обычный Git-сценарий

Перейдите в существующий checkout на astra, где раньше выполняли `git fetch origin`.
Не переключайте его ветку и не очищайте пользовательские изменения.
Подставленные B/G/H находятся в RELEASE_COMMANDS.md; здесь обозначения полных SHA.

```bash
git fetch origin
B='BASELINE_FULL_SHA'
G='GATE_FULL_SHA'
H='HEAD_FULL_SHA'
BASE="$HOME/fintexts_variants/FiLM10_baseline_${B:0:12}"
if [[ ! -e "$BASE" ]]; then git worktree add --detach "$BASE" "$B"; fi
bash "$BASE/deploy_film10_astra.sh" "$B" "$G" "$H"
BENV="$HOME/FiLM10_baseline_${B:0:12}.env"
GENV="$HOME/FiLM10_gate_${G:0:12}.env"
HENV="$HOME/FiLM10_head_${H:0:12}.env"
SUITE="$BASE/film10_suite_astra.sh"
```

Deploy создаёт три pinned detached worktree, проверяет существующий контейнер
`kondyurin-fintexts-compare`, `/opt/venv/bin/python`, DATA и persistent writable mount RESULTS.
Предусмотрен `docker cp`: host-пути не считаются автоматически доступными в контейнере.
Код — `/workspace/variants/FiLM10_{series}_{SHA12}`; CODE_COMMIT передаётся явно,
Git внутри контейнера не требуется. Проверяются совпадающие shared-source checksums.
Существующий каталог кода с другой revision не перезаписывается.

DATA: `/auto/datasets/kondyurin/FinTexTS/minilm_reproduction_v1/fintexts`.
RESULTS: `/auto/datasets/kondyurin/FinTexTS/runs/film10_news_price_attention_v1`.

Deploy печатает `nvidia-smi`, mount и свободное место. Выберите **свой свободный physical GPU**
по реальному состоянию: на astra ранее были две GTX1080 по8GB, это не гарантия нынешней доступности.
По умолчанию одна последовательная task на выбранный GPU; чужие процессы не останавливаются.
OMP_NUM_THREADS=2/MKL_NUM_THREADS=2. CUDA_VISIBLE_DEVICES ограничивает видимость выбранным GPU;
внутри своего процесса модель использует cuda:0.

```bash
GPU=0
bash "$SUITE" check "$BENV" "$GENV" "$HENV" "$GPU"
```

`check` = три plan/preflight/audit + три отдельных одноэпоховых AAPL smoke.
Preflight выводит версии/import paths, проверяет CUDA реальным выделением памяти,
десятку parquet, исходную схему, NaN/Inf, даты/окна/цели, scaler и согласование baseline/attention.
Plan показывает 30/270/270, точную когорту и сетку, smoke отдельно. До реального audit reuse неизвестен.
Ошибка останавливает suite с последними строками конкретного лога.

Только после успешных проверок:

```bash
bash "$SUITE" start "$BENV" "$GENV" "$HENV" "$GPU"
bash "$SUITE" tail "$BENV" "$GENV" "$HENV" "$GPU"
```

Start запускает host-nohup orchestrator, последовательно baseline30, gate270, head270,
затем объединённый анализ. Выводятся PID и log. Закрытие SSH не прерывает suite.
`Ctrl+C` при tail закрывает просмотр лога. Общая GPU lease исключает второй такой же suite.
ETA и ожидаемый размер диска до первых реальных завершений неизвестны;
далее используются наблюдаемые wall time и размер outputs, а не выдуманная скорость GTX1080.

В новой SSH-сессии восстановите B/G/H, BENV/GENV/HENV/SUITE/GPU из RELEASE_COMMANDS.md.
Статус и read-only анализ во время обучения:

```bash
source "$BENV"
CTL="$FILM10_HOST_CODE/server_film10.sh"
bash "$CTL" "$BENV" status "$GPU"
bash "$SUITE" analyze "$BENV" "$GENV" "$HENV" "$GPU"
```

Анализ читает только опубликованные completed.json, проверяет checksums, не блокирует training,
не меняет исходные результаты и создаёт новый `reports/analysis_<nanoseconds>` каждый раз.
Для продолжения **остановленного** suite:

```bash
bash "$SUITE" resume "$BENV" "$GENV" "$HENV" "$GPU"
```

Успешные задачи пропускаются после проверки; незавершённые восстанавливаются из last;
некорректные outputs блокируют продолжение. Перенос/очистка прежних результатов не производится.

Для независимых очередей доступны те же действия через server_film10.sh и свой ENV.
При выделении разных GPU можно запускать серии раздельно, но на одном GPU штатно одна task.

## Сохранение и анализ

Структура `RESULTS/{baseline,gate,head}/full/{original_baseline,W10_d4,...}/{ticker}/seed{seed}/output`.
Smoke — параллельная `smoke/`, synthetic тесты — `synthetic/` и не считаются основными.
`train.log` рядом с output; логи очереди — RESULTS/logs и host `~/film10_suite_logs`.

В каждом output: args.yaml, history.jsonl, best_checkpoint.pt, last_checkpoint.pt, summary.json,
validation_io.pt/test_io.pt, validation_attention.npz/test_attention.npz,
validation_group_diagnostics.csv, query_sensitivity.csv, atomic completed.json с хэшами артефактов.
Checkpoints включают конфиг для восстановления; только best и last, без dump каждой эпохи.
Время train/val/test хранится отдельно, optimizer_steps сохраняется явно.

IO — нормализованные inputs/outputs/ground_truths, sample indices и даты целей.
NPZ — A_price по ценовым строкам с датами/age, отдельные веса групп w,
маски, головы и подписанные компоненты: price, anchor, joint, пять групп.
Сумма компонент численно восстанавливает полный OHLC-прогноз. Individual price-attention
веса не называются аддитивным разложением результата обученных линейных голов.
Query sensitivity циклически переставляет только Query между validation-примерами при фиксированной цене;
в gate исходный E для головы сохраняется. Это искусственная чувствительность, не причинный эффект.

Выбор: для акции и каждого режима берётся минимум **среднего неокруглённого Val MSE трёх seed**
среди девяти W/d. Затем отдельно выбирается лучший новый mode/W/d среди18. Кандидат фиксирован
для трёх seed акции; seed-specific checkpoints уже выбраны по собственному validation.
Отдельно — одна общая конфигурация по равновесному среднему десяти акций/трёх seed.
При равенстве: d, затем W, затем имя режима. Неполная таблица не имеет окончательного победителя.
Число индивидуальных seed-побед 0..3, rank, margin и regret — диагностики, не правило голосования.
Baseline показывается рядом и может оказаться лучше выбранной attention-модели.

Test относится к тому же best-val checkpoint. Сначала метрики отдельных seed, затем среднее/sample SD;
предсказания разных seed не усредняются в один ensemble. Проценты общей таблицы — отношение средних,
а не среднее индивидуальных процентов. Нулевой знаменатель — NA. Победы — меньшая средняя по seed MSE.
Исторический baseline около0.02430347 val /0.0153280738 test MSE /0.08716069 test MAE — лишь ориентир
с частичной validation provenance. Основной знаменатель — фактически повторённый baseline нового shuffle.

Отчёт содержит coverage/remaining tasks, полный per-run ranking, seed means и sample SD,
выборы по акциям/режимам/global, seed stability/checkpoint paths, парные эффекты и число побед,
траектории с числом оставшихся runs на каждой эпохе и validation heatmaps W/d.
Поздние средние кривых могут относиться к другому составу моделей; по ним нельзя автоматически
объявлять переобучение. Подбор не использует просмотренный test минимум.

Старые last-text uniform/price-only читаются без изменения и помечаются matched/unmatched/missing.
Если нет подтверждения shuffle/scaler/окон/исходников, относительный выигрыш не вычисляется.
Mean-истории — другое условие и не подменяют last-text контроль.
Опциональный строго сопоставимый повтор двух last-controls — **ещё60 fits**, только явным флагом:

```bash
bash "$CTL" "$BENV" queue "$GPU" --include-controls
```

Он переиспользует30 baseline и добавляет uniform_last/price_only_last в `baseline/control/`.
Эти результаты входят в дополнительные парные сравнения анализатора и не увеличивают счётчик570.

## Запасной перенос архивами без доступа astra к GitHub

`build_film10_delivery.py` после локальных clean commits создаёт три source-only tar.gz,
SHA256 sidecars, film10_delivery.json и RELEASE_COMMANDS.md. Каждый архив содержит собственный
FILM10_BUILD.json с полным SHA и хэшами всех source-файлов; данные/модели/секреты исключены.
Проверены распаковка без .git, планы и imports. Используйте обычный SSH-адрес:
в PowerShell `$Server='kondyurin@astra'` (замените на свой login/host либо SSH alias и нужный порт).

```powershell
$Server='kondyurin@astra'
$Delivery='C:\project_fin\FinTexTS\worktrees\film10-baseline-shuffle\dist\CURRENT_DELIVERY_FOLDER'
# Use the exact folder containing your final film10_delivery.json, not all dist folders.
ssh $Server 'mkdir -p ~/film10_uploads'
Get-ChildItem -LiteralPath $Delivery -File | Where-Object { $_.Name -match '\.tar\.gz(\.sha256)?$' } | ForEach-Object { scp $_.FullName "${Server}:~/film10_uploads/" }
```

На astra проверьте каждый SHA256 по film10_delivery.json/переданному ответу до распаковки.
Для каждого из baseline/gate/head (значения NAME/SHA берутся из release manifest):

```bash
cd ~/film10_uploads
NAME='FiLM10_SERIES_SHA12'
SHA='FULL_SHA_FROM_RELEASE'
EXPECTED='ARCHIVE_SHA256_FROM_RELEASE'
printf '%s  %s\n' "$EXPECTED" "$NAME.tar.gz" | sha256sum -c -
mkdir -p "$HOME/film10_archive_code"
tar -xzf "$NAME.tar.gz" -C "$HOME/film10_archive_code"
HOST_CODE="$HOME/film10_archive_code/$NAME"
CODE="/workspace/variants/$NAME"
CTR=kondyurin-fintexts-compare
# Fresh CODE only. Preserve an existing directory and verify its build before reusing.
docker exec "$CTR" test ! -e "$CODE"
docker exec "$CTR" mkdir -p "$CODE"
docker cp "$HOST_CODE/." "$CTR:$CODE"
printf 'export FILM10_CTR=%q FILM10_CODE=%q FILM10_HOST_CODE=%q CODE_COMMIT=%q FILM10_RESULTS=%q FILM10_DATA=%q FILM10_SERIES=%q FILM10_PACKAGE_SHA256=%q\n' \
  "$CTR" "$CODE" "$HOST_CODE" "$SHA" \
  /auto/datasets/kondyurin/FinTexTS/runs/film10_news_price_attention_v1 \
  /auto/datasets/kondyurin/FinTexTS/minilm_reproduction_v1/fintexts 'SERIES' "$EXPECTED" > "$HOME/$NAME.env"
```

После трёх установок используйте те же suite check/start/resume/analyze с их ENV.
Проверьте persistent mount по `docker inspect` как в основном сценарии; окружения и данные не переустанавливаются.

## Локальная приёмка

```powershell
cd C:\project_fin\FinTexTS\worktrees\film10-baseline-shuffle
$env:PYTHONPATH="$PWD;$PWD\forecasting_task;$PWD\tests"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& C:\project_fin\FinTexTS\.venv\Scripts\python.exe -m unittest test_film10_math test_film10_integration test_film10_analysis
& C:\project_fin\FinTexTS\.venv\Scripts\python.exe run_film10.py plan --all
```

Тесты содержат synthetic parquet с датами/OHLC/NaN/пустыми группами и проходят настоящий loader.
Проверены все девять W/d, исходный TextModel из db35a2d, bias/masks/градиенты/causality,
FiLM forward/backward, инициализация/RNG, exact resume, очередь570 со заглушкой, selection и partial-report.
Реальные server preflight, CUDA smoke и570 обучений локально не выполняются; blocker — отсутствие
astra/GPU/реальных parquet, исполнимые команды приведены выше.
