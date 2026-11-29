# Mean: обучаемые постоянные веса против uniform и price

База: experiment/context-price-mean-uniform-grid,
`c7e40d790c6480e982af5dc4f35d93188b8a994a`.
Worktree: `worktrees/context-price-mean-constant-grid`, вне `.venv`.
Исходный worktree с пользовательскими изменениями сохраняется.

## Прежние эксперименты

Это продолжение существующей идеи обучаемых весов групп.

| Ветка / SHA | Текст | Головы и веса | Alpha | Пригодность для mean-сетки |
| --- | --- | --- | --- | --- |
| group-weights / 31e4b6981f94a00fe96e57c5993330f8d407ae24 | Только последняя дата | Softmax(G) смешивает эмбеддинги перед общей Linear/MLP | Фиксированный text_weight | Другие головы и временная агрегация |
| group-mlp-fusion / ee39a3b3c22d4393ae1b501ee6dcac9644a56bc1 | Только последняя дата | Независимые Linear при одном слое или MLP с ReLU; Softmax(G) после голов | Обучаемая sigmoid(alpha_logit) | Другие входы и alpha |
| group-linear-init / 86b563e32923bec32cdbca5205a0a80b1f60cfc2 | Только последняя дата | Независимые головы, заданный старт Softmax(G) | Обучаемая | Другие входы и alpha |
| group-linear-no-weights / 76e33d646678711cd76abd450df544f93e1021e6 | Только последняя дата | Пять Linear, фиксированные 0.2 | Обучаемая | Другие входы и alpha |
| mean-uniform-grid / c7e40d7 | Masked mean10/20/40/60/80 | Пять Linear, фиксированные 0.2 | Фиксированная 0.1 | Сохранённый uniform-контроль |

Локально совместимых обученных constant mean-артефактов не найдено;
серверные каталоги локально не проверялись. План — максимум 150 новых fit.
Старые last-эксперименты не засчитываются как matched mean-контроли.
Совместимые завершённые задачи этой очереди пропускаются после проверки.
Для другого известного каталога constant доступен явный `--reuse-root PATH`:
проверяются исходные checkpoint/args/history/окна/инициализация/порядок
батчей/метрики и digest. Сохраняется ссылка `reused_constant.json` без
изменения источника. В логе видны REUSE и фактическое new_fits.

## Модель

```math
z_g=\frac{\sum_i m_{g,i}e_{g,i}}{\max(1,\sum_i m_{g,i})},\quad
p_g=1[\sum_i m_{g,i}>0],\quad a_g=\operatorname{softmax}(b)_g,
```

```math
\hat y_{h,c}=0.9\,\mathrm{FiLM}_{h,c}+0.1\,\mathrm{OHLC}_{t,c}
  +0.1\sum_g a_g p_g\,\mathrm{Linear}_g(z_g)_h.
```

У каждой акции/seed своя модель, пять независимых Linear(384,3) с bias
и один обучаемый вектор b длины 5. Старт b=0, a=0.2.
Веса постоянны по датам, горизонтам и OHLC. При пропусках коэффициенты
не перенормируются. Маски применяются после голов, включая bias.

```mermaid
flowchart LR
  P[64 строки нормализованных OHLC] --> F[FiLM]
  T[Последние W текстовых строк каждой группы] --> M[Прежний masked mean]
  M --> H[Пять Linear 384→3 с bias]
  H --> X[Маска группы после Linear]
  B[Пять обучаемых logits b, старт 0] --> S[Softmax по группам]
  S --> D[Взвешенная сумма поправок]
  X --> D
  F --> O[0.9 FiLM + 0.1 last OHLC + 0.1 delta]
  D --> O
  P --> O
```

В CLI: `--text_family mean_price_grid --group_weight_condition learnable_constant`.
Поведение прежних uniform/price_only и их state_dict сохранено.
Новый режим заменяет gate после прежних инициализаций; RNG, FiLM и головы
совпадают. В optimizer/checkpoint нет неиспользуемой матрицы price gate:
его единственный параметр `core.gate.b`. Ценовые значения не поступают
в constant gate; совместимый `price_gate_lags=[1,5]` — неиспользуемый
placeholder с `price_gate_lags_role=unused_constant_compatibility`.
Разные лаги не создают новые constant fit.

## Протокол, аудит и очередь

Полный validation-2022 используется для best/early stopping.
TRAIN/test, train-only scaler, Dataset_Custom, маски, seq64/label16/pred3,
OHLC, batch32, Adam .001, max50, patience10, FiLM e_layers2,
shuffle/generator/drop_last сохранены. Q1-router не используется.
Mean80 сохраняет прежние дополнительные реальные строки текстовой
истории; ценовой вход и прогнозные даты не сдвигаются.

Окна 10/20/40/60/80 × AAPL,ABBV,ABT,ACN,ADBE,ADI,AMAT,AMD,AMGN,AMZN
× seeds 7/17/27: 150 основных задач, перед ними пять одноэпоховых NVDA checks.
Одна последовательная очередь, filesystem lock, manifest, полный SHA,
hash данных/артефактов, START/OK, completed=N/150, new_fits и ETA.

До обучения проверяются 150 сохранённых uniform и 450 price.
mean20/[1,5] разрешается прежним resolver через normal-only xTime
и/или исторический per_run, с проверкой согласованности источников.
Даты, все цели, исходные массивы/маски, scaler, бюджет, best checkpoint,
общая инициализация и порядок батчей проверяются по реальным артефактам.
Fresh uniform, constant и price стартуют с точно одинаковыми прогнозами;
обученные price-веса для проверки инициализации не используются.
Статусы full/partial/mismatch содержат причины. При неподтверждённом
контроле очередь останавливается до обучения, скрытого переобучения нет.

Output: `/auto/datasets/kondyurin/FinTexTS/runs/context_price_mean_constant_grid_10_v1`.
Каталоги checks/full/diagnostics/logs/audits отделены от старых результатов.
Незавершённые attempts сохраняются; `--archive-incomplete` явно разрешает
архивирование старого canonical каталога и новую попытку с нуля.
Исходный runner не предоставляет mid-epoch resume. Файлы не удаляются.
Manifest фиксирует settings, SHA, data/control/reuse roots и digest аудита.

Сохраняются best checkpoint,args,summary,history, validation/test inputs,
predictions,targets,input_end_dates и все три target_dates; b и softmax(b)
по эпохам, initial/best/final коэффициенты и подписанные вклады с bias/mask.
Validation-диагностика выбранного best содержит constant_logit,
веса, головы и разложение FiLM/anchor/пять групп.

## Анализ

25 ячеек: 5 uniform + 5 constant + 15 price. При каждом W:
constant против uniform; три price против constant; price против uniform.
Отдельно все парные изменения W внутри constant. Val MSE/MAE,
Test MSE/MAE, все акции/seed, равный вес акций и seed, sample std
между seed-средними. Δ%=100×(candidate/control−1), минус улучшает.
Процент считается по отношению средних ошибок. Практическая ничья:
|ΔMSE|≤1e-6+1e-4×|MSE_control|. Выбор только по validation.

CSV содержат победы/поражения/ничьи, знаки val/test и устойчивость по seed.
Квартальные окна включаются только со всеми тремя target_dates внутри
квартала. Пограничные исключения явно подсчитываются. Парные интервалы:
сначала среднее seed внутри ticker/date, затем совместные date-блоки
по акциям: 20 основной, 10/40 чувствительность, 2000 resamples, seed7.
Неполные календарные выравнивания получают partial, без молчаливого пересечения.

constant_weights.csv показывает initial/best/final b и a для каждой акции/seed;
constant_weight_spread.csv и график — разброс лучших весов.
price_by_date.csv содержит реальные validation-веса, головы и подписанные
вклады alpha*a_g*d_g,h. Если исходная диагностика отсутствует, есть
отдельный **opt-in** `export-price`: CPU, eval/no_grad, только validation,
новый `price_exports/{report-name}`. Исходные checkpoint не меняются.
Экспорт не исправляет недостающую историческую provenance, не переводит
partial в full и не запускается автоматически. Для отсутствующих исходных
артефактов строгий аудит остаётся блокирующим.

Вес группы не равен её полезности и не указывает направление прогноза.
Для линейного price gate:
`log(a_g/a_k)=(b_g-b_k)+(A_g-A_k)*x`.
Признаки x — разности нормализованных OHLC, не процентные доходности.
Причинных выводов о новостях не делаем. Test уже просматривался;
выводы и интервалы исследовательские и условны на текущих моделях.

Русский REPORT.md, таблицы CSV, графики, materialized windows и ZIP
сохраняются в `diagnostics/{report-name}`. Повторный отчёт требует нового
имени; старые отчёты не перезаписываются. RMSE и редкие ценовые окна
не добавляются.


## Публикация из VS Code PowerShell

```powershell
Set-Location C:\project_fin\FinTexTS\worktrees\context-price-mean-constant-grid
git diff --check
git add forecasting_task/models/GroupGateExperiment.py forecasting_task/run.py forecasting_task/gate_diagnostics.py mean_lag_grid_audit.py mean_constant_audit.py mean_constant_artifacts.py mean_constant_tables.py run_mean_uniform_grid.py run_mean_constant_grid.py run_context_price_mean_constant_grid.sh analyze_mean_constant_grid.py tests/test_mean_constant.py MEAN_CONSTANT.md README.md
git diff --cached --stat
git commit -m "Add learned constant group weights and matched mean grid analysis"
git push -u origin experiment/context-price-mean-constant-grid
```

## Astra: worktree и фоновая очередь

```bash
(
  set -euo pipefail
  REPO="$HOME/projects/FinTexTS"
  WT="$HOME/projects/FinTexTS_compare/context-price-mean-constant-grid"
  git -C "$REPO" fetch origin
  SHA=$(git -C "$REPO" rev-parse origin/experiment/context-price-mean-constant-grid)
  if [[ -e "$WT" ]]; then
    git -C "$WT" rev-parse --is-inside-work-tree >/dev/null
    [[ -z "$(git -C "$WT" status --porcelain)" ]] || { echo 'Worktree changes preserved'; exit 1; }
    [[ "$(git -C "$WT" rev-parse HEAD)" == "$SHA" ]] || { echo 'Existing worktree SHA differs; preserved'; exit 1; }
  else
    git -C "$REPO" worktree add --detach "$WT" "$SHA"
  fi
  CTR=kondyurin-fintexts-compare
  CODE=/workspace/variants/context-price-mean-constant-grid
  OUT=/auto/datasets/kondyurin/FinTexTS/runs/context_price_mean_constant_grid_10_v1
  docker exec "$CTR" test -f "$CODE/run_mean_constant_grid.py"
  if ! PROCESSES=$(docker top "$CTR" -eo pid,args); then
    echo 'Process inspection failed; no queue started'; exit 1
  fi
  if grep -E 'run_.*[.](py|sh)|forecasting_task[.]run|mean_router_experiment[.]py|router_budget[.]py' <<< "$PROCESSES"; then
    echo 'An experiment is already running'; exit 1
  else
    status=$?
    [[ "$status" == 1 ]] || { echo 'Process filter failed'; exit "$status"; }
  fi
  LOG="$OUT/logs/queue_$(date -u +%Y%m%dT%H%M%S%N)_$$.log"
  docker exec "$CTR" mkdir -p "$OUT/logs"
  docker exec -d -e CODE_COMMIT="$SHA" -e PYTHONPATH="$CODE:$CODE/forecasting_task" \
    -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -w "$CODE" "$CTR" bash -c '
      set -euo pipefail
      set -o noclobber
      exec bash run_context_price_mean_constant_grid.sh --output "$1" >"$2" 2>&1
    ' _ "$OUT" "$LOG"
  printf 'Background queue started. Log: %s\n' "$LOG"
)
```

## Plan / audit

```bash
docker exec -e PYTHONPATH=/workspace/variants/context-price-mean-constant-grid:/workspace/variants/context-price-mean-constant-grid/forecasting_task \
  -w /workspace/variants/context-price-mean-constant-grid kondyurin-fintexts-compare python run_mean_constant_grid.py plan
docker exec -e CODE_COMMIT="$(git -C ~/projects/FinTexTS_compare/context-price-mean-constant-grid rev-parse HEAD)" \
  -e PYTHONPATH=/workspace/variants/context-price-mean-constant-grid:/workspace/variants/context-price-mean-constant-grid/forecasting_task \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -w /workspace/variants/context-price-mean-constant-grid \
  kondyurin-fintexts-compare python -u run_mean_constant_grid.py audit
```

## Прогресс

```bash
docker exec kondyurin-fintexts-compare bash -c '
  root=/auto/datasets/kondyurin/FinTexTS/runs/context_price_mean_constant_grid_10_v1
  latest=$(ls -1t "$root"/logs/queue_*.log | head -n 1)
  test -n "$latest" && exec tail -n 60 -F "$latest"
'
```

## Отдельный анализ

```bash
docker exec -e CODE_COMMIT="$(git -C ~/projects/FinTexTS_compare/context-price-mean-constant-grid rev-parse HEAD)" \
  -e PYTHONPATH=/workspace/variants/context-price-mean-constant-grid:/workspace/variants/context-price-mean-constant-grid/forecasting_task \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -w /workspace/variants/context-price-mean-constant-grid \
  kondyurin-fintexts-compare python -u run_mean_constant_grid.py analyze --report-name review2
```

Отдельный opt-in экспорт price-диагностики (inference, CPU, validation):

```bash
docker exec -e CODE_COMMIT="$(git -C ~/projects/FinTexTS_compare/context-price-mean-constant-grid rev-parse HEAD)" \
  -e PYTHONPATH=/workspace/variants/context-price-mean-constant-grid:/workspace/variants/context-price-mean-constant-grid/forecasting_task \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -w /workspace/variants/context-price-mean-constant-grid \
  kondyurin-fintexts-compare python -u run_mean_constant_grid.py export-price --report-name supplemental1
```

## Локальные проверки

```powershell
Set-Location C:\project_fin\FinTexTS\worktrees\context-price-mean-constant-grid
$env:PYTHONPATH="$PWD;$PWD\forecasting_task;$PWD\tests"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& C:\project_fin\FinTexTS\.venv\Scripts\python.exe -m unittest -v test_mean_constant test_mean_uniform test_mean_lag_grid test_mean_lag_extension
& 'C:\Program Files\Git\bin\bash.exe' -n run_context_price_mean_constant_grid.sh
git diff --check
```

Эти синтетические проверки не заменяют аудит реальных серверных артефактов.
