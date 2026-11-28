# Арифметическое mean с uniform и price_only весами групп

База experiment/context-price-mean-lag-grid-extension:
da3cbe771cd8329943d4321a492bfa07c8ffa316. Её предшественник mean-grid —
e8a1e295eb299483564ed40491e9223241fa0dc6. Используется исходный протокол
с полным validation-2022, без Q1/router-переобучений.
Отдельный worktree находится вне .venv. Dataset_Custom, подготовка
эмбеддингов, scaler, границы split и ценовые входы сохранены.

## Модель

Для каждой группы и последних W строк используется исходный masked mean:

```math
m_{g,i}=1[\|e_{g,i}\|_{1,\mathrm{float32}}\ge 10^{-6}],\quad
z_g=\frac{\sum_i m_{g,i}e_{g,i}}{\max(1,\sum_i m_{g,i})},\quad
p_g=1[\sum_i m_{g,i}>0].
```

Пять независимых Linear(384,3) сохраняют bias. Uniform использует
коэффициенты 0.2. Маска применяется после Linear, включая bias.
Коэффициенты оставшихся групп при пропусках сохраняются.

```math
\hat y_{h,c}=0.9\,\mathrm{FiLM}_{h,c}
             +0.1\,\mathrm{OHLC}_{t,c}
             +0.1\sum_g 0.2\,p_g\,\mathrm{Linear}_g(z_g)_h.
```

```mermaid
flowchart LR
  P[64 строки OHLC] --> F[FiLM]
  T[Последние W текстовых строк] --> M[Masked mean по датам внутри каждой группы]
  M --> H[Пять независимых Linear 384→3]
  H --> X[Маска после головы]
  X --> S[Сумма вкладов с коэффициентами 0.2]
  F --> O[0.9 FiLM + 0.1 last OHLC + 0.1 delta]
  S --> O
  P --> O
```

Uniform явно поддерживается в GroupGateExperiment.experiment_structure.
Gate удаляется после исходных инициализаций. В model/optimizer/checkpoint
его обучаемых параметров нет. Цена продолжает поступать в FiLM.
Для совместимости wrapper metadata сохраняет group_gate=context_price_only;
фактическое условие — group_weight_condition=uniform, gate_structure=null,
group_coefficient_mode=fixed_uniform. price_gate_lags=[1,5] — неиспользуемый
placeholder; price_gate_lags_role это явно отмечает. Разные лаги не создают
новых uniform fit и не меняют uniform forecast.

Mean80 сохраняет прежний отдельный текстовый prefix до 16 реальных строк
перед 64-строчным ценовым входом. Текст заканчивается на том же t, цели и
число окон сохраняются. Более короткие окна используют исходный суффикс.

## Протокол и бюджет

Ровно 150 основных fit: W=10/20/40/60/80 × AAPL, ABBV, ABT, ACN, ADBE,
ADI, AMAT, AMD, AMGN, AMZN × seeds 7/17/27. Перед ними пять одноэпоховых
NVDA checks. Сравнения используют все 450 сохранённых price контролей.

FiLM, e_layers=2, seq_len=64, label_len=16, pred_len=3, batch32, Adam .001,
max50 и patience10 взяты из исходной очереди. Best и early stopping —
по всему validation-2022. Shuffle, generator, drop_last и scaler по TRAIN
сохранены. Это исходный mean-протокол.

Queue stages в run_mean_uniform_grid.py — plan / audit / train / analyze /
queue. Обёртка run_context_price_mean_uniform_grid.sh выполняет полный
последовательный проход. До оптимизации audit проверяет все контроли,
сырые массивы/даты/цели, scaler, source code SHA, checkpoint digest,
начальные общие FiLM/головы и сохранённый фактический порядок TRAIN.

Для mean20/[1,5] источник определяется по старым reused_control.json или
matched_control.json и/или tables/per_run.csv, с проверкой согласованности.
Записанный normal-only checkpoint xTime проверяется как normal с реальными
50 эпохами/patience, а его формула проверяется прежним механизмом аудита.
Наличие 270 новых output в первой папке не предполагается.
Неподтверждённые контроли записываются partial/mismatch с причиной.
Queue останавливается до обучения, исходные контроли не переобучаются.

## Артефакты и повторный запуск

Output:
/auto/datasets/kondyurin/FinTexTS/runs/context_price_mean_uniform_grid_10_v1.
Подкаталоги checks, full, diagnostics, logs и audits отделены.
Manifest фиксирует настройки, base/implementation SHA, data root,
control roots и digest controls_audit.json. Audit содержит Parquet,
исходные массивы, окна, scaler и контрольные initial fingerprints.

Сохраняются прежние best checkpoint, args, history, summary, window evidence,
signed group contributions с bias/mask, alpha, фиксированные коэффициенты
и разложение прогноза. Новый явный --save_window_io дополнительно сохраняет
нормализованные validation_io.pt и даты в test_io.pt для выбранного best.
По умолчанию прежние price_only metadata и test_io не расширяются.

Завершённые совместимые fit пропускаются после проверки исходного completion
и нормализованного IO. Прерванные attempt остаются на месте. Опция
--archive-incomplete явно разрешает новый запуск с нуля той же задачи:
старый canonical каталог переименовывается в .incomplete-N, а попытки
.attempt-N сохраняются. Возобновления с середины эпохи исходный runner
не предоставляет. Файлы не удаляются. После изменения кода/настроек
используйте отдельный output. Для повторного отчёта задайте новый report-name.

## Анализ

analyze_mean_uniform_grid.py формирует 20 ячеек: пять uniform и 15 price.
Val MSE/MAE и Test MSE/MAE вычисляются по сохранённым нормализованным
прогнозам. Старые validation-прогнозы восстанавливаются из исходного
validation_prediction_components.csv, цели — из проверенного Dataset_Custom.
Проверяется полное разложение прогноза и воспроизведение selected metrics.
Повторный forward и обучение моделей для анализа не требуются.

Отчёт сравнивает uniform с тремя price вариантами при каждом W, отдельно
показывает все парные изменения W внутри uniform. Акции и seed имеют равный
вес. Δ%=100×(after/before−1); минус означает снижение ошибки.
Практическая ничья: |ΔMSE|≤1e-6+1e-4×|MSE_before|.
CSV показывают каждую акцию/seed, знаки val/test, совпадение направлений
и количество улучшившихся seeds. Победитель выбирается по validation MSE
при полной сверке всех ячеек.

Парные интервалы используют сохранённые оконные ошибки. Seed сначала
усредняются в ticker/date, затем общие date-блоки применяются совместно
по акциям. Блок20 основной, 10/40 — чувствительность, 2000 выборок, seed7.
Неполные выравнивания не пересекаются молча. Ограничения остаются явно
partial/mismatch. Интервалы условны на текущем пуле моделей/акций.
Test уже просматривался, выводы исследовательские.

Исходный baseline из film_compare_50ep_v1 проверяется отдельно.
Его историческая partial-верификация сохраняется. Q1 matched baseline
не используется в знаменателях. В diagnostics/{report-name} находятся
REPORT.md, график cells.png, CSV, provenance.json и материализованные
нормализованные окна в windows/*.npz. Рядом создаётся архив {report-name}.zip.

## Локальные проверки

```powershell
Set-Location C:\project_fin\FinTexTS\worktrees\context-price-mean-uniform-grid
$env:PYTHONPATH="$PWD;$PWD\forecasting_task;$PWD\tests"
& C:\project_fin\FinTexTS\.venv\Scripts\python.exe -m unittest -v test_mean_uniform test_mean_lag_grid test_mean_lag_extension
git diff --check
& 'C:\Program Files\Git\bin\bash.exe' -n run_context_price_mean_uniform_grid.sh
```

Синтетические проверки не являются проверкой реальных серверных артефактов.

## Публикация из VS Code Windows

```powershell
Set-Location C:\project_fin\FinTexTS\worktrees\context-price-mean-uniform-grid
git diff --check
git add forecasting_task/models/GroupGateExperiment.py forecasting_task/run.py forecasting_task/gate_diagnostics.py mean_lag_grid_audit.py mean_uniform_audit.py mean_uniform_windows.py run_mean_uniform_grid.py run_context_price_mean_uniform_grid.sh analyze_mean_uniform_grid.py tests/test_mean_uniform.py MEAN_UNIFORM.md README.md
git diff --cached --stat
git commit -m "Add fixed-group mean uniform grid and matched price analysis"
git push -u origin experiment/context-price-mean-uniform-grid
```

## Astra: получение и фоновый запуск

```bash
(
  set -euo pipefail
  REPO="$HOME/projects/FinTexTS"
  WT="$HOME/projects/FinTexTS_compare/context-price-mean-uniform-grid"
  git -C "$REPO" fetch origin
  SHA=$(git -C "$REPO" rev-parse origin/experiment/context-price-mean-uniform-grid)
  if [[ -e "$WT" ]]; then
    git -C "$WT" rev-parse --is-inside-work-tree >/dev/null
    [[ -z "$(git -C "$WT" status --porcelain)" ]] || { echo 'Worktree changes preserved'; exit 1; }
    [[ "$(git -C "$WT" rev-parse HEAD)" == "$SHA" ]] || { echo 'Existing worktree SHA differs; preserved'; exit 1; }
  else
    git -C "$REPO" worktree add --detach "$WT" "$SHA"
  fi
  CTR=kondyurin-fintexts-compare
  CODE=/workspace/variants/context-price-mean-uniform-grid
  OUT=/auto/datasets/kondyurin/FinTexTS/runs/context_price_mean_uniform_grid_10_v1
  docker exec "$CTR" test -f "$CODE/run_mean_uniform_grid.py"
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
      exec bash run_context_price_mean_uniform_grid.sh --output "$1" >"$2" 2>&1
    ' _ "$OUT" "$LOG"
  printf 'Background queue started. Log: %s\n' "$LOG"
)
```

Перед реальным train queue сама выполняет audit. Отдельный read-only plan
и серверный audit доступны через тот же entry point:

```bash
docker exec -e PYTHONPATH=/workspace/variants/context-price-mean-uniform-grid:/workspace/variants/context-price-mean-uniform-grid/forecasting_task \
  -w /workspace/variants/context-price-mean-uniform-grid kondyurin-fintexts-compare python run_mean_uniform_grid.py plan
docker exec -e CODE_COMMIT="$(git -C ~/projects/FinTexTS_compare/context-price-mean-uniform-grid rev-parse HEAD)" \
  -e PYTHONPATH=/workspace/variants/context-price-mean-uniform-grid:/workspace/variants/context-price-mean-uniform-grid/forecasting_task \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -w /workspace/variants/context-price-mean-uniform-grid \
  kondyurin-fintexts-compare python -u run_mean_uniform_grid.py audit
```

Просмотр прогресса переживёт Ctrl+C без остановки обучения; docker exec -d
продолжит работу после обрыва SSH:

```bash
docker exec kondyurin-fintexts-compare bash -c '
  root=/auto/datasets/kondyurin/FinTexTS/runs/context_price_mean_uniform_grid_10_v1
  latest=$(ls -1t "$root"/logs/queue_*.log | head -n 1)
  test -n "$latest" && exec tail -n 60 -F "$latest"
'
```

Повторный анализ передаёт CODE_COMMIT с хоста и пишет новый отчёт:

```bash
docker exec -e CODE_COMMIT="$(git -C ~/projects/FinTexTS_compare/context-price-mean-uniform-grid rev-parse HEAD)" \
  -e PYTHONPATH=/workspace/variants/context-price-mean-uniform-grid:/workspace/variants/context-price-mean-uniform-grid/forecasting_task \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -w /workspace/variants/context-price-mean-uniform-grid \
  kondyurin-fintexts-compare python -u run_mean_uniform_grid.py analyze --report-name review2
```
