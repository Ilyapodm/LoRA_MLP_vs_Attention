# Анализ сохранённых результатов v2

30.11.2026 выполнены test всех18 моделей и отдельный численный анализ:
15 LoRA best,792 матрицы обновлений,18 exact McNemar с одной Holm-семьёй,
6 парных class-stratified bootstrap-интервалов по5000 повторов, seed2026.
Методика определена до test в [05-analysis.md](05-analysis.md).

## Воспроизведение

Команда из корня проекта, без нового обучения или test inference:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -B study_analysis.py
```

Нужны исходные final best/metadata всех18 задач, все18 sealed evaluations,
final-runs-v2.json, evaluation gate/test manifest и прежний pretrained safetensors
в cache/huggingface/hub. Поддерживаются те же --plan/--protocol/--results,
--gate/--final-freeze/--test-manifest, отдельные --evaluations/--output.
Существующий output не перезаписывается, в том числе после прерывания.
Для повторного расчёта указать новый --output.

Основной расчёт использует уже имеющиеся torch/numpy/safetensors; requirements.txt
и training/evaluation SOURCE_FILES не меняются. Графики включаются через --plots,
требуют отдельно доступного matplotlib. Локально использован matplotlib3.10.8
из изолированного .runtime/analysis-plot-libs:

```bash
PYTHONPATH=.runtime/analysis-plot-libs MPLCONFIGDIR=.runtime/matplotlib-cache \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
.venv/bin/python -u -B study_analysis.py --plots --output artifacts/analysis-v2/final-analysis-v2
```

Готовый output уже существует. Эта команда приведена для воспроизводимости;
не удалять готовые результаты ради повторного запуска.

## Сохранённые данные

Каталог artifacts/analysis-v2/final-analysis-v2:

- analysis.json: все модели/seed, нормы, шесть эффектов,18 тестов, ограничения.
- norm-matrices.csv: layer/name/group/rank/scaling и квадраты норм792 матриц.
- norm-groups.csv: Attention/MLP/all_active, без усреднения процентов матриц.
- run-metrics.csv: accuracy/macro precision/recall/F1, cross entropy, best epoch,
  trainable/LoRA/head params, FP32 export bytes, фактические GPU, train/test time/VRAM.
- per-class-runs.csv и per-class-summary.csv:101 класс, все методы и seed.
- confusions.npz:18 матриц101×101 с идентификаторами run, строки=true, столбцы=predicted.
- mcnemar-holm.csv: полные парные2×2 counts, исходные и скорректированные p-values.
- bootstrap-draws.npz:5000×6 разностей в п.п., общие индексы для всех пар/seed.
- report.txt, test-accuracy.png, paired-effects.png, update-norms.png,
  both-update-heatmaps-seed42.png: сводка и предопределённые Both heatmap.
- input-index.json: SHA256 исходных best, training/test метаданных и predictions,
  pretrained и отдельных исходников анализа. checksums.json и ANALYZED запечатывают output.

Нормы считаются на CPU: BA и scaling в FP32, суммы квадратов в FP64.
Классификатор исключён. LP не имеет адаптеров; для отсутствующей группы нет R,
а не вымышленная нулевая относительная норма.
Групповой R использует только активные targets; разные группы имеют разные
базовые веса/знаменатели. Число R=0.37 означает37% нормы базовой группы,
а не37% изменённых параметров или37% относительного изменения каждого элемента.

## Результаты и границы вывода

| Метод | Test accuracy, % mean±SD | Macro-F1, % mean±SD | R Attention, % mean±SD | R MLP, % mean±SD |
| --- | ---: | ---: | ---: | ---: |
| LP | 84.634±0.197 | 84.597±0.197 | — | — |
| A-iso | 86.685±0.171 | 86.649±0.157 | 6.298±0.019 | — |
| M-iso/M-16 | 87.147±0.329 | 87.157±0.310 | — | 37.088±0.610 |
| B-iso | 86.719±0.078 | 86.683±0.080 | 4.075±0.035 | 3.889±0.018 |
| A-16 | 86.590±0.100 | 86.594±0.094 | 39.486±0.248 | — |
| B-16 | 87.092±0.113 | 87.074±0.106 | 4.590±0.063 | 4.879±0.114 |

В iso MLP-only выше Attention на0.462 п.п. и Both на0.428 п.п. во всех трёх seed.
Описательные bootstrap95 интервалы: M−A [0.205,0.731], M−B [0.169,0.689] п.п.
После общей Holm McNemar подтверждает эти два отличия только у seed42.
Это поддерживает преимущество MLP в текущем эксперименте, но не доказывает
преимущество в среднем по новым обучениям. MLP имеет наибольший разброс accuracy
между seed среди адаптеров: SD0.329 п.п.

В rank16 MLP−Both =+0.055 п.п., bootstrap95 [−0.191,+0.308]. Знак разницы меняется
между seed; ни один из трёх McNemar после Holm не значим. Это не доказательство
эквивалентности. MLP−Attention =+0.557 п.п.; Holm значим у seed42 и44.
Both−Attention положителен во всех seed, но все три McNemar после Holm >0.05
(минимум0.050593 у seed43). Не округлять его до «значимого0.05».
Всего значимы4 из18 предопределённых сравнений; объединённый18-тестовый результат
не превращается в один p-value для метода.

Групповые нормы M-iso/A-16 велики относительно остальных, но у них LR0.01,
у A-iso/B-iso/B-16 LR0.001. Нельзя отделить действие выбранного LR от размещения
и ранга по одной таблице норм или утверждать, что большая норма объясняет качество.
В предопределённых Both heatmap seed42 большие относительные обновления
сосредоточены ближе к последним блокам; это описание масштаба, не важности слоя.

Все LoRA дают описательный прирост к LP около1.96–2.51 п.п.; дополнительных
LP p-values не вводили. Macro-recall совпадает с accuracy из-за250 примеров
каждого класса; weighted-F1 совпадает с macro-F1. Дополнительные class/F1 метрики
обозначены как post-test описательные. Top5/ECE/AUROC/Brier по сохранённым
top1 labels/predictions восстановить нельзя; новый доступ к test не выполнялся.

Test pipeline всех моделей измерен на одной RTX3060 и включает загрузку,
преобразования, передачи и расчёт метрик; это не чистая GPU latency.
Both занимает примерно148–150с против133–134с у iso Attention/MLP.
Веса M-iso около6.216MB, B-16 около10.948MB, то есть B-16 использует в1.8 раза
больше LoRA parameters при близкой средней accuracy.
Training wall job включает все10 эпох и val/save; стоимость до best отдельно
не выдумывается. Training time нельзя строго ранжировать между разными ПК.
Seed42=4070Ti/Windows, seeds43/44=3060/Linux; назначения3090 перенесены по
зафиксированной процедуре. Seed и платформа смешаны; различия исходных head
между платформами были приняты как ограничение до test.

## Проверки

46 unit/integration tests:45 passed,1 CUDA-only skipped в CPU sandbox, включая
9 новых математических/serialization checks. Известные ответы проверяют scaling,
нулевое B, взвешенную агрегацию норм, exact binomial tail, Holm, class-stratification,
общие индексы и усреднение по seed до bootstrap. PEFT может сокращать target_modules
до эквивалентных suffixes при save; они разрешаются по полному списку ViT targets,
а точные имена rank/alpha и экспортированных тензоров проверяются отдельно.

Независимая проверка artifacts/analysis-v2/verify_analysis_v2.py пересчитывает
macro-F1 всех18 моделей, воспроизводит первые10 bootstrap draw по одному классу,
проверяет интервалы и сравнивает264 матрицы пяти seed42 моделей с реальным
PEFT get_delta_weight. Receipt — artifacts/analysis-v2/final-analysis-verification-v2.json.
Исходные training/test hashes и frozen SOURCE_FILES повторно проверены.

Численный этап завершён. Исходные evaluation JSON сохраняют research_complete=false:
это прежний статус коллектора, а не разрешение переписывать завершённые артефакты.
Финальная научная интерпретация должна учитывать все перечисленные ограничения.
