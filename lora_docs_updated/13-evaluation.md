# Отдельная оценка v2 после18 final-обучений

Этап реализован 30.11.2026. Команды выполнять из корня проекта в том же Python
окружении с прежними HF_HOME/HF_HUB_CACHE/HF_DATASETS_CACHE. Дополнительных
ML-зависимостей нет. Все18 best уже собраны локально; для оценки используем одну
RTX3060. Source/freeze обучения и исходные TRAINED-артефакты остаются неизменными.

## Что фиксирует evaluation freeze

Координатор один раз создаёт отдельный допуск:

```bash
python evaluate.py --freeze-evaluation --executor rtx3060
```

Создаётся artifacts/protocol/evaluation-v2.json. Если файл уже предоставлен или
создан, использовать его; существующий файл команда не перезаписывает.
По умолчанию автоматически находится единственный собственный v2 LR admission.
При нескольких допусках указать --admission ПУТЬ/admission.json.

До допуска проверяются final-runs-v2.json и artifacts/protocol/freeze-v2.json,
все18 TRAINED и их исходные checksums/exports, данные, источники, seeds и перенос
seed43 с логического rtx3090 на фактическую3060. Для переноса также проверяются
execution-transfer.json, hash runner и совпадение реального окружения с блоком3060.

Evaluation freeze связывает всю коллекцию18 моделей, отдельные исходники
evaluation_protocol.py/evaluation_data.py/evaluate.py/study_transfer.py,
class mapping, dataset/model revisions, профиль и фактическое окружение оценки.
Новые изменения этих исходников делают прежний evaluation freeze непригодным.
Научный training source_hash при этом не меняется.

Общий профиль: FP32 weights + AMP FP16, SDPA, TF32off, batch32 (из финального
профиля), workers0, последовательный порядок official rows, deterministic
validation transform, без augmentation. Модели работают eval/inference_mode,
без optimizer и trainable parameters. Сохраняются top1 predictions; logits не
сохраняются. Все18 моделей оцениваются на одной карте, закреплённой evaluation freeze.

## Проверить реализацию без открытия test

```bash
python -m unittest discover -s tests -v
python evaluate.py --validate
python evaluate.py --collect --split validation --output artifacts/analysis-v2/evaluation-validation-v2.json
```

--validate загружает best каждой модели и проходит весь прежний val2020.
Test loader не создаётся. Результаты находятся в results/v2/validation/<run_id>/attempts/…,
маркер — VALIDATED, scientific_result=false. Метрики включают исходный
expected_training_val_correct_count и validation_delta_correct для сравнения
с записанным best. Возможные межплатформенные численные расхождения следует
разбирать, сохраняя исходный выбор checkpoint. Для проверки одной модели можно
добавить --run-id ИД_ИЗ_FINAL_ПЛАНА; общий gate всё равно требует все18 обучений.

## Подготовить закрытый test — отдельная явная команда

Только после успешной проверки оценки:

```bash
python evaluate.py --prepare-test
```

После проверки gate команда открывает official Food101 validation по прежнему
dataset SHA и создаёт artifacts/protocol/test-manifest-v2.json:25250 изображений,
101 класс по250, sample IDs/официальные row indices/labels/image hashes в одном
фиксированном порядке. Все изображения декодируются и сверяются class mapping.
Manifest также фиксирует точные image-hash пересечения с train/val и повторы внутри
test. Политика заранее фиксирована: сохранить весь официальный test и сообщить
пересечения, без постфактум удаления изображений. Существующий manifest не заменяется.

## Выполнить test18 best-моделей

```bash
python evaluate.py --run
```

Очередь последовательная, один отдельный процесс на модель. Каждый worker
проверяет evaluation freeze, исходники, живое окружение и все18 training-артефактов
перед загрузкой test и повторно перед завершением. Проверяются bytes/labels
каждого test-изображения, порядок DataLoader, формы и конечность logits.

Новые результаты: results/v2/evaluation/<run_id>/attempts/<attempt_id>:

- config.json связывает gate/model/training_checksums/test manifest;
- environment.json содержит фактическое окружение оценки;
- predictions.npz содержит sample_ids, labels, predicted_classes, correct
  без object arrays/pickle;
- metrics.json хранит целые correct_count/sample_count и accuracy, FP32 CE,
  setup/inference time, GPU peak allocated/reserved;
- status.json и checksums.json; успешный маркер EVALUATED.

При завершении метрики пересчитываются из predictions, проверяются точные
ID/порядок/labels и correctness. Training status/metrics/history/weights/checksums
не дописываются и не изменяются. Test не выбирает LR/seed/эпоху и не запускает обучение.

Готовые EVALUATED проходят проверку и пропускаются. При ошибке очередь
останавливается, сохраняет отдельную неуспешную attempt и лог. После диагностики
--retry-failed создаёт новую attempt при тех же source/gate/profile; предыдущая
не перезаписывается. Несколько готовых attempts одной модели считаются ошибкой.
Логи: results/v2/evaluation/logs. Stale queue.lock удалять только после проверки
отсутствия прежнего процесса. Для validation действует тот же порядок с VALIDATED.

## Сбор

```bash
python evaluate.py --collect --output artifacts/analysis-v2/evaluated-finals-v2.json
```

Сбор требует все18 EVALUATED с одним gate/test manifest и проверенными predictions.
Результат коллектора test_evaluated=true, research_complete=false: нормы и
статистика относятся к отдельному [этапу анализа](14-final-analysis.md),
выполненному30.11.2026. Прежний evaluation JSON при этом не переписывается.
McNemar/Holm/bootstrap используют парные predictions, а не только aggregate accuracy.
M-iso/M-16 используется в обеих сериях как одна модель каждого seed.

Для сохранения новой версии оценки нужны её Git-коммит и evaluation-v2.json,
а после подготовки test — также test-manifest-v2.json и новые evaluation-артефакты.
Эти файлы в artifacts/results исключены из Git и передаются/архивируются отдельно.
