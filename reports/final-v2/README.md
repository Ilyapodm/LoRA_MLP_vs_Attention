# Итоговый отчёт v2

Отчёт об исследовании размещения LoRA в Attention, MLP и обеих частях ViT-B/16
при адаптации к Food-101. Содержит 12 основных разделов, семь приложений и источники.

## Состав

| Файл | Назначение |
| --- | --- |
| `report.tex` | Основной текст, подписи, вклад участников и библиография |
| `tables.tex` | Численные таблицы |
| `figures/*.pdf` | Рисунки для включения в отчёт |
| `figures/*.png` | Превью рисунков |
| `fonts/` | Liberation Serif/Mono и лицензия |
| `build_pdf.sh` | Сборка PDF |
| `build_assets.py` | Генерация таблиц и рисунков из научных артефактов |
| `evidence.json` | Идентификаторы использованных результатов |

Формат: A4, 12 pt, полуторный интервал, поля 25/20/20/20 mm.

## Сборка PDF

Для сборки из готовых таблиц и рисунков нужны Bash и Tectonic либо XeLaTeX.
Python, pip-пакеты, CUDA, датасет и веса моделей не требуются.

Установка Tectonic на CachyOS / Arch Linux:

```bash
paru -Syu --needed tectonic
```

Команда из корня репозитория:

```bash
REPORT_ONLY_CACHED=0 \
bash reports/final-v2/build_pdf.sh "$PWD/output/pdf"
```

Результат: `output/pdf/lora_final_report.pdf`. Существующий PDF заменяется.
Tectonic при первой сборке загружает необходимые TeX-ресурсы; нужен доступ
к `data1b.fullyjustified.net`, указанному в `build_pdf.sh`. Шрифты берутся из
`fonts/`, устанавливать их в систему не требуется.

Для сборки без загрузок после заполнения кеша:

```bash
REPORT_ONLY_CACHED=1 \
bash reports/final-v2/build_pdf.sh "$PWD/output/pdf"
```

Если недостаёт кешированных ресурсов, использовать `REPORT_ONLY_CACHED=0`.
Если задан `XDG_CACHE_HOME`, путь должен совпадать при первоначальной и автономной
сборках.

Первый аргумент `build_pdf.sh` задаёт каталог вывода. Без аргумента PDF сохраняется
в `reports/final-v2/output/`. Скрипт предпочитает Tectonic; при его отсутствии
запускает XeLaTeX в два прохода. Для XeLaTeX нужны пакеты iftex/fontspec/
babel-russian/geometry/setspace/graphicx/booktabs/array/float/enumitem/hyperref/
xcolor/amsmath. Библиография встроена в текст, отдельный BibTeX не нужен.

## Проверка PDF

Проверить кириллицу, подписи и перекрёстные ссылки, ширину таблиц, длинные хэши
и URL, переносы разделов, отсутствие обрезанного текста и рисунков.
Журнал сборки сохраняется в `output/pdf/report.log`: ошибки, `Overfull` и
неопределённые ссылки требуют проверки; `Underfull` оценивается по виду страницы.
Число страниц определяется собранным документом.

Сборщик создаёт PDF и журнал. Manifest, архив комплекта и receipt не создаются
этим скриптом. При распространении комплекта их содержимое и SHA256 должны
соответствовать включённым файлам и выполненным проверкам.

## Генерация таблиц и рисунков

Этот этап нужен при воспроизведении материалов из научных артефактов. Для обычной
сборки PDF он не требуется. Генератор перезаписывает `tables.tex`, `figures/*`
и `evidence.json`, без обучения и test inference.

Необходимые входные файлы:

- `artifacts/analysis-v2/final-analysis-v2/` с `checksums.json`, `input-index.json`,
  `analysis.json`, `per-class-summary.csv` и остальными запечатанными файлами;
- `artifacts/analysis-v2/final-training-audit-v2.json`;
- `artifacts/analysis-v2/selected-lrs-v2.json`;
- корневой `final-runs-v2.json`;
- все файлы из `input-index.json` и histories по путям из training audit и LR
  selection, включая перечисленные там веса и исходные результаты.

Неполный комплект или несовпадение хэшей останавливает генерацию. Checksums
исходных результатов должны сохраняться без изменений.

Зависимости генератора: Python 3.12, NumPy 2.2.6 и matplotlib 3.10.8.
PyTorch и корневой `requirements.txt` для этого этапа не требуются.
Отдельное окружение через uv:

```bash
uv venv --python 3.12 .venv-report
uv pip install --python .venv-report/bin/python numpy==2.2.6 matplotlib==3.10.8
```

Альтернатива через pip при установленном Python 3.12:

```bash
python3.12 -m venv .venv-report
.venv-report/bin/python -m pip install numpy==2.2.6 matplotlib==3.10.8
```

Запуск из корня репозитория:

```bash
MPLCONFIGDIR="$PWD/.runtime/matplotlib-cache" \
.venv-report/bin/python -B reports/final-v2/build_assets.py
```

После генерации собрать PDF командой из раздела «Сборка PDF».
Генератор использует неокруглённые результаты анализа и округляет их для
публикации. Пересборка PDF сама по себе не проверяет научные результаты.

## Методика

Две серии: равное число обучаемых параметров и одинаковый ранг 16. LP — общий
baseline, M-iso/M-16 — одна конфигурация. Столбец прироста к LP показывает среднюю
парную разницу accuracy по одинаковым seed, в п.п., с двумя знаками после запятой.

Статистика: 18 exact McNemar, одна поправка Holm, 5000 class-stratified bootstrap
повторов, seed 2026. Интервалы условны на трёх обученных моделях; SD не является
доверительным интервалом. Ограничения платформ, LR, бюджета и интерпретации норм
описаны в отчёте.
