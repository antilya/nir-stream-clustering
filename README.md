# Влияние момента включения перенесённых объектов в память на обнаружение новых классов в потоке данных

На новостных потоках WCEP18 и WCEP19 проверяется, когда отсрочка включения перенесённых статей в память кластера помогает раньше обнаружить новый сюжет. Если ошибочно перенесённая статья сразу входит в память чужого кластера, он может притянуть следующие статьи того же сюжета.

## Первый запуск

Нужен Python 3.12. На Mac нужны Apple Silicon и macOS 14 или новее. При первом запуске скачивается [архив данных и эмбеддингов](https://github.com/antilya/nir-stream-clustering/releases/download/wcep-embeddings-v1/wcep-data.zip) объёмом около 340 МиБ.

```sh
git clone https://github.com/antilya/nir-stream-clustering.git
cd nir-stream-clustering
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m stream_clustering prepare-data
python -m stream_clustering pair --dataset WCEP18 --budget 11 --output results/wcep18-pair-b11.json
```

`pair` сравнивает немедленное включение (`m = 0`) и включение после одной новой статьи в целевом кластере (`m = 1`). Для повторного запуска укажите новый путь `--output`.

| Метрика | `m = 0` | `m = 1` |
| --- | ---: | ---: |
| Средняя задержка, статей на класс | 18,41 | 18,02 |
| Обнаружено классов из 828 | 660 | 664 |
| B³-F1 | 0,7530 | 0,7574 |

В JSON поля `m0` и `m1` содержат результаты прогонов. В `class_gains` записан выигрыш по классам, в `h1` — сводка по классам с ранним ошибочным переносом.

## Данные

`prepare-data` скачивает архив WCEP18 и WCEP19, сверяет SHA-256 и распаковывает файлы в `data/`. Если архив уже скачан, положите его в `data/wcep-data.zip`. При наличии всех распакованных файлов команда проверяет их контрольные суммы. [Контрольные суммы](datasets.toml)

В архиве исходный WCEP18, WCEP19 без статей с пустым заголовком или текстом и готовые эмбеддинги `all-roberta-large-v1` для обоих потоков. [Источник WCEP](https://github.com/cliveyn/USTORY#data-sets) · [Ревизия энкодера](https://huggingface.co/sentence-transformers/all-roberta-large-v1/tree/cf74d8acd4f198de950bf004b262e6accfed5d2c)

## Методика

Алгоритм относит новую статью к существующему кластеру или создаёт новый. При пересмотре по правилу HRSTORY, адаптированному для фиксированных эмбеддингов, алгоритм сразу меняет ID перенесённой статьи и удаляет её из памяти прежнего кластера. Бюджет `B` ограничивает число изменений ID в любом окне из 100 поступлений, включая повторные переносы. Статья входит в память существующего целевого кластера после того, как к нему отнесены `m` поступивших статей, если перенос не отменён и срок хранения не истёк. [HRSTORY](https://doi.org/10.1145/3690624.3709198)

Класс считается обнаруженным, когда кластер, созданный не раньше первой статьи класса, впервые содержит не менее трёх его статей и они составляют большинство. Задержка равна числу статей класса к этому моменту. Для необнаруженного класса учитываются все его статьи. Доля обнаруженных классов и задержка считаются для классов из трёх и более статей. B³-F1 считается по итоговым назначениям всех статей.

Выигрыш отсрочки равен задержке без отсрочки минус задержка с ней. Точность — доля верных среди однозначных переносов статей ещё не обнаруженных классов в существующие кластеры. Перенос верен, если до него класс статьи встречается в целевом кластере чаще любого другого. Перенос ошибочен, если другой класс встречается чаще класса статьи.

Модель оценивает порог окупаемости как `p* = cS / (cS + bW)`. Ниже этого порога модель предсказывает выигрыш отсрочки. Вред ошибочного переноса `c` и польза верного `b` на одно поступление оцениваются на WCEP18. Средние окна `S` и `W` для ошибочных и верных переносов рассчитываются по прогону WCEP19 без отсрочки. Окно длится от переноса до первого из событий — расчётного конца отсрочки, отмены переноса, обнаружения класса, истечения срока хранения или конца потока.

## Воспроизведение экспериментов

### Пилот и H1–H3

Пилот на WCEP18 подбирает ограниченный бюджет и оценивает частоту ошибочных переносов, задержку обнаружения и интенсивность отмены переносов. Сравнения по бюджетам записываются в `comparisons`.

```sh
python -m stream_clustering pilot --dataset WCEP18 --output results/wcep18-pilot.json
python -m stream_clustering h1-h3 --dataset WCEP18 --output results/wcep18-h1-h3.json
python -m stream_clustering h1-h3 --dataset WCEP19 --output results/wcep19-h1-h3.json
```

H1 проверяет, сокращается ли задержка у классов, одну из первых трёх статей которых ошибочно перенесли до обнаружения. H2 проверяет, больше ли выигрыш при `B = 11`, чем без ограничения. Для сравнения берутся классы, попавшие в эту группу при обоих бюджетах. H3 проверяет, снижается ли выигрыш с ростом точности переносов. Сводки находятся в `summary` и `h3.summary`. По умолчанию используется исходный порядок и 29 перестановок внутри дней. С `--repeats 0` остаётся только исходный порядок.

### H4 и H5

H4 проверяет прогноз `p*` при `m = 1`. Измеренный порог соответствует единственному переходу выигрыша от положительных значений к отрицательным при росте точности. В этих прогонах точность задаётся с помощью эталонных меток. Прогноз для WCEP19 должен быть ближе к измеренному порогу, чем порог WCEP18, а весь 95% доверительный интервал ошибки должен лежать в пределах ±0,1. Калибровка `paired-effects` может занять много времени.

```sh
(
set -e
for budget in 11 unlimited; do
  python -m stream_clustering paired-effects --dataset WCEP18 --budget "$budget" \
    --output "results/wcep18-effects-b${budget}.json"
  python -m stream_clustering run --dataset WCEP19 --budget "$budget" --delay 0 \
    --output "results/wcep19-m0-b${budget}.json"
  python -m stream_clustering exposure --baseline "results/wcep19-m0-b${budget}.json" \
    --output "results/wcep19-exposure-b${budget}.json"
  python -m stream_clustering controlled-precision --dataset WCEP18 --budget "$budget" \
    --output "results/wcep18-precision-b${budget}.json"
  python -m stream_clustering controlled-precision --dataset WCEP19 --budget "$budget" \
    --output "results/wcep19-precision-b${budget}.json"
  python -m stream_clustering threshold --calibration "results/wcep18-effects-b${budget}.json" \
    --exposure "results/wcep19-exposure-b${budget}.json" \
    --source "results/wcep18-precision-b${budget}.json" \
    --target "results/wcep19-precision-b${budget}.json" \
    --output "results/wcep19-h4-b${budget}.json"
done
)
```

H5 проверяет, совпадает ли знак выигрыша с прогнозом на WCEP19 при порогах уверенности 0,75, 0,85 и 0,95. Знак оценивается при выигрыше по модулю от одной статьи на класс и 95% доверительном интервале, не содержащем нуля. В контрольных прогонах переносы в существующие кластеры либо полностью исключаются из памяти, либо наиболее уверенные из них сразу включаются в память в пределах квоты, заданной долей включений при отсрочке.

```sh
python -m stream_clustering h5 --dataset WCEP19 \
  --calibration results/wcep18-effects-b11.json \
  --calibration results/wcep18-effects-bunlimited.json \
  --output results/wcep19-h5.json
```

Результат H4 записывается в `h4`, результат H5 — в `primary`, контрольные сравнения — в `control_comparisons`.

### Устойчивость и диагностика

`robustness` проверяет бюджеты 5, 11, 20, 40 и без ограничения при `m = 0, 1, 3, 10`.

```sh
python -m stream_clustering robustness --dataset WCEP19 --output results/wcep19-robustness.json

python -m stream_clustering encode --dataset WCEP19 --encoder all-mpnet-base-v2
python -m stream_clustering robustness --dataset WCEP19 --encoder all-mpnet-base-v2 \
  --output results/wcep19-mpnet-robustness.json

python -m stream_clustering inject-wcep --dataset WCEP19 --schedule steady --output data/wcep19-steady.json
python -m stream_clustering robustness --data data/wcep19-steady.json \
  --embeddings data/wcep19-steady.embeddings.npy --output results/wcep19-steady.json
```

Матрицы дополнительных эмбеддингов храните рядом с их JSON-файлами с контрольными суммами. Для расчёта метрик внедрённых классов храните рядом с корпусом файл `.scenario.json`.

`model-diagnostics` проверяет временные окна и эффекты одиночных переносов. `joint-effects` сравнивает совместный эффект с суммой одиночных. Аргументы любой команды выводятся через `python -m stream_clustering <команда> --help`.

## Код

- [`datasets/`](stream_clustering/datasets/) — данные и эмбеддинги.
- [`core/`](stream_clustering/core/) — кластеризация, память и метрики.
- [`experiments/`](stream_clustering/experiments/) — прогоны и анализ.

## Цитирование и лицензия

Антипов И. В. *Влияние момента включения перенесённых объектов в память на обнаружение новых классов в потоке данных*. [Репозиторий](https://github.com/antilya/nir-stream-clustering). При цитировании кода укажите хеш использованного коммита.

Лицензия кода — [MIT](https://opensource.org/license/mit).
