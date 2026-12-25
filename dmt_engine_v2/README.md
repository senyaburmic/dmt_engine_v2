# DMT Engine v2 (Dynamic Manifold Telemetry)

Локальный аналитический движок многомерных временных рядов без внешних зависимостей (Python 3.11+).
Включает:
- **Spectral Manifold (PCA / Power Iteration + Deflation)** — оценка собственных чисел, собственных векторов и объяснённой дисперсии.
- **Mahalanobis Distance (Cholesky-регуляризация)** — многомерная дистанция наблюдения от центра окна с учётом ковариации.
- **EWMA Drift & Regime Classifier** — экспоненциально взвешенный скользящий индекс дрейфа графа корреляций.
- **Graphviz DOT Export** — экспорт топологии связей метрик для визуализации.
- **Streaming Tail Mode** — инкрементальный разбор растущего CSV/JSONL-файла.
- **Smoke-test & Sample Generator** — генерация синтетического набора с каскадным сбоем и изолированными выбросами.

## Быстрый старт

```bash
python3 cli.py --gen-sample data/sample.csv --window 24 --export-dot
```

## Потоковый режим

```bash
python3 cli.py --tail data/live.jsonl --interval 1.0 --window 24
```
