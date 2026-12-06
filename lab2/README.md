# Лабораторная работа № 2. RAG по PostgreSQL 17

Базовый режим один раз ищет по векторному индексу. Агентский режим сам выбирает векторный поиск, BM25, grep или просмотр файлов. Оба режима возвращают ответ со ссылками на использованные фрагменты документации.

## Структура

- [Задание](lab02_rag.md) и [отчёт](report.md).
- [rag/](rag/) — подготовка корпуса, чанкинг и индексация (`corpus`, `chunks`, `index`), поиск и ответы (`basic`, `agent`, `tools`, `grounding`, `llm`), запуск экспериментов (`runs`).
- [data/](data/) — HTML, Markdown, метаданные, чанки и сохранённые индексы.
- [evaluation/](evaluation/) — контрольный набор, журналы и ручные оценки.
- [tests/](tests/) — локальные тесты инструментов и обоих режимов.

## Настройка

Нужны Python ≥ 3.11 и uv. Все команды ниже выполняются из `lab2`:

```bash
uv sync --locked
```

Для генерации задайте `OPENAI_API_KEY` в окружении или в корневом `.env` по [шаблону](../.env.example). Переменная окружения имеет приоритет над файлом. Модель и адрес API настроены в [rag/llm.py](rag/llm.py). API доступен из сети ИТМО. При первом обращении к E5 нужен доступ к Hugging Face. После загрузки весов и токенизатора можно использовать `HF_HUB_OFFLINE=1`.

## Запуск с сохранёнными индексами

```bash
uv run --locked python -m rag.runs probe
uv run --locked python -m rag.basic ask "Что показывает loops у узла плана в EXPLAIN ANALYZE?"
uv run --locked python -m rag.agent ask "Что показывает loops у узла плана в EXPLAIN ANALYZE?" --log /tmp/lab2-agent.json
uv run --locked python -m rag.agent ask "Какую p95-задержку даст наш запрос по таблице заказов при 200 одновременных клиентах после добавления индекса?"
```

Эти команды обращаются к генеративному API. Последний вопрос проверяет поведение при нехватке сведений. Для прогона на всех 12 вопросах укажите новые пути для журналов:

```bash
uv run --locked python -m rag.runs run --output evaluation/basic/another_run.json
uv run --locked python -m rag.runs agent --output evaluation/agent/another_run.json
```

Для поиска по контрольному набору без генерации используйте `uv run --locked python -m rag.runs retrieve --output /tmp/lab2-retrieval.json`. Выходной путь должен быть свободен.

Для показа перехода между способами поиска можно задать обоим режимам вопрос `m1` из [контрольного набора](evaluation/questions.json) и сверить маршрут с [сохранённым разбором](evaluation/trajectories.md#m1-переход-от-семантического-поиска-к-bm25-и-grep).

## Воспроизведение корпуса и индексов

Для полной пересборки используйте отдельную копию репозитория. Подготовка корпуса загружает актуальные страницы PostgreSQL 17 и обновляет дату загрузки, а сравнение разбиений записывает новый журнал поиска. При наличии сохранённых файлов эти команды для запуска RAG не требуются.

```bash
uv run --locked python -m rag.corpus
uv run --locked python -m rag.chunks --examples
uv run --locked python -m rag.index build-vectors
uv run --locked python -m rag.index compare
uv run --locked python -m rag.index build-bm25
```

Проверки сохранённых файлов и тесты выполняются без API ИТМО. Для офлайн-режима нужен локальный кеш E5:

```bash
uv run --locked python -m rag.corpus --check
HF_HUB_OFFLINE=1 uv run --locked python -m rag.chunks --check
HF_HUB_OFFLINE=1 uv run --locked python -m rag.index check
HF_HUB_OFFLINE=1 uv run --locked python -m unittest discover -s tests -v
```

## Результаты

| Показатель | Базовый | Агентский |
| --- | ---: | ---: |
| Полные правильные ответы | 7 | 8 |
| Полностью подтверждённые ответы | 6 из 10 | 8 из 10 |
| Корректные отказы | 3 | 3 |
| Медианное время, с | 1,96 | 4,53 |

[Отчёт](report.md) · [Контрольные вопросы](evaluation/questions.json) · [Базовый прогон](evaluation/basic/final/generation.json) и [его оценка](evaluation/basic/final/evaluation.json) · [Агентский прогон](evaluation/agent/final/generation.json) и [его оценка](evaluation/agent/final/evaluation.json) · [Метрики](evaluation/comparison.json) · [Разборы и демонстрации](evaluation/trajectories.md)
