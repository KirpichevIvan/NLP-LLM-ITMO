# NLP & LLM ITMO

Две лабораторные работы по обработке естественного языка и большим языковым моделям.

| Работа | Задача | Материалы |
| --- | --- | --- |
| № 1 | Поиск товаров в SQLite из запросов на естественном языке. LangChain, Pydantic, вызов инструментов и уточнения в диалоге. | [Запуск](lab1/README.md) · [Отчёт](lab1/Отчет.md) |
| № 2 | Базовый и агентский RAG по документации PostgreSQL 17 со ссылками на источники. | [Запуск](lab2/README.md) · [Отчёт](lab2/report.md) |

## Лабораторная № 1

Нужны Python 3.12, uv и Jupyter или редактор с поддержкой ноутбуков. Из корня репозитория:

```bash
cd lab1
uv sync --locked --python 3.12
uv run --locked python -m ipykernel install --user --name nlp-llm-itmo-lab1
```

Заполните `TOKEN` в `lab1/.env` по [шаблону](lab1/.env.example). Откройте [lab01.ipynb](lab1/lab01.ipynb) с ядром `nlp-llm-itmo-lab1` и рабочим каталогом `lab1`. Проверки SQLite, разбора JSON и повторных попыток с имитацией ответов выполняются в ячейках ноутбука. [Локальные проверки](lab1/README.md#локальные-проверки)

## Лабораторная № 2

Нужны Python ≥ 3.11 и uv. Заполните `OPENAI_API_KEY` в корневом `.env` по [шаблону](.env.example). Корпус и индексы уже сохранены.

```bash
cd lab2
uv sync --locked
uv run --locked python -m rag.basic ask "Что показывает loops в EXPLAIN ANALYZE?"
uv run --locked python -m rag.agent ask "Что показывает loops в EXPLAIN ANALYZE?"
HF_HUB_OFFLINE=1 uv run --locked python -m unittest discover -s tests -v
```

Каждая работа использует своё окружение `.venv`. Команды с генерацией требуют доступа к API ИТМО. Для тестов второй работы генеративный API не нужен, а для офлайн-запуска тестов токенизатор и веса E5 должны быть в локальном кеше. Файлы `.env` остаются локальными.
