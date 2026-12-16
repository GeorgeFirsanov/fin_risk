# Исследование признаков риска по 115-ФЗ

Цель — найти объяснимые признаки риска у юридических лиц по открытым данным.
Список банка содержит 2009 компаний с датой фиксации риска `risk_date`.
Источники — бухгалтерская отчётность, сведения ФНС, арбитражные дела и ЕГРЮЛ.

Критерии сравниваются по покрытию банковской выборки и частоте срабатывания в
фоне на дату фиксации, за год и за два года до неё. Результат первой итерации —
правила отбора для проверки банком с оценкой покрытия и ограничений.

## Структура проекта

- [Проектное описание](docs/ml_system_design_doc.md) — цели, источники данных,
  ограничения, схема решения и условия проверки результатов.
- [Разведочный анализ данных](analysis/eda/README.md) — состав и качество данных,
  покрытие источников, доступность сведений на дату среза и графики.
- [Бейзлайн](analysis/baseline/README.md) — правила по счёту критериев, результаты
  отложенной проверки и команда воспроизведения.
- [Обученные модели](analysis/models/README.md) — сравнение логистической
  регрессии и бустинга с бейзлайном, а также контрольные правила по данным обучения.
- [Словарь признаков](FEATURES.md) — кандидаты в признаки, способы расчёта
  и ограничения их доступности на дату среза.
- [pyproject.toml](pyproject.toml) — настройки проверки и форматирования Python.
- [requirements-dev.txt](requirements-dev.txt) — закреплённые версии инструментов.
- [.pre-commit-config.yaml](.pre-commit-config.yaml) — проверки перед коммитом.

## Подготовка окружения

Для инструментов разработки используйте Python 3.11 или новее. Команды ниже
предназначены для PowerShell и выполняются из корня репозитория. Активация
виртуального окружения не требуется.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pre_commit install
```

Последняя команда устанавливает локальный обработчик Git: проверки будут
выполняться при `git commit`. Каждый участник выполняет её в своей копии
репозитория. При первом запуске pre-commit требуется доступ к сети для загрузки
окружения Ruff.

## Локальный сервис

Из корня проекта установите зависимости и запустите API. При старте загружаются
все три [обученные модели](analysis/models/README.md).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-service.txt
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m uvicorn src.service.api:app --host 127.0.0.1 --port 8000
```

### Проверка запроса

1. Откройте [документацию API](http://127.0.0.1:8000/docs).
2. Выберите маршрут из таблицы и нажмите **Try it out**.
3. Скопируйте пример в поле **Request body** и нажмите **Execute**.

| Маршрут | Модель | Пример запроса |
|---|---|---|
| `POST /v1/predict` | Градиентный бустинг | [request.json](analysis/service/request.json) |
| `POST /v1/predict/logistic` | Логистическая регрессия | [request_logistic.json](analysis/service/request_logistic.json) |
| `POST /v1/predict/logistic-without-late` | Логистическая регрессия без поздних критериев | [request_logistic.json](analysis/service/request_logistic.json) |

В ответе `model` указывает модель, `score` содержит максимальный балл компании,
а `slices` — баллы на каждую дату. Для среза с `no_base_year` балл равен `null`.

Запросы из второго окна PowerShell в корне проекта.

```powershell
curl.exe --fail http://127.0.0.1:8000/v1/predict -H 'Content-Type: application/json' --data-binary '@analysis/service/request.json'
curl.exe --fail http://127.0.0.1:8000/v1/predict/logistic -H 'Content-Type: application/json' --data-binary '@analysis/service/request_logistic.json'
curl.exe --fail http://127.0.0.1:8000/v1/predict/logistic-without-late -H 'Content-Type: application/json' --data-binary '@analysis/service/request_logistic.json'
```

Запрос принимает 1–3 среза одной компании. Для каждого среза укажите `as_of`,
`revenue_group` и словарь `features`. Бустинг принимает значения финансовых
признаков и трактует пропуски как отсутствующие значения. Логистические модели
принимают логические значения критериев. Пропущенный критерий считается
несработавшим. Критерий вне схемы выбранной модели приводит к ответу `422`.

Запуск в Docker при работающем Docker Engine.

```powershell
docker build -t fin-risk-mvp .
docker run --rm -p 127.0.0.1:8000:8000 fin-risk-mvp
```

Тесты API и моделей после установки `requirements-service.txt` и
`requirements-dev.txt`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Проверка и форматирование

[Ruff](https://docs.astral.sh/ruff/) используется и для проверки кода,
и для форматирования. Настройки задаются в `pyproject.toml`:

- целевая версия Python — 3.11;
- длина строки для форматирования — 100 символов;
- группы правил `E4`, `E7`, `E9`, `F` проверяют ошибки оформления и кода;
- `I` проверяет порядок импортов, `B` — частые ошибки,
  `UP` — использование современных конструкций Python;
- форматирование использует двойные кавычки и отступы пробелами.

Проверка без изменения файлов:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Автоматическое исправление и форматирование:

```powershell
.\.venv\Scripts\python.exe -m ruff check --fix .
.\.venv\Scripts\python.exe -m ruff format .
```

Запуск всех проверок [pre-commit](https://pre-commit.com/) вручную:

```powershell
.\.venv\Scripts\python.exe -m pre_commit run --all-files
```

Перед коммитом сначала выполняется `ruff-check --fix`, затем `ruff-format`.
Если проверки изменили файлы, просмотрите изменения, добавьте их через `git add`
и повторите коммит.
Версия Ruff в `requirements-dev.txt` и `rev` в `.pre-commit-config.yaml`
должны обновляться вместе.
