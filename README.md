# Weather Tezer

Учебный сервис прогноза погоды с тремя подходами:

- tabular (Ridge + лаги/rolling признаки),
- статистика (ETS),
- нейросеть последовательностей (LSTM).

Сервис включает:

- скрипты загрузки и подготовки данных,
- обучение моделей и подсчет метрик,
- FastAPI backend,
- Streamlit frontend,
- запуск через Docker Compose.

## Структура

- `weather/` — основной пакет приложения (API, frontend, pipeline, services).
- `weather/tests/` — smoke-тесты.
- `data/` — raw и processed датасеты.
- `models/` — артефакты обученных моделей.
- `metrics/` — метрики и лидерборд.
- `docs/` — спецификация, архитектура, API-контракт.
- `.github/workflows/` — CI.

## Быстрый старт (локально без Docker)

1. Установите Python 3.11+.
2. Установите зависимости:

```bash
pip install -r requirements.txt
```

3. Запустите полный пайплайн:

```bash
python -m weather.pipeline.run_pipeline
```

Или только для одного города (можно любой город, не только предустановленные):

```bash
python -m weather.pipeline.run_pipeline --city "Berlin"
```

4. Запустите API:

```bash
uvicorn weather.main:app --host 0.0.0.0 --port 8000
```

5. Запустите UI:

```bash
streamlit run weather/frontend/app.py
```

## Запуск через Docker Compose

1. Скопируйте env:

```bash
cp .env.example .env
```

2. Поднимите сервисы:

```bash
docker compose up --build
```

3. Откройте:

- UI: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

## API

- `GET /health`
- `POST /forecast` — `{ city, horizon (1..7), model_type: tabular|ets|lstm }`
- `GET /metrics` — все метрики или `?city=...&model_type=tabular|ets|lstm`
- `GET /actuals?city=...&start_date=YYYY-MM-DD&end_date=YYYY-MM-DD`
- `POST /retrain?city=...` — запускает пайплайн в фоне
- `POST /postfact/sync?city=...` — принудительно запускает постфактум-сверку сохраненных прогнозов
- `GET /cities?query=...` — поиск городов в локальном реестре
- `POST /cities/resolve?city=...` — добавить/разрешить новый город через geocoding API

Полный контракт: `docs/api_contract.md`.

## Источник данных

Исторические данные загружаются из [Open-Meteo Archive API](https://open-meteo.com/).

## Важно

- Для первого запуска LSTM может обучаться дольше остальных моделей.
- Если в `models/` нет артефактов, сначала выполните `python -m weather.pipeline.run_pipeline`.
- Backend в фоне автоматически:
  - подгружает свежие фактические данные по городам из Open-Meteo,
  - сохраняет историю прогнозов,
  - выполняет постфактум-сверку прогнозов, когда фактические даты становятся доступны.

### Автосинхронизация (опционально)

Переменные окружения для фонового обновления:

- `WEATHER_CITY_REGISTRY_PATH` — путь к реестру городов (по умолчанию `configs/cities_registry.json`).
- `WEATHER_SYNC_INTERVAL_MINUTES` — интервал запуска фоновой синхронизации (по умолчанию `1440`, раз в сутки).
- `WEATHER_SYNC_LOOKBACK_DAYS` — глубина подгрузки фактических данных в днях (по умолчанию `45`).

## Smoke tests

```bash
python -m unittest discover -s weather/tests -p "test_*.py"
```
