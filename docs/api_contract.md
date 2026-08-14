# API Contract

## Base URL

- Local: `http://localhost:8000`

## Endpoints

### `GET /health`

Health-check endpoint.

**Response 200**

```json
{ "status": "ok" }
```

---

### `POST /forecast`

Run forecast for selected city/model/horizon.  
If city is not in local registry yet, backend resolves it through Open-Meteo geocoding and saves it.

**Request body**

```json
{
  "city": "Ekaterinburg",
  "horizon": 7,
  "model_type": "lstm"
}
```

`model_type` values:
- `tabular`
- `ets`
- `lstm`

`horizon` range:
- integer `1..7`

**Response 200**

```json
{
  "city": "Ekaterinburg",
  "model_type": "lstm",
  "horizon": 7,
  "points": [
    { "date": "2026-08-15", "y_pred": 18.1 }
  ],
  "postfact_mae": 2.4,
  "postfact_rmse": 3.1
}
```

---

### `GET /metrics`

Get all metrics or metrics for one model.

**Query params**
- optional `city` (default `Ekaterinburg`)
- optional `model_type` (`tabular|ets|lstm`)

**Response 200**
- JSON payload with model metrics loaded from `metrics/*.json`.
- Includes `postfact_auto` aggregate block when postfact evaluations are available.

---

### `GET /actuals`

Get factual weather values for date range.

**Query params**
- `city` (string)
- `start_date` (`YYYY-MM-DD`)
- `end_date` (`YYYY-MM-DD`)

**Response 200**

```json
{
  "city": "Ekaterinburg",
  "points": [
    { "date": "2026-08-01", "t_avg": 20.2 }
  ]
}
```

---

### `POST /retrain`

Trigger retraining in background.

**Query params**
- optional `city` (defaults to `Ekaterinburg`)

**Response 200**

```json
{
  "status": "started",
  "detail": "Retraining triggered in background."
}
```

---

### `POST /postfact/sync`

Run postfact verification for saved forecasts after actual weather values become available.

**Query params**
- optional `city` (defaults to `Ekaterinburg`)

**Response 200**

```json
{
  "city": "Ekaterinburg",
  "new_evaluations": 3,
  "evaluated_total": 17
}
```

---

### `GET /cities`

List registered cities or search by query.

**Query params**
- optional `query` (substring search by city/slug)
- optional `limit` (default `10`, max `100`)

**Response 200**

```json
{
  "cities": [
    { "city": "Berlin", "slug": "berlin", "lat": 52.52, "lon": 13.41, "timezone": "Europe/Berlin" }
  ]
}
```

---

### `POST /cities/resolve`

Resolve city via geocoding API and persist in local city registry if absent.

**Query params**
- required `city`

**Response 200**

```json
{
  "city": "Berlin",
  "slug": "berlin",
  "lat": 52.52,
  "lon": 13.41,
  "timezone": "Europe/Berlin"
}
```
