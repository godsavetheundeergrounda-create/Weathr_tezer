from datetime import timedelta
import json
import os
import time as pytime

import altair as alt
import pandas as pd
import requests
import streamlit as st


API_BASE = os.getenv("WEATHER_API_URL", "http://localhost:8000")
DEFAULT_CITY = os.getenv("WEATHER_DEFAULT_CITY", "Ekaterinburg")

st.set_page_config(page_title="Weather Tezer", layout="wide")
top_left, top_right = st.columns([6, 1.5])
with top_left:
    st.title("Учебный сервис прогноза погоды")
with top_right:
    theme_name = st.selectbox("Тема", ["Системная", "Светлая", "Темная"])


def apply_theme(theme_name: str) -> None:
    if theme_name == "Светлая":
        st.markdown(
            """
            <style>
            .stApp {
                background-color: #ffffff;
                color: #111827;
            }
            section[data-testid="stSidebar"] {
                background-color: #f8fafc;
            }
            .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li {
                color: #111827 !important;
            }
            /* Keep JSON/code token colors readable in light theme. */
            div[data-testid="stJson"] span,
            div[data-testid="stJson"] div,
            div[data-testid="stCodeBlock"] span,
            div[data-testid="stCodeBlock"] div {
                color: inherit !important;
            }
            div[data-baseweb="select"] > div {
                background-color: #ffffff !important;
                color: #111827 !important;
                border-color: #cbd5e1 !important;
            }
            div[data-baseweb="select"] svg {
                fill: #111827 !important;
            }
            .stButton > button {
                background-color: #111827 !important;
                color: #f8fafc !important;
                border: 1px solid #111827 !important;
            }
            .stButton > button p,
            .stButton > button span,
            .stButton > button div {
                color: #f8fafc !important;
            }
            .stButton > button:hover {
                background-color: #1f2937 !important;
                border-color: #1f2937 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
    elif theme_name == "Темная":
        st.markdown(
            """
            <style>
            .stApp { background-color: #0f172a; color: #e2e8f0; }
            section[data-testid="stSidebar"] { background-color: #111827; }
            </style>
            """,
            unsafe_allow_html=True,
        )


with st.sidebar:
    st.header("Настройки")
    city_options: list[str] = []
    try:
        city_list_resp = requests.get(f"{API_BASE}/cities", params={"limit": 100}, timeout=10)
        city_list_resp.raise_for_status()
        city_options = [row.get("city", "") for row in city_list_resp.json().get("cities", []) if row.get("city")]
    except requests.RequestException:
        city_options = []

    if DEFAULT_CITY and DEFAULT_CITY not in city_options:
        city_options = [DEFAULT_CITY, *city_options]
    if not city_options:
        city_options = [DEFAULT_CITY]

    default_idx = city_options.index(DEFAULT_CITY) if DEFAULT_CITY in city_options else 0
    try:
        city = st.selectbox(
            "Город (можно ввести свой)",
            options=city_options,
            index=default_idx,
            accept_new_options=True,
            placeholder="Введите или выберите город",
            help="Начните печатать для фильтрации и выберите из выпадающего списка.",
        ).strip()
    except TypeError:
        city = st.text_input("Город (любой)", value=DEFAULT_CITY, key="city_input_fallback").strip()
    horizon = st.slider("Кол-во дней", min_value=1, max_value=7, value=7)
    model_options = {"Tabular": "tabular", "ETS": "ets", "LSTM": "lstm"}
    selected_model_label = st.selectbox("Модель", list(model_options.keys()))
    model_type = model_options[selected_model_label]
    if city:
        try:
            cache_key = f"resolved_city::{city.casefold()}"
            if st.session_state.get("resolved_city_key") == cache_key:
                resolved = st.session_state.get("resolved_city_payload", {})
            else:
                resolve_resp = requests.post(f"{API_BASE}/cities/resolve", params={"city": city}, timeout=15)
                resolve_resp.raise_for_status()
                resolved = resolve_resp.json()
                st.session_state["resolved_city_key"] = cache_key
                st.session_state["resolved_city_payload"] = resolved
            city = resolved.get("city", city)
            st.caption(f"Распознано: {city} ({resolved.get('timezone', 'unknown tz')})")
        except requests.RequestException:
            st.caption("Город не удалось распознать автоматически до запуска прогноза.")
    if city:
        try:
            status_resp = requests.get(
                f"{API_BASE}/training/status",
                params={"city": city},
                timeout=20,
            )
            status_resp.raise_for_status()
            training_state = status_resp.json()
            status_code = training_state.get("status", "unknown")
            labels = {
                "ready": "готово",
                "running": "обучается",
                "failed": "ошибка",
                "not_trained": "не обучено",
                "completed": "завершено",
            }
            st.caption(f"Статус обучения: {labels.get(status_code, status_code)}")
            total_steps = int(training_state.get("total_steps") or 0)
            completed_steps = int(training_state.get("completed_steps") or 0)
            if status_code == "running" and total_steps > 0:
                progress_value = max(0.0, min(1.0, completed_steps / total_steps))
                st.progress(progress_value)
                remaining_steps = max(total_steps - completed_steps, 0)
                st.caption(f"Прогресс: {completed_steps}/{total_steps} (осталось: {remaining_steps})")
            current_step = training_state.get("current_step")
            if status_code == "running" and current_step:
                st.caption(f"Сейчас: {current_step}")
                auto_refresh = st.toggle("Автообновление статуса", value=True, key="training_status_autorefresh")
                if auto_refresh:
                    st.caption("Обновление каждые 5 секунд...")
                    pytime.sleep(5)
                    st.rerun()
            if status_code == "failed" and training_state.get("error"):
                st.caption(f"Ошибка: {training_state['error']}")
        except requests.RequestException:
            st.caption("Статус обучения недоступен.")

apply_theme(theme_name)

col_a, col_b = st.columns([1, 1])
with col_a:
    run_forecast = st.button("Спрогнозировать", use_container_width=True)
with col_b:
    run_retrain = st.button("Обновить данные/переобучить", use_container_width=True)


def request_forecast(city_value: str, horizon_value: int, model_value: str) -> dict:
    response = requests.post(
        f"{API_BASE}/forecast",
        json={"city": city_value, "horizon": horizon_value, "model_type": model_value},
        timeout=60,
    )
    raise_for_api_error(response, "прогноза")
    return response.json()


def request_actuals(city_value: str, start: str, end: str) -> dict:
    response = requests.get(
        f"{API_BASE}/actuals",
        params={"city": city_value, "start_date": start, "end_date": end},
        timeout=60,
    )
    raise_for_api_error(response, "получения фактических данных")
    return response.json()


def request_metrics(city_value: str, model_value: str) -> dict:
    response = requests.get(
        f"{API_BASE}/metrics",
        params={"city": city_value, "model_type": model_value},
        timeout=30,
    )
    raise_for_api_error(response, "получения метрик")
    return response.json()


def metrics_to_table_rows(payload: object, prefix: str = "") -> list[dict]:
    rows: list[dict] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(metrics_to_table_rows(value, path))
        return rows
    if isinstance(payload, list):
        for idx, value in enumerate(payload):
            path = f"{prefix}[{idx}]"
            rows.extend(metrics_to_table_rows(value, path))
        return rows
    if isinstance(payload, (int, float, str, bool)) or payload is None:
        rows.append({"Метрика": prefix or "value", "Значение": payload})
        return rows
    rows.append({"Метрика": prefix or "value", "Значение": str(payload)})
    return rows


def _nested_get(payload: dict, path: tuple[str, ...]) -> object:
    current: object = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def build_horizon_metrics_table(metrics_data: dict) -> pd.DataFrame:
    horizons = metrics_data.get("horizons")
    if not isinstance(horizons, dict):
        return pd.DataFrame()

    horizon_keys = sorted(
        [key for key in horizons.keys() if key.startswith("h")],
        key=lambda item: int(item[1:]) if item[1:].isdigit() else 999,
    )
    if not horizon_keys:
        return pd.DataFrame()

    metric_defs: list[tuple[str, tuple[str, ...]]] = [
        ("baseline_val_mae", ("baseline", "val", "mae")),
        ("baseline_val_rmse", ("baseline", "val", "rmse")),
        ("baseline_test_mae", ("baseline", "test", "mae")),
        ("baseline_test_rmse", ("baseline", "test", "rmse")),
        ("ridge_val_mae", ("ridge", "val", "mae")),
        ("ridge_val_rmse", ("ridge", "val", "rmse")),
        ("ridge_test_mae", ("ridge", "test", "mae")),
        ("ridge_test_rmse", ("ridge", "test", "rmse")),
    ]

    rows: list[dict] = []
    for metric_name, metric_path in metric_defs:
        row: dict[str, object] = {"Метрика": metric_name}
        has_any_value = False
        for h_key in horizon_keys:
            h_payload = horizons.get(h_key) or {}
            value = _nested_get(h_payload, metric_path)
            row[h_key] = value
            if value is not None:
                has_any_value = True
        if has_any_value:
            rows.append(row)

    return pd.DataFrame(rows)


def build_summary_metrics_table(metrics_data: dict) -> pd.DataFrame:
    summary = metrics_data.get("summary")
    if not isinstance(summary, dict):
        return pd.DataFrame()
    rows = [{"Метрика": key, "Значение": value} for key, value in summary.items()]
    return pd.DataFrame(rows)


def raise_for_api_error(response: requests.Response, operation: str) -> None:
    if response.ok:
        return
    try:
        payload = response.json()
    except ValueError:
        response.raise_for_status()
    detail = payload.get("detail")
    if isinstance(detail, list):
        detail = "; ".join(item.get("msg", str(item)) for item in detail)
    if not detail:
        response.raise_for_status()
    raise requests.HTTPError(f"Ошибка {operation}: {detail}", response=response)


if run_retrain:
    if not city:
        st.error("Введите название города.")
    else:
        try:
            resp = requests.post(f"{API_BASE}/retrain", params={"city": city}, timeout=10)
            resp.raise_for_status()
            st.success(resp.json().get("detail", "Retrain triggered"))
        except requests.RequestException as exc:
            st.error(f"Не удалось запустить переобучение: {exc}")

if run_forecast:
    if not city:
        st.error("Введите название города.")
    else:
        try:
            forecast_payload = request_forecast(city, horizon, model_type)
            fc_points = forecast_payload.get("points", [])
            if not fc_points:
                st.warning("Прогноз пустой.")
            else:
                fc_df = pd.DataFrame(fc_points)
                fc_df["date"] = pd.to_datetime(fc_df["date"])
                fc_df = fc_df.rename(columns={"y_pred": "forecast"})

                start_date = fc_df["date"].min().date().isoformat()
                end_date = fc_df["date"].max().date().isoformat()
                actuals_payload = request_actuals(city, start_date, end_date)
                actuals_df = pd.DataFrame(actuals_payload.get("points", []))
                if not actuals_df.empty:
                    actuals_df["date"] = pd.to_datetime(actuals_df["date"])

                history_start = (fc_df["date"].min() - timedelta(days=30)).date().isoformat()
                history_end = (fc_df["date"].min() - timedelta(days=1)).date().isoformat()
                history_payload = request_actuals(city, history_start, history_end)
                history_df = pd.DataFrame(history_payload.get("points", []))
                if not history_df.empty:
                    history_df["date"] = pd.to_datetime(history_df["date"])
                    history_df = history_df.rename(columns={"t_avg": "history"})

                chart_df = pd.DataFrame({"date": pd.to_datetime([])})
                if not history_df.empty:
                    chart_df = history_df[["date", "history"]].copy()
                chart_df = chart_df.merge(fc_df[["date", "forecast"]], on="date", how="outer")
                if not actuals_df.empty:
                    chart_df = chart_df.merge(actuals_df.rename(columns={"t_avg": "actual"})[["date", "actual"]], on="date", how="outer")
                chart_df = chart_df.sort_values("date")
                chart_df = chart_df.set_index("date")

                st.subheader("График: история + прогноз + факт")
                plot_df = chart_df.reset_index().melt(
                    id_vars="date",
                    value_vars=["history", "forecast", "actual"],
                    var_name="series",
                    value_name="temperature",
                )
                plot_df = plot_df.dropna(subset=["temperature"])
                color_scale = alt.Scale(
                    domain=["history", "forecast", "actual"],
                    range=["#94a3b8", "#60a5fa", "#facc15"],
                )
                line_chart = (
                    alt.Chart(plot_df)
                    .mark_line(strokeWidth=2.5)
                    .encode(
                        x=alt.X(
                            "date:T",
                            title="Дата",
                            axis=alt.Axis(format="%d.%m", labelAngle=0, labelOverlap="greedy"),
                        ),
                        y=alt.Y("temperature:Q", title="Температура"),
                        color=alt.Color("series:N", title="Серия", scale=color_scale),
                    )
                )
                hover_points = (
                    alt.Chart(plot_df)
                    .mark_circle(size=90, opacity=0)
                    .encode(
                        x=alt.X("date:T"),
                        y=alt.Y("temperature:Q"),
                        detail="series:N",
                        tooltip=[
                            alt.Tooltip("date:T", title="Дата", format="%Y-%m-%d"),
                            alt.Tooltip("series:N", title="Серия"),
                            alt.Tooltip("temperature:Q", title="Температура", format=".2f"),
                        ],
                    )
                )
                st.altair_chart((line_chart + hover_points).interactive(), use_container_width=True)

                st.subheader("Метрики модели")
                metrics_payload = request_metrics(city, model_type)
                metrics_data = metrics_payload.get("metrics", metrics_payload)
                horizon_table_df = build_horizon_metrics_table(metrics_data) if isinstance(metrics_data, dict) else pd.DataFrame()
                if not horizon_table_df.empty:
                    st.caption("Метрики по горизонтам (h1..h7)")
                    st.dataframe(horizon_table_df, use_container_width=True, hide_index=True)
                    summary_table_df = build_summary_metrics_table(metrics_data)
                    if not summary_table_df.empty:
                        st.caption("Сводные метрики")
                        st.dataframe(summary_table_df, use_container_width=True, hide_index=True)
                else:
                    metrics_rows = metrics_to_table_rows(metrics_data)
                    metrics_table_df = pd.DataFrame(metrics_rows)
                    st.dataframe(metrics_table_df, use_container_width=True, hide_index=True)
                with st.expander("Показать JSON для копирования"):
                    st.code(
                        json.dumps(metrics_data, ensure_ascii=False, indent=2),
                        language="json",
                    )
                if metrics_payload.get("postfact_auto"):
                    st.caption(f"Автосверка постфактум: {json.dumps(metrics_payload['postfact_auto'], ensure_ascii=False)}")
                if forecast_payload.get("postfact_mae") is not None:
                    st.caption(
                        f"Постфактум сверка текущего прогноза: "
                        f"MAE={forecast_payload['postfact_mae']:.3f}, "
                        f"RMSE={forecast_payload['postfact_rmse']:.3f}"
                    )

        except requests.RequestException as exc:
            st.error(f"Ошибка API: {exc}")
            if "Run pipeline first" in str(exc) or "features_full.csv not found" in str(exc):
                st.info("Для нового города сначала нажмите «Обновить данные/переобучить», затем повторите прогноз.")
        except Exception as exc:  # pragma: no cover
            st.error(f"Непредвиденная ошибка: {exc}")
else:
    st.info("Выберите параметры и нажмите «Спрогнозировать».")

