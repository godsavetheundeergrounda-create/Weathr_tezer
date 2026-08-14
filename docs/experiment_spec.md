# Сравнить 3 подхода прогноза погоды (Tabular, ARIMA/ETS, LSTM) для выбранного города на горизонте 1–7 дней и выбрать модель с наименьшими MAE и RMSE.

## Cities
- [x] Ekaterinburg
- [ ] Moscow
- [ ] Saint-Petersburg

## Таргет
- [x] t_avg (средняя температура)
- [ ] t_max
- [ ] t_min
Выбранная цель: t_avg

## Горизонт планирования
- [ ] 1 день
- [x] 1-7 дней (multi-step)
Выбор: 1-7 дней

## Frequency
- [x] Daily

## Metrics
- MAE
- RMSE

## Data split
- Train: 2018.01.01-2023.12.31
- Validation: 2024.01.01-2024.12.31
- Test: 2025.01.01-2025.12.31

## Baseline
- [x] Naive forecast: y(t+1) = y(t)
