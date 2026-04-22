# План: Система динамічного керування завантаженістю готельного комплексу

## Контекст

Дипломний проект (магістерська дисертація, КПІ). Тези описують гібридний підхід RF + LSTM для прогнозування попиту в готелях з динамічним ціноутворенням (Open Pricing). Цільова метрика: знизити MAPE з ~21% (SARIMA baseline) до ~14.2% (гібридна модель). Потрібна повноцінна система з ML-пайплайном, веб-дашбордом та модулем оптимізації цін.

**Обрані технології:** Python (середній рівень, ML -- нове), Streamlit (дашборд), 1-2 місяці на реалізацію.

---

## 1. Датасет

**Основний:** [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- 119,390 бронювань, 32 колонки, 2 готелі (City + Resort), липень 2015 -- серпень 2017
- Ключові ознаки: дати, тип номера, lead_time, скасування, ADR (ціна), market_segment, країна
- Це стандартний академічний датасет для hotel demand forecasting

**Додатково (опціонально):** погодні дані через OpenWeatherMap API, календар свят

---

## 2. Архітектура системи

```
hotel_bookings.csv
       |
[Preprocessing] -> [Feature Engineering] -> [Daily Aggregation]
       |
[RF Feature Selection] -> top-12 ознак
       |
[LSTM Model] -> прогноз попиту на 7 днів
       |
[Pricing Optimizer] -> оптимальні ціни (scipy SLSQP)
       |
[FastAPI] <-> [Streamlit Dashboard]
       |
[MLflow] -- трекінг експериментів
```

Це відповідає модульній архітектурі з тези: збір даних -> аналітика -> прогнозування -> прийняття рішень.

---

## 3. Структура проекту

```
hotel-dynamic-management/
├── pyproject.toml / requirements.txt
├── Makefile                        # make train, make serve, make dashboard
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.dashboard
├── data/
│   ├── raw/hotel_bookings.csv
│   ├── processed/                  # .parquet файли
│   └── splits/                     # train/val/test
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_rf_feature_selection.ipynb
│   ├── 04_lstm_experiments.ipynb
│   └── 05_pricing_optimization.ipynb
├── src/
│   ├── config.py                   # Pydantic Settings
│   ├── data/
│   │   ├── loader.py               # Завантаження CSV, валідація схеми
│   │   ├── preprocessing.py        # Очищення, кодування, масштабування
│   │   ├── feature_engineering.py  # Нові ознаки
│   │   └── time_series.py          # Агрегація + sliding windows
│   ├── features/
│   │   └── selection.py            # RF feature selection
│   ├── models/
│   │   ├── lstm_model.py           # LSTM архітектура + навчання
│   │   ├── baseline.py             # SARIMA для порівняння
│   │   └── evaluation.py           # MAPE, MAE, RMSE
│   ├── optimization/
│   │   └── pricing.py              # scipy.optimize SLSQP
│   ├── api/
│   │   ├── main.py                 # FastAPI app
│   │   ├── schemas.py              # Pydantic request/response
│   │   └── routes/
│   │       ├── predictions.py      # POST /predict/demand
│   │       ├── pricing.py          # POST /optimize/pricing
│   │       └── health.py           # GET /health
│   └── dashboard/
│       ├── app.py                  # Головна сторінка Streamlit
│       └── pages/
│           ├── 1_overview.py       # KPI: Occupancy, ADR, RevPAR
│           ├── 2_demand_forecast.py# Прогноз LSTM + графіки
│           ├── 3_pricing.py        # Оптимізація цін (інтерактивна)
│           ├── 4_analytics.py      # Сегментація, канали
│           └── 5_model_info.py     # MLflow метрики, feature importance
├── scripts/
│   ├── download_data.py            # Kaggle API
│   └── train_pipeline.py           # Повний ML pipeline
├── tests/
├── mlruns/                         # MLflow артефакти
└── models/best_model/              # Збережена модель
```

---

## 4. ML Pipeline (детально)

### 4.1 Preprocessing (`src/data/preprocessing.py`)
- Видалення аномалій (ADR < 0 або > 5000)
- Заповнення пропусків: children=0, country='Unknown', agent/company=0
- Створення повної дати прибуття з окремих полів year/month/day
- Кодування категорій через LabelEncoder
- Масштабування через StandardScaler/MinMaxScaler

### 4.2 Feature Engineering (`src/data/feature_engineering.py`)
Нові ознаки:
- `total_nights` = weekend + weekday nights
- `total_guests` = adults + children + babies
- `lead_time_bucket` (last_minute / week / month / quarter / year+)
- `arrival_day_of_week`, `is_weekend`, `is_summer`, `is_high_season`
- `revenue` = ADR * total_nights

### 4.3 Агрегація до часового ряду (`src/data/time_series.py`)
- Перетворення 119K бронювань у daily demand (~793 дні)
- Колонки: date, demand (не скасовані), avg_adr, cancellation_rate, avg_lead_time
- Заповнення пропущених дат нулями
- Створення sliding windows: **window_size=30** (вхід), **horizon=7** (прогноз)
- ~756 вікон -- достатньо для LSTM

### 4.4 RF Feature Selection (`src/features/selection.py`)
**Що таке (простими словами):** Random Forest -- це "ансамбль" із 200 дерев рішень. Кожне дерево голосує, які ознаки найбільш корисні для прогнозу. Ті ознаки, за якими голосує найбільше дерев, вважаються найважливішими.

- RandomForestRegressor (n_estimators=200, max_depth=15)
- SelectFromModel -> відбір top-12 ознак з ~25+
- Cross-validation (5-fold) для валідації відбору
- Логування в MLflow: feature_importances, обрані ознаки

### 4.5 LSTM Model (`src/models/lstm_model.py`)
**Що таке (простими словами):** LSTM -- це нейромережа з "пам'яттю". Вона дивиться на 30 днів в минуле і передбачує попит на 7 днів вперед. Завдяки пам'яті вона "розуміє" сезонність (що влітку більше бронювань).

Архітектура:
```
Input(30 днів, 12 ознак)
  -> LSTM(64 units, return_sequences=True)
  -> Dropout(0.2)
  -> LSTM(32 units)
  -> Dropout(0.2)
  -> Dense(32, relu)
  -> Dense(7)  # прогноз на 7 днів
```

- Optimizer: Adam (lr=0.001)
- Loss: MSE
- EarlyStopping (patience=15, restore_best_weights)
- ReduceLROnPlateau (factor=0.5, patience=7)
- MLflow autolog для метрик кожної епохи

### 4.6 Baseline для порівняння (`src/models/baseline.py`)
- SARIMA(1,1,1)(1,1,1,7) -- тижнева сезонність
- Очікуваний MAPE ~20-22% (як у тезі)
- Потрібний для обгрунтування переваги гібридного підходу

### 4.7 Розбиття даних (хронологічне!)
```
July 2015 ──────────────────────────────── Aug 2017
├── Train (70%, ~555 днів) ──┤── Val (15%) ──┤── Test (15%) ──┤
```
**Важливо:** random split заборонений для часових рядів -- тільки хронологічний.

### 4.8 Evaluation (`src/models/evaluation.py`)
- MAPE (основна метрика, ціль <14.2%)
- MAE, RMSE (допоміжні)
- Порівняння LSTM vs SARIMA з логуванням в MLflow

---

## 5. Модуль динамічного ціноутворення (`src/optimization/pricing.py`)

Математична модель з тези:
- **Цільова функція:** max R = Sum(P_st * D_st(P_st)) -- максимізація доходу
- **Обмеження:** Sum(D_st) <= C_s (ємність), P_min <= P_st <= P_max (ціна)
- **Функція попиту:** D(P) = D_base * (P / P_base)^elasticity (степенева модель)
  - elasticity = -1.5 (типово для готелів середнього класу)

Реалізація:
- `scipy.optimize.minimize(method='SLSQP')` з нелінійними обмеженнями
- Для кожного типу номера: RoomTypeConfig (capacity, price_min, price_max, base_demand, elasticity)
- Вхід: прогноз попиту від LSTM + параметри номерів
- Вихід: оптимальні ціни на 7 днів + очікуваний дохід + % покращення

---

## 6. FastAPI Backend (`src/api/`)

Ендпоінти:
- `GET /health` -- стан API та моделі
- `POST /api/v1/predict/demand` -- прогноз попиту (LSTM)
- `POST /api/v1/optimize/pricing` -- оптимізація цін (SLSQP)

Модель завантажується через lifespan (при старті FastAPI):
- LSTM model (.keras)
- Scaler (.joblib)
- Metadata (JSON з конфігурацією ознак)

---

## 7. Streamlit Dashboard (`src/dashboard/`)

5 сторінок:

| Сторінка | Що показує |
|----------|-----------|
| **Overview** | KPI: Occupancy Rate, ADR, RevPAR, Revenue. Тренди за місяцями. Фільтри. |
| **Demand Forecast** | Графік: факт + прогноз LSTM (з confidence interval). Slider горизонту 1-30. |
| **Pricing** | Інтерактивні повзунки (еластичність, min/max ціна). Кнопка "Оптимізувати". Таблиця + графік порівняння. |
| **Analytics** | Pie chart сегментів, heatmap сезонності, топ країн, розподіл lead_time. |
| **Model Info** | MAPE/MAE/RMSE, feature importance bar chart, loss curves, гіперпараметри. |

Dashboard викликає FastAPI через `httpx` (HTTP клієнт).

---

## 8. Розгортання (3 варіанти)

### 8.1 Локальний (Docker Compose) -- основний
```yaml
services:
  api:       # FastAPI, порт 8000
  dashboard: # Streamlit, порт 8501
  mlflow:    # MLflow UI, порт 5000
```
Запуск: `docker compose up --build`

### 8.2 AWS
```
S3 (дані/моделі) -> SageMaker (навчання) -> ECR+ECS Fargate (контейнери)
                                              -> ALB (балансувач)
CloudWatch (логи), RDS (PostgreSQL)
```
Примітка: SageMaker не обов'язковий для 119K рядків -- навчання на CPU ~5-15 хв. Виправданий для production з регулярним перенавчанням.

### 8.3 Безкоштовний (Streamlit Cloud + Render)
- **Streamlit Cloud:** автодеплой з GitHub, безкоштовно для публічних репо (1GB RAM)
- **Render.com (free):** FastAPI backend, 750 годин/місяць, засинає через 15 хв бездіяльності
- Обмеження: попередньо навчена модель в репо, SQLite, без GPU

---

## 9. Фази реалізації (6-8 тижнів)

### Фаза 1: Фундамент (тижні 1-2)
- Структура проекту, конфігурація, залежності
- Завантаження даних + EDA notebook
- Preprocessing + Feature Engineering
- Тести для preprocessing

### Фаза 2: ML Pipeline (тижні 3-4)
- Агрегація до daily + sliding windows
- RF Feature Selection + importance plot
- SARIMA baseline (MAPE ~21%)
- LSTM навчання + MLflow tracking
- Evaluation: порівняння LSTM vs SARIMA

### Фаза 3: Оптимізація та API (тижні 5-6)
- Модуль pricing (scipy SLSQP)
- FastAPI ендпоінти
- Збереження/завантаження моделі
- Тести API

### Фаза 4: Dashboard (тижні 6-7)
- 5 сторінок Streamlit
- Підключення до FastAPI
- Інтерактивні елементи

### Фаза 5: Розгортання (тижні 7-8)
- Docker Compose (локальний)
- Опціонально: Streamlit Cloud + Render
- README, фінальне тестування

---

## 10. Ключові залежності

```
pandas>=2.0, numpy>=1.24, scikit-learn>=1.3
tensorflow>=2.15, statsmodels>=0.14
mlflow>=2.10, scipy>=1.12
fastapi>=0.110, uvicorn>=0.27, httpx>=0.27
streamlit>=1.30, plotly>=5.18
pydantic>=2.5, pydantic-settings>=2.1, joblib>=1.3
```

---

## 11. Ризики та мітигація

| Ризик | Мітигація |
|-------|-----------|
| LSTM MAPE > 14.2% | Grid search гіперпараметрів; Bidirectional LSTM; збільшити window_size |
| Мало даних (~756 вікон) | Агрегація по обох готелях; зменшення window до 14; data augmentation |
| Overfitting LSTM | Dropout, EarlyStopping, L2 reg; моніторинг train vs val loss |
| scipy не зходиться | Перевірити bounds; спробувати trust-constr; спростити demand function |

---

## 12. Верифікація

1. **ML Pipeline:** `python scripts/train_pipeline.py` -- має завершитись без помилок, SARIMA MAPE ~21%, LSTM MAPE <15%
2. **MLflow UI:** `mlflow ui` -> перевірити логування метрик та артефактів
3. **API:** `curl http://localhost:8000/health` -> status: healthy
4. **Dashboard:** `streamlit run src/dashboard/app.py` -> всі 5 сторінок працюють
5. **Docker:** `docker compose up --build` -> API (8000) + Streamlit (8501) + MLflow (5000) доступні
6. **Тести:** `pytest tests/ -v` -> >90% passed
