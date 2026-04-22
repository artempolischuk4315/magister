"""
Головна сторінка Streamlit Dashboard.

Запуск: streamlit run src/dashboard/app.py
   або: make dashboard
"""
import streamlit as st

st.set_page_config(
    page_title="Hotel Dynamic Management",
    page_icon="\U0001f3e8",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Система динамічного керування завантаженістю готельного комплексу")

st.markdown("""
### Модулі системи

Оберіть сторінку в бічному меню:

1. **Огляд KPI** -- ключові показники ефективності (Occupancy, ADR, RevPAR)
2. **Прогноз попиту** -- MPT6 Ensemble прогнозування на 7-30 днів
3. **Оптимізація цін** -- динамічне ціноутворення за стратегією Open Pricing
4. **Аналітика** -- сегментація ринку, канали бронювання, сезонність
5. **Модель** -- порівняння 6 моделей, ваги MPT, feature importance

---

### Архітектура системи (Two-Tier)

```
Tier 1 (7 днів + OTB):  MAPE ~6%
  OTB features -> CatBoost + LightGBM (MPT ваги) -> Прогноз

Tier 2 (до 30 днів):    MAPE ~19%
  Дані бронювань -> RF Feature Selection
    -> 6 моделей (SARIMAX, ETS, LightGBM, CatBoost, LSTM, STL+LightGBM)
    -> MPT Ensemble -> Оптимізація цін (SLSQP) -> Рекомендації
```

**MPT6 Ensemble:** 6 моделей зважуються за Modern Portfolio Theory
для мінімізації дисперсії помилок прогнозу.
""")

# Перевірка підключення до API
st.sidebar.markdown("### Налаштування")
api_url = st.sidebar.text_input("API URL", value="http://localhost:8000")
st.session_state["api_url"] = api_url

try:
    import httpx

    response = httpx.get(f"{api_url}/health", timeout=5.0)
    if response.status_code == 200:
        data = response.json()
        if data.get("ensemble_loaded"):
            otb_status = "Так" if data.get("otb_available") else "Ні"
            st.sidebar.success(
                f"MPT6 Ensemble v{data['model_version']}, "
                f"{data.get('ensemble_models', 6)} моделей, OTB: {otb_status}"
            )
            st.sidebar.caption(
                f"Tier 1: {data.get('tier1_mape', '?')}% MAPE | "
                f"Tier 2: {data.get('tier2_mape', '?')}% MAPE"
            )
        elif data["model_loaded"]:
            st.sidebar.success(f"API: {data['status']}, модель v{data['model_version']}")
        else:
            st.sidebar.warning("API працює, але модель не завантажена")
    else:
        st.sidebar.error(f"API повернув статус {response.status_code}")
except Exception:
    st.sidebar.info("API недоступний. Деякі функції працюватимуть з локальними даними.")
