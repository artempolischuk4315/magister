"""
Random Forest Feature Selection.

Відповідно до тези: RF використовується для відбору найважливіших ознак,
які потім подаються на вхід LSTM. Це знижує "шум" і покращує MAPE.

Простими словами:
- Random Forest -- це 200 "дерев рішень", кожне з яких голосує,
  які ознаки найважливіші для прогнозу попиту.
- Ми залишаємо тільки top-12 ознак (з 25+), щоб LSTM
  працював з найінформативнішими даними.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import cross_val_score
import mlflow


def select_features_rf(
    X: pd.DataFrame,
    y: pd.Series,
    max_features: int = 12,
    n_estimators: int = 200,
    random_state: int = 42,
) -> tuple[list[str], pd.DataFrame, RandomForestRegressor]:
    """
    Відбір ознак за допомогою Random Forest.

    Алгоритм:
    1. Навчити RandomForestRegressor на всіх ознаках
    2. Отримати feature_importances_ (важливість кожної ознаки)
    3. Відібрати top max_features ознак
    4. Зробити cross-validation для валідації

    Параметри:
        X: DataFrame з ознаками (daily aggregated)
        y: Series з цільовою змінною (demand)
        max_features: максимум ознак для відбору
        n_estimators: кількість дерев у RF

    Повертає:
        selected_names: список назв відібраних ознак
        importance_df: DataFrame з усіма ознаками та їх важливістю
        model: навчений RF
    """
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=15,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)

    # Feature importances (важливість кожної ознаки)
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    # Відбір top-N ознак
    selector = SelectFromModel(
        rf,
        max_features=max_features,
        threshold=-np.inf,  # Використовуємо тільки max_features як критерій
    )
    selector.fit(X, y)

    mask = selector.get_support()
    selected_names = X.columns[mask].tolist()

    # Cross-validation для оцінки якості відбору
    cv_scores = cross_val_score(
        rf, X[selected_names], y, cv=5, scoring="neg_mean_absolute_error"
    )

    # Логування в MLflow
    mlflow.log_param("rf_n_estimators", n_estimators)
    mlflow.log_param("rf_max_features", max_features)
    mlflow.log_param("selected_features", selected_names)
    mlflow.log_param("num_selected_features", len(selected_names))
    mlflow.log_metric("rf_cv_mae_mean", -cv_scores.mean())
    mlflow.log_metric("rf_cv_mae_std", cv_scores.std())

    return selected_names, importance_df, rf
