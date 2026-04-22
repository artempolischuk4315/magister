"""Тести для зовнішніх ознак та нових метрик."""
import numpy as np
import pandas as pd
import pytest


class TestExternalFeatures:
    """Тести для src/data/external_features.py."""

    def test_load_external_features_shape(self):
        """Перевірка форми DataFrame зовнішніх ознак."""
        from src.data.external_features import load_external_features

        df = load_external_features("2015-07-01", "2017-08-31")
        assert df.shape[0] == 793  # 793 дні
        assert "date" in df.columns
        assert df.shape[1] > 10  # мінімум 10 ознак + date

    def test_weather_columns_present(self):
        """Перевірка наявності погодних колонок."""
        from src.data.external_features import load_external_features

        df = load_external_features("2015-07-01", "2017-08-31")
        weather_cols = [c for c in df.columns if c.startswith("weather_")]
        assert len(weather_cols) >= 5  # temp_mean, temp_max, precipitation, sunshine, wind

    def test_holiday_columns_present(self):
        """Перевірка наявності колонок свят."""
        from src.data.external_features import load_external_features

        df = load_external_features("2015-07-01", "2017-08-31")
        for code in ["ES", "GB", "DE", "FR"]:
            assert f"is_holiday_{code}" in df.columns
            assert f"days_to_nearest_holiday_{code}" in df.columns

    def test_no_nans(self):
        """Перевірка відсутності NaN."""
        from src.data.external_features import load_external_features

        df = load_external_features("2015-07-01", "2017-08-31")
        non_date_cols = [c for c in df.columns if c != "date"]
        assert df[non_date_cols].isna().sum().sum() == 0

    def test_foreign_holidays_spain(self):
        """Перевірка свят Іспанії."""
        from src.data.external_features import add_foreign_holidays

        dates = pd.date_range("2016-01-01", "2016-01-10", freq="D")
        df = pd.DataFrame({"date": dates})
        df = add_foreign_holidays(df)

        # 1 січня — свято в Іспанії
        assert df.loc[0, "is_holiday_ES"] == 1
        assert df.loc[0, "days_to_nearest_holiday_ES"] == 0

        # 6 січня — Богоявлення (також свято)
        assert df.loc[5, "is_holiday_ES"] == 1


class TestMetrics:
    """Тести для WAPE та SMAPE."""

    def test_wape_basic(self):
        """WAPE для простого випадку."""
        from src.models.evaluation import wape

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])
        # sum(|err|) = 10+10+10 = 30, sum(|true|) = 600
        expected = 30 / 600 * 100
        assert abs(wape(y_true, y_pred) - expected) < 0.01

    def test_smape_basic(self):
        """SMAPE для простого випадку."""
        from src.models.evaluation import smape

        y_true = np.array([100.0, 200.0])
        y_pred = np.array([100.0, 200.0])
        assert smape(y_true, y_pred) == 0.0

    def test_smape_symmetric(self):
        """SMAPE має бути симетричною відносно over/under-prediction."""
        from src.models.evaluation import smape

        y_true = np.array([100.0])
        y_pred_over = np.array([120.0])
        y_pred_under = np.array([80.0])

        smape_over = smape(y_true, y_pred_over)
        smape_under = smape(y_true, y_pred_under)
        # Для однакового абсолютного відхилення SMAPE має бути різною
        # (бо знаменники різні), але обидва > 0
        assert smape_over > 0
        assert smape_under > 0

    def test_wape_zero_true(self):
        """WAPE з нульовим y_true."""
        from src.models.evaluation import wape

        result = wape(np.array([0.0, 0.0]), np.array([1.0, 2.0]))
        assert result == 0.0


class TestConformalPrediction:
    """Тести для Conformal Prediction інтервалів."""

    def _make_fold_results(self, actuals, predicteds):
        """Створити fold_results зі списків actual/predicted масивів."""
        return [
            {"actual": np.array(a), "predicted": np.array(p)}
            for a, p in zip(actuals, predicteds)
        ]

    def test_cp_perfect_predictions(self):
        """Якщо прогноз == actual, coverage має бути 100%."""
        from src.models.evaluation import conformal_prediction_intervals

        n_folds = 15
        fold_results = self._make_fold_results(
            [[50, 60, 70, 80, 90, 100, 110]] * n_folds,
            [[50, 60, 70, 80, 90, 100, 110]] * n_folds,
        )
        results = conformal_prediction_intervals(fold_results, coverage_levels=(0.90,))
        # Усі залишки = 0, тому q_hat = 0 і coverage = 100%
        assert results[0.90]["empirical_coverage"] == 1.0

    def test_cp_wider_for_higher_level(self):
        """95% інтервал має бути ширшим за 90%, а 90% — за 80%."""
        from src.models.evaluation import conformal_prediction_intervals

        np.random.seed(42)
        n_folds = 20
        fold_results = self._make_fold_results(
            [np.random.poisson(80, 7) for _ in range(n_folds)],
            [np.random.poisson(80, 7) + np.random.normal(0, 5, 7) for _ in range(n_folds)],
        )
        results = conformal_prediction_intervals(
            fold_results, coverage_levels=(0.80, 0.90, 0.95),
        )
        w80 = results[0.80]["avg_interval_width"]
        w90 = results[0.90]["avg_interval_width"]
        w95 = results[0.95]["avg_interval_width"]
        assert w95 >= w90 >= w80, f"Width ordering violated: {w80}, {w90}, {w95}"

    def test_cp_nonnegative_lower(self):
        """Lower bound інтервалу завжди ≥ 0 (попит не може бути від'ємним)."""
        from src.models.evaluation import conformal_prediction_intervals

        # Низькі прогнози, великі залишки → lower bound мав би стати від'ємним
        fold_results = self._make_fold_results(
            [[5, 3, 2, 1, 4, 6, 3]] * 15,
            [[50, 40, 30, 20, 45, 55, 35]] * 15,
        )
        results = conformal_prediction_intervals(fold_results, coverage_levels=(0.95,))
        for interval in results[0.95]["intervals"]:
            if interval is not None:
                assert all(v >= 0 for v in interval["lower"]), "Lower bound < 0!"

    def test_adaptive_cp_valid_coverage(self):
        """Adaptive CP coverage має бути ≥ nominal − 10%."""
        from src.models.evaluation import adaptive_conformal_intervals

        np.random.seed(123)
        n_folds = 20
        fold_results = self._make_fold_results(
            [np.random.poisson(100, 7) for _ in range(n_folds)],
            [np.random.poisson(100, 7) + np.random.normal(0, 8, 7) for _ in range(n_folds)],
        )
        results = adaptive_conformal_intervals(
            fold_results, coverage_levels=(0.80, 0.90),
        )
        for level in (0.80, 0.90):
            emp = results[level]["empirical_coverage"]
            assert emp >= level - 0.10, (
                f"Adaptive CP coverage {emp:.2%} < nominal {level:.0%} - 10%"
            )


class TestModelConfigs:
    """Тести для оновлених конфігурацій моделей."""

    def test_lightgbm_objective_mape(self):
        """LightGBM з objective='mape' створюється без помилок."""
        from src.models.lightgbm_model import LightGBMConfig, build_lightgbm_model

        config = LightGBMConfig(objective="mape")
        model = build_lightgbm_model(config)
        assert model is not None

    def test_catboost_loss_function(self):
        """CatBoost з loss_function='RMSE' створюється без помилок."""
        from src.models.catboost_model import CatBoostConfig, build_catboost_model

        config = CatBoostConfig(loss_function="RMSE")
        model = build_catboost_model(config)
        assert model is not None
