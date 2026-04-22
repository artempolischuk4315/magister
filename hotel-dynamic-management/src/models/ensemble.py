"""
MPT6 Ensemble Predictor для production API.

Two-Tier архітектура:
- Tier 1 (horizon ≤ 7 + OTB): ~6% MAPE — CatBoost + LightGBM домінують
- Tier 2 (horizon > 7 або без OTB): ~19% MAPE — всі 6 моделей

Моделі: SARIMAX, ETS, LightGBM, CatBoost, LSTM, STL+LightGBM
Зважування: Modern Portfolio Theory (мінімізація дисперсії помилок)
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class EnsemblePredictor:
    """Production-ready MPT6 ансамбль з 6 моделей."""

    MODEL_NAMES = ["SARIMAX", "ETS", "LightGBM", "CatBoost", "LSTM+RC", "STL+LightGBM"]

    def __init__(self):
        self.metadata: dict = {}
        self.models: dict = {}
        self.scaler = None
        self.stl_seasonal: np.ndarray | None = None
        self.loaded = False

    @classmethod
    def load(cls, ensemble_dir: Path) -> "EnsemblePredictor":
        """
        Завантажує 6 моделей + ваги + scaler з models/ensemble/.

        Очікувані файли:
            ensemble_metadata.json, sarimax_params.json, ets_params.json,
            lightgbm_model.joblib, catboost_model.joblib, lstm_model.keras,
            stl_lgbm_model.joblib, stl_seasonal.npy, scaler.joblib
        """
        instance = cls()
        ensemble_dir = Path(ensemble_dir)

        # Metadata
        meta_path = ensemble_dir / "ensemble_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata не знайдено: {meta_path}")
        with open(meta_path) as f:
            instance.metadata = json.load(f)

        # Scaler (для LSTM)
        scaler_path = ensemble_dir / "scaler.joblib"
        if scaler_path.exists():
            instance.scaler = joblib.load(scaler_path)

        # SARIMAX params (order, seasonal_order, params fitted on full data)
        sarimax_path = ensemble_dir / "sarimax_params.json"
        if sarimax_path.exists():
            with open(sarimax_path) as f:
                instance.models["sarimax_params"] = json.load(f)

        # ETS params
        ets_path = ensemble_dir / "ets_params.json"
        if ets_path.exists():
            with open(ets_path) as f:
                instance.models["ets_params"] = json.load(f)

        # LightGBM
        lgbm_path = ensemble_dir / "lightgbm_model.joblib"
        if lgbm_path.exists():
            instance.models["lightgbm"] = joblib.load(lgbm_path)

        # CatBoost
        catboost_path = ensemble_dir / "catboost_model.joblib"
        if catboost_path.exists():
            instance.models["catboost"] = joblib.load(catboost_path)

        # LSTM
        lstm_path = ensemble_dir / "lstm_model.keras"
        if lstm_path.exists():
            import tensorflow as tf
            instance.models["lstm"] = tf.keras.models.load_model(str(lstm_path))

        # STL + LightGBM
        stl_lgbm_path = ensemble_dir / "stl_lgbm_model.joblib"
        if stl_lgbm_path.exists():
            instance.models["stl_lgbm"] = joblib.load(stl_lgbm_path)

        stl_seasonal_path = ensemble_dir / "stl_seasonal.npy"
        if stl_seasonal_path.exists():
            instance.stl_seasonal = np.load(stl_seasonal_path)

        n_loaded = sum(1 for k in ["lightgbm", "catboost", "lstm", "stl_lgbm"]
                       if k in instance.models)
        n_loaded += 1 if "sarimax_params" in instance.models else 0
        n_loaded += 1 if "ets_params" in instance.models else 0

        print(f"EnsemblePredictor: {n_loaded}/6 моделей завантажено з {ensemble_dir}")
        instance.loaded = True
        return instance

    def predict(
        self,
        daily: pd.DataFrame,
        horizon: int = 7,
        otb_available: bool = False,
    ) -> dict:
        """
        Прогноз попиту через MPT6 ансамбль.

        Tier 1 (horizon ≤ 7 + OTB): ~6% MAPE
        Tier 2 (horizon > 7 або без OTB): ~19% MAPE

        Параметри:
            daily: DataFrame з щоденними даними (повний, з feature engineering)
            horizon: горизонт прогнозу (1-30)
            otb_available: чи є OTB ознаки в daily

        Повертає:
            dict: predicted_demand, tier_used, model_weights,
                  per_model_predictions, confidence_lower, confidence_upper
        """
        tier = 1 if (horizon <= 7 and otb_available) else 2
        tier_key = "tier1" if tier == 1 else "tier2"
        weights_dict = self.metadata.get(tier_key, {}).get("weights", {})

        # Отримуємо прогнози від кожної моделі
        per_model = {}
        demand_series = daily["demand"].values.astype(float)

        per_model["SARIMAX"] = self._predict_sarimax(daily, horizon)
        per_model["ETS"] = self._predict_ets(demand_series, horizon)
        per_model["LightGBM"] = self._predict_tabular(
            daily, horizon, model_key="lightgbm"
        )
        per_model["CatBoost"] = self._predict_tabular(
            daily, horizon, model_key="catboost"
        )
        per_model["LSTM+RC"] = self._predict_lstm(daily, horizon)
        per_model["STL+LightGBM"] = self._predict_stl_lgbm(
            daily, demand_series, horizon
        )

        # MPT-зважений прогноз
        ensemble_pred = np.zeros(horizon, dtype=float)
        total_weight = 0.0
        active_weights = {}

        for name in self.MODEL_NAMES:
            w = weights_dict.get(name, 0.0)
            pred = per_model.get(name)
            if pred is not None and w > 1e-8:
                pred = np.asarray(pred, dtype=float)[:horizon]
                if len(pred) < horizon:
                    # Тайлимо до потрібного горизонту
                    pred = np.tile(pred, (horizon // len(pred)) + 1)[:horizon]
                ensemble_pred += w * pred
                total_weight += w
                active_weights[name] = float(w)

        # Нормалізація (якщо не всі моделі доступні)
        if total_weight > 0 and abs(total_weight - 1.0) > 0.01:
            ensemble_pred /= total_weight
            active_weights = {k: v / total_weight for k, v in active_weights.items()}

        ensemble_pred = np.maximum(ensemble_pred, 0)

        # Confidence intervals (Adaptive CP з metadata або fallback 10%)
        ci = self.metadata.get(tier_key, {}).get("confidence_interval", {})
        ci_width = ci.get("avg_width", None)
        if ci_width is not None:
            margin = np.full(horizon, ci_width / 2)
        else:
            margin = ensemble_pred * 0.10

        return {
            "predicted_demand": ensemble_pred.tolist(),
            "tier_used": tier,
            "model_weights": active_weights,
            "per_model_predictions": {
                k: v.tolist() if v is not None else None
                for k, v in per_model.items()
            },
            "confidence_lower": np.maximum(ensemble_pred - margin, 0).tolist(),
            "confidence_upper": (ensemble_pred + margin).tolist(),
        }

    def _predict_sarimax(self, daily: pd.DataFrame, horizon: int) -> np.ndarray | None:
        """SARIMAX(1,1,1)(1,1,1,7) forecast."""
        params = self.models.get("sarimax_params")
        if params is None:
            return None

        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            demand = daily["demand"].values.astype(float)
            exog_cols = ["is_holiday", "days_to_next_holiday", "days_after_holiday"]
            available_exog = [c for c in exog_cols if c in daily.columns]
            exog = daily[available_exog].values.astype(float) if available_exog else None

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    demand,
                    exog=exog,
                    order=tuple(params["order"]),
                    seasonal_order=tuple(params["seasonal_order"]),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                result = model.fit(disp=False, maxiter=200)

                # Для forecast потрібен future exog — повторюємо останній тиждень
                if exog is not None:
                    future_exog = np.tile(exog[-7:], ((horizon // 7) + 1, 1))[:horizon]
                else:
                    future_exog = None

                pred = result.forecast(steps=horizon, exog=future_exog)
                return np.maximum(pred, 0)
        except Exception:
            return self._fallback_naive(daily, horizon)

    def _predict_ets(self, demand_series: np.ndarray, horizon: int) -> np.ndarray | None:
        """ETS (Holt-Winters) additive forecast."""
        if "ets_params" not in self.models:
            return None

        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ExponentialSmoothing(
                    demand_series,
                    seasonal_periods=7,
                    trend="add",
                    seasonal="add",
                    damped_trend=True,
                    initialization_method="estimated",
                )
                result = model.fit(optimized=True)
                pred = result.forecast(horizon)
                return np.maximum(pred, 0)
        except Exception:
            return self._fallback_naive_from_series(demand_series, horizon)

    def _predict_tabular(
        self, daily: pd.DataFrame, horizon: int, model_key: str
    ) -> np.ndarray | None:
        """LightGBM або CatBoost (MultiOutputRegressor) predict."""
        model = self.models.get(model_key)
        if model is None:
            return None

        feature_cols = self.metadata.get("tabular_feature_cols", [])
        available = [c for c in feature_cols if c in daily.columns]
        if not available:
            return None

        try:
            # Останній рядок daily як вхід
            X = daily[available].iloc[-1:].values.astype(float)
            pred = model.predict(X).flatten()
            # Якщо model horizon < requested horizon — тайлимо
            if len(pred) < horizon:
                pred = np.tile(pred, (horizon // len(pred)) + 1)[:horizon]
            return np.maximum(pred[:horizon], 0)
        except Exception:
            return None

    def _predict_lstm(self, daily: pd.DataFrame, horizon: int) -> np.ndarray | None:
        """LSTM forecast з inverse scaling."""
        model = self.models.get("lstm")
        if model is None or self.scaler is None:
            return None

        lstm_cols = self.metadata.get("lstm_cols", [])
        available = [c for c in lstm_cols if c in daily.columns]
        if len(available) != len(lstm_cols):
            return None

        window_size = self.metadata.get("window_size", 14)

        try:
            recent = daily[lstm_cols].values[-window_size:].astype(float)
            recent_scaled = self.scaler.transform(recent)
            X_input = recent_scaled.reshape(1, window_size, len(lstm_cols))
            pred_scaled = model.predict(X_input, verbose=0)[0]

            # Inverse scale (demand = колонка 0)
            n_features = len(lstm_cols)
            dummy = np.zeros((len(pred_scaled), n_features))
            dummy[:, 0] = pred_scaled
            pred = self.scaler.inverse_transform(dummy)[:, 0]

            if len(pred) < horizon:
                pred = np.tile(pred, (horizon // len(pred)) + 1)[:horizon]
            return np.maximum(pred[:horizon], 0)
        except Exception:
            return None

    def _predict_stl_lgbm(
        self, daily: pd.DataFrame, demand_series: np.ndarray, horizon: int
    ) -> np.ndarray | None:
        """STL seasonal + LightGBM deseasonalized forecast."""
        model = self.models.get("stl_lgbm")
        if model is None:
            return None

        feature_cols = self.metadata.get("tabular_feature_cols", [])
        available = [c for c in feature_cols if c in daily.columns]
        if not available:
            return None

        try:
            # Seasonal forecast: тайлимо збережений тижневий паттерн
            if self.stl_seasonal is not None:
                seasonal_week = self.stl_seasonal[-7:]
            else:
                # Fallback: останній тиждень seasonal з STL online
                from statsmodels.tsa.seasonal import STL
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    stl = STL(demand_series, period=7, robust=True)
                    stl_result = stl.fit()
                    seasonal_week = stl_result.seasonal[-7:]

            seasonal_forecast = np.tile(seasonal_week, (horizon // 7) + 1)[:horizon]

            # LightGBM deseasonalized prediction
            X = daily[available].iloc[-1:].values.astype(float)
            pred_deseasonal = model.predict(X).flatten()
            if len(pred_deseasonal) < horizon:
                pred_deseasonal = np.tile(
                    pred_deseasonal, (horizon // len(pred_deseasonal)) + 1
                )[:horizon]

            pred = seasonal_forecast + pred_deseasonal[:horizon]
            return np.maximum(pred, 0)
        except Exception:
            return None

    @staticmethod
    def _fallback_naive(daily: pd.DataFrame, horizon: int) -> np.ndarray:
        """Seasonal naive fallback: повтор останнього тижня."""
        demand = daily["demand"].values.astype(float)
        last_week = demand[-7:]
        return np.tile(last_week, (horizon // 7) + 1)[:horizon]

    @staticmethod
    def _fallback_naive_from_series(demand: np.ndarray, horizon: int) -> np.ndarray:
        last_week = demand[-7:]
        return np.tile(last_week, (horizon // 7) + 1)[:horizon]
