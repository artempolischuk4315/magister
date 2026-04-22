"""
LSTM модель для прогнозування попиту.

Гібридний підхід з тези: RF (відбір ознак) -> LSTM (прогнозування часового ряду).

Простими словами:
- LSTM -- це нейромережа з "пам'яттю"
- Вона дивиться на 30 днів в минуле (window_size)
- І передбачує попит на 7 днів вперед (horizon)
- Завдяки "пам'яті" вона розуміє сезонні патерни
  (наприклад, що влітку попит вищий)
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from dataclasses import dataclass
import mlflow
import mlflow.keras


@dataclass
class LSTMConfig:
    """Конфігурація LSTM моделі."""

    window_size: int = 30       # Скільки днів дивимось назад
    horizon: int = 7            # Скільки днів прогнозуємо вперед
    n_features: int = 10        # Кількість ознак (після RF відбору)
    lstm_units_1: int = 64      # Нейронів у першому LSTM шарі
    lstm_units_2: int = 32      # Нейронів у другому LSTM шарі
    dense_units: int = 32       # Нейронів у Dense шарі
    dropout_rate: float = 0.3   # Dropout (захист від перенавчання)
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 150           # Максимум епох навчання
    patience: int = 20          # EarlyStopping: зупинка, якщо немає покращення
    bidirectional: bool = True  # Bidirectional LSTM (контекст з обох сторін)
    loss: str = "mse"           # Функція втрат: "mse", "huber", "mae", "quantile"
    huber_delta: float = 0.3    # Delta для Huber loss
    quantile_tau: float = 0.5   # Tau для quantile (pinball) loss; 0.5 = медіанна регресія


def build_lstm_model(config: LSTMConfig) -> keras.Model:
    """
    Побудова LSTM моделі.

    Архітектура (2 шари Bidirectional LSTM з dropout та L2):
        Input(window_size, n_features)
        -> Bidirectional(LSTM(64, L2))       # Перший шар: контекст з обох сторін
        -> Dropout(0.3)                       # Посилена регуляризація
        -> Bidirectional(LSTM(32, L2))       # Другий шар: тонші патерни
        -> Dropout(0.3)
        -> Dense(32, relu)                   # Нелінійне перетворення
        -> Dense(horizon)                    # Вихід: прогноз на N днів

    Чому Bidirectional:
    - Модель бачить контекст з обох сторін часового вікна
    - Краще вловлює сезонні патерни у середині вікна
    - Подвоює кількість параметрів, але L2 + Dropout компенсують overfitting
    """
    l2_reg = keras.regularizers.l2(1e-4)

    lstm_1 = layers.LSTM(
        config.lstm_units_1,
        return_sequences=True,
        kernel_regularizer=l2_reg,
    )
    lstm_2 = layers.LSTM(
        config.lstm_units_2,
        return_sequences=False,
        kernel_regularizer=l2_reg,
    )

    model_layers = [
        layers.Input(shape=(config.window_size, config.n_features)),
    ]

    if config.bidirectional:
        model_layers.append(layers.Bidirectional(lstm_1))
    else:
        model_layers.append(lstm_1)
    model_layers.append(layers.Dropout(config.dropout_rate))

    if config.bidirectional:
        model_layers.append(layers.Bidirectional(lstm_2))
    else:
        model_layers.append(lstm_2)
    model_layers.append(layers.Dropout(config.dropout_rate))

    model_layers.extend([
        layers.Dense(config.dense_units, activation="relu"),
        layers.Dense(config.horizon),
    ])

    model = keras.Sequential(model_layers)

    optimizer = keras.optimizers.Adam(learning_rate=config.learning_rate)

    # Вибір функції втрат
    if config.loss == "huber":
        loss_fn = keras.losses.Huber(delta=config.huber_delta)
    elif config.loss == "mae":
        loss_fn = "mae"
    elif config.loss == "quantile":
        tau = config.quantile_tau
        def pinball_loss(y_true, y_pred):
            err = y_true - y_pred
            return tf.reduce_mean(tf.maximum(tau * err, (tau - 1) * err))
        loss_fn = pinball_loss
    else:
        loss_fn = "mse"

    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["mae"])

    return model


def train_lstm(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: LSTMConfig,
) -> keras.callbacks.History:
    """
    Навчання LSTM з автоматичною зупинкою та логуванням.

    Callbacks:
    - EarlyStopping: зупиняє навчання, якщо val_loss не покращується
      протягом patience епох. Повертає ваги найкращої епохи.
    - ReduceLROnPlateau: зменшує learning rate вдвічі, якщо
      модель "застрягла" (val_loss не падає 7 епох).
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # MLflow autolog: автоматично записує метрики кожної епохи
    mlflow.keras.autolog(log_models=True)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    return history
