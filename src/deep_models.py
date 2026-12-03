'''Deep learning sequence architectures for 13-year univariate stock index forecasting:
LSTM, Bidirectional LSTM, 1D-CNN, Simple RNN, and GRU.
'''

from typing import Tuple


def build_sequence_model(arch: str, input_shape: Tuple[int, int]):
    '''Build and compile a Keras sequence forecasting model.'''
    import tensorflow as tf
    from tensorflow.keras import layers, models

    arch_key = arch.lower()
    inp = layers.Input(shape=input_shape)

    if arch_key == "lstm":
        x = layers.LSTM(64, return_sequences=True)(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(32)(x)
    elif arch_key == "bilstm":
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.Bidirectional(layers.LSTM(32))(x)
    elif arch_key == "cnn":
        x = layers.Conv1D(filters=64, kernel_size=3, activation="relu", padding="causal")(inp)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Conv1D(filters=32, kernel_size=3, activation="relu")(x)
        x = layers.GlobalAveragePooling1D()(x)
    elif arch_key == "rnn":
        x = layers.SimpleRNN(64, return_sequences=True)(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.SimpleRNN(32)(x)
    elif arch_key == "gru":
        x = layers.GRU(64, return_sequences=True)(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.GRU(32)(x)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(1)(x)
    model = models.Model(inputs=inp, outputs=out, name=f"stock_{arch_key}")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model
