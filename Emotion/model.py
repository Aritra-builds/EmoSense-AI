import numpy as np
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential


def _build_emotion_model():
    """Rebuild the exact 4-layer CNN architecture matching model_weights.h5."""
    model = Sequential([
        Input(shape=(48, 48, 1)),

        Conv2D(64, (3, 3), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(128, (5, 5), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(256, (3, 3), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(512, (3, 3), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Flatten(),

        Dense(256),
        BatchNormalization(),
        Activation("relu"),
        Dropout(0.25),

        Dense(512),
        BatchNormalization(),
        Activation("relu"),
        Dropout(0.25),

        Dense(7, activation="softmax"),
    ])
    return model


class ERModel:
    EMOTIONS_LIST = [
        "Angry",
        "Disgust",
        "Fear",
        "Happy",
        "Neutral",
        "Sad",
        "Surprise",
    ]

    def __init__(self, model_json_file, model_weights_file):
        # Rebuild architecture cleanly for Keras 3 compatibility and load legacy weights
        self.loaded_model = _build_emotion_model()
        self.loaded_model.load_weights(model_weights_file)

    def predict_emotion_probs(self, img):
        """Return (label, confidence_percent, {emotion: percent}) for a (1, 48, 48, 1) input."""
        preds = self.loaded_model.predict(img, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        label = self.EMOTIONS_LIST[top_idx]
        confidence = round(float(preds[top_idx]) * 100.0, 1)
        probs = {
            emotion: round(float(score) * 100.0, 1)
            for emotion, score in zip(self.EMOTIONS_LIST, preds)
        }
        return label, confidence, probs

    def predict_emotion(self, img):
        label, _, _ = self.predict_emotion_probs(img)
        return label
