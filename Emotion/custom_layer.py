import keras
from keras import layers


# Example of a custom layer
class MyCustomLayer(layers.Layer):

    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units))

    def call(self, inputs):
        return keras.ops.matmul(inputs, self.w)

    # Crucial for loading from JSON:
    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config
