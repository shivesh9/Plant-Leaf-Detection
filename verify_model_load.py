import tensorflow as tf
import os
import sys

MODEL_PATH = 'd:/CODING/Pdisease/models/plant_disease_model.h5'

class FixedInputLayer(tf.keras.layers.InputLayer):
    def __init__(self, batch_shape=None, **kwargs):
        if batch_shape is not None:
            kwargs['batch_input_shape'] = batch_shape
        super(FixedInputLayer, self).__init__(**kwargs)

class DTypePolicy(tf.keras.mixed_precision.Policy):
    def __init__(self, name, **kwargs):
        print(f"DEBUG: DTypePolicy init called with name={name}, kwargs={kwargs}")
        super(DTypePolicy, self).__init__(name, **kwargs)
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)
    
    def get_config(self):
        return {'name': self.name}

try:
    model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'InputLayer': FixedInputLayer, 'DTypePolicy': DTypePolicy}, compile=False)
    print("SUCCESS: Model loaded successfully.")
except Exception as e:
    print(f"FAILURE: Model loading failed. Error: {e}")
    sys.exit(1)
