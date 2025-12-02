import tensorflow as tf
from tensorflow.keras import models, layers

def create_model(input_shape, n_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape + (3,),
        include_top=False,
        weights='imagenet'
    )
    
    base_model.trainable = False 
    
    model = models.Sequential([
        layers.Resizing(input_shape[0], input_shape[1]),
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.Rescaling(1./127.5, offset=-1),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(n_classes, activation='softmax')
    ])
    
    model.build(input_shape=(None,) + input_shape + (3,))
    return model
