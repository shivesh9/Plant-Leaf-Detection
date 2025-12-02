import tensorflow as tf
from tensorflow.keras import models, layers
import matplotlib.pyplot as plt
import os
import argparse
from data_loader import load_data
from model import create_model

# Parameters
IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 50

def train(epochs=EPOCHS):
    train_ds, val_ds, test_ds, class_names = load_data()
    
    input_shape = (IMG_SIZE, IMG_SIZE)
    n_classes = len(class_names)
    
    model = create_model(input_shape, n_classes)
    
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )
    
    history = model.fit(
        train_ds,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=1,
        validation_data=val_ds
    )
    
    scores = model.evaluate(test_ds)
    print(f"Test Accuracy: {scores[1]}")
    
    # Save Model
    model_dir = 'd:/CODING/Pdisease/models'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    model.save(os.path.join(model_dir, 'plant_disease_model.h5'))
    print(f"Model saved to {model_dir}/plant_disease_model.h5")
    
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Number of epochs to train')
    args = parser.parse_args()
    
    train(epochs=args.epochs)
