import tensorflow as tf
import os
import matplotlib.pyplot as plt

# Dataset Path
DATASET_DIR = 'd:/CODING/Pdisease/PlantVillage'

# Parameters
IMG_SIZE = 256
BATCH_SIZE = 16
CHANNELS = 3
EPOCHS = 50

def get_dataset_partitions_tf(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=100):
    assert (train_split + test_split + val_split) == 1
    
    ds_size = len(ds)
    
    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=12)
    
    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)
    
    train_ds = ds.take(train_size)    
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size).skip(val_size)
    
    return train_ds, val_ds, test_ds

def load_data():
    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        DATASET_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE
    )
    
    class_names = dataset.class_names
    print(f"Class Names: {class_names}")
    
    train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)
    
    # Shuffle and Prefetch (Removed cache to prevent OOM on large dataset)
    train_ds = train_ds.shuffle(100).prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds, test_ds, class_names

if __name__ == "__main__":
    train_ds, val_ds, test_ds, class_names = load_data()
    print(f"Training Batches: {len(train_ds)}")
    print(f"Validation Batches: {len(val_ds)}")
    print(f"Testing Batches: {len(test_ds)}")
