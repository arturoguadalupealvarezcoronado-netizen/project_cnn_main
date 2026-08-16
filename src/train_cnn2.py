import tensorflow as tf
from tensorflow.keras import layers, models


IMG_SIZE = (128, 128)
BATCH_SIZE = 32

DATASET = "data/sign-language_dataset"


train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET,
    validation_split=0.2,
    subset="training",
    seed=45,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET,
    validation_split=0.2,
    subset="validation",
    seed=45,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)



test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


class_names = train_ds.class_names



for i, clase in enumerate(class_names):
    print(i, "->", clase)

NUM_CLASSES = len(class_names)

print("\numero de clases:", NUM_CLASSES)


normalization = layers.Rescaling(1.0 / 255)

train_ds = train_ds.map(
    lambda x, y: (normalization(x), y)
)

val_ds = val_ds.map(
    lambda x, y: (normalization(x), y)
)

test_ds = test_ds.map(
    lambda x, y: (normalization(x), y)
)


model = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    # Bloque 1
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    # Bloque 2
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    # Bloque 3
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),
    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    # Clasificador
    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),
    layers.Dropout(0.5),

    layers.Dense(
    64,
    activation="relu"
    ),
    layers.Dropout(0.5),

    layers.Dense(
        32,
        activation="relu"
        ),
    layers.Dropout(0.5),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)



model.summary()




history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=25
)

test_loss, test_accuracy = model.evaluate(test_ds)



print("Test loss:", test_loss)
print("Test accuracy:", test_accuracy)



model.save("models/senas25b.h5")

