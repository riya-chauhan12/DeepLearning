import tensorflow as tf

IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
def read_and_decode(filename, resize_dims):
    # 1. Read the raw file
    img_bytes = tf.io.read_file(filename)
    # 2. Decode image data
    img = tf.image.decode_jpeg(img_bytes, channels=IMG_CHANNELS)
    # 3. Convert pixel values to floats in [0, 1]
    img = tf.image.convert_image_dtype(img, tf.float32)
    # 4. Resize the image to match desired dimensions
    img = tf.image.resize(img, resize_dims)
    return img
def parse_csvline(csv_line):
    # record_defaults specify the data types for each column
    record_default = ["", ""]
    filename, label_string = tf.io.decode_csv(csv_line, record_default)

    # Load the image
    img = read_and_decode(filename, [IMG_HEIGHT, IMG_WIDTH])

    # Convert label string to integer based on the CLASS_NAMES index
    label = tf.argmax(tf.math.equal(CLASS_NAMES, label_string))
    return img, label

# Create train and validation datasets directly from the directory
# Define datasets
train_dataset = (
    tf.data.TextLineDataset("gs://practical-ml-vision-book-data/flowers_5_jpeg/flower_photos/train_set.csv")
    .map(parse_csvline, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(16)
    .prefetch(tf.data.AUTOTUNE)
  )

eval_dataset = (
    tf.data.TextLineDataset("gs://practical-ml-vision-book-data/flowers_5_jpeg/flower_photos/eval_set.csv")
    .map(parse_csvline, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(16)
    .prefetch(tf.data.AUTOTUNE)
)

for image_batch, label_batch in train_dataset.take(1):
  print("image batch shape:",image_batch.shape)
  print("label batch shape:",label_batch.shape)
  print("labels:",label_batch.numpy())

'''
image batch shape: (16, 224, 224, 3)
label batch shape: (16,)
labels: [0 1 1 1 0 2 1 0 4 3 0 3 1 4 4 1] '''

import matplotlib.pyplot as plt
for image_batch, label_batch in train_dataset.take(1):
  #take the first image from the batch
  first_image=image_batch[0]
  first_label=label_batch[0]
  #convert tensor to numpy array
  plt.imshow(first_image.numpy())
  plt.title(f"lable:{CLASS_NAMES[first_label]}")
  plt.axis('off')
  plt.show()

#above one print only fist image from batch
for image_batch,label_batch in train_dataset.take(3):
  fig,axes=plt.subplots(4,4,figsize=(10,10)) #create a 4*4 grid
  for i in range(16):
    ax=axes[i//4,i%4] #determine grid position
    ax.imshow(image_batch[i].numpy()) #convert tensor to numpy array
    ax.set_title(f"label:{CLASS_NAMES[label_batch[i]]}")
    ax.axis("off") #hide axes
plt.tight_layout()
plt.show()


model = keras.Sequential([
    #flatten every input image in multipe of height width and channel
    keras.layers.Flatten(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)),
    keras.layers.Dense(128, activation="relu"), #create layers which the length of class name (5)
    keras.layers.Dense(len(CLASS_NAMES), activation="softmax") #create layers which the length of class name (5)
])

model.compile(
    optimizer="adam", #this is gradient descent optimizer here we are using adam
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=["accuracy"]
)


EPOCHS = 5

history = model.fit(
    train_dataset,
    validation_data=eval_dataset,
    epochs=EPOCHS
)



import matplotlib.pyplot as plt

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()


import numpy as np
import matplotlib.pyplot as plt
import math

# Take exactly one batch from the evaluation dataset
for images, labels in eval_dataset.take(1):
    # Get model predictions for this batch
    batch_predictions = model.predict(images)
    predicted_indices = np.argmax(batch_predictions, axis=1)

    # Number of images in this batch
    num_images = images.shape[0] #16

    # Configure how many images to display per row
    num_cols = 4
    num_rows = math.ceil(num_images / num_cols)

    # Create a figure with a suitable size
    plt.figure(figsize=(12, 3 * num_rows))

    for i in range(num_images):
        plt.subplot(num_rows, num_cols, i + 1)

        # Display the image
        plt.imshow(images[i].numpy())
        plt.axis('off')

        # Get predicted and actual class names
        pred_class = CLASS_NAMES[predicted_indices[i]]
        actual_class = CLASS_NAMES[labels[i].numpy()]

        # Show both predicted and actual labels as title
        plt.title(f"Pred: {pred_class}\nActual: {actual_class}", fontsize=10)

    # Adjust spacing to avoid overlapping titles, etc.
    plt.tight_layout()
    plt.show()