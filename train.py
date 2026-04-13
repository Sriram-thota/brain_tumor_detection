import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
import os

# Image parameters

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

# Data Augmentation for training images

train_datagen = ImageDataGenerator(
rescale=1./255,
rotation_range=20,
zoom_range=0.2,
shear_range=0.2,
horizontal_flip=True,
fill_mode='nearest'
)

# Load training dataset

train_generator = train_datagen.flow_from_directory(
'dataset/train',
target_size=(IMG_SIZE, IMG_SIZE),
batch_size=BATCH_SIZE,
class_mode='categorical'
)

# Validation dataset (no augmentation)

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
'dataset/test',
target_size=(IMG_SIZE, IMG_SIZE),
batch_size=BATCH_SIZE,
class_mode='categorical'
)

# Load pretrained ResNet50 model

base_model = ResNet50(
weights='imagenet',
include_top=False,
input_shape=(224,224,3)
)

# Freeze most layers, fine-tune last 30 layers

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Custom classification layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(4, activation='softmax')(x)

# Create model

model = Model(inputs=base_model.input, outputs=output)

# Compile model

model.compile(
optimizer='adam',
loss='categorical_crossentropy',
metrics=['accuracy']
)

# Early stopping

early_stop = EarlyStopping(
monitor='val_loss',
patience=3,
restore_best_weights=True
)

# Train model

history = model.fit(
train_generator,
validation_data=test_generator,
epochs=EPOCHS,
callbacks=[early_stop]
)

# Save model

os.makedirs("model", exist_ok=True)
model.save("model/brain_tumor_model.h5")

print("✅ Training Completed & Model Saved!")
