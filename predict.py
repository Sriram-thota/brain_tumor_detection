import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model('model/brain_tumor_model.h5')

# Class labels
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

def predict_image(image_path):

    img = cv2.imread(image_path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    prediction = model.predict(img, verbose=0)

    # sharpen probabilities
    prediction = prediction ** 1.5
    prediction = prediction / np.sum(prediction)

    class_index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    class_names = ['glioma','meningioma','notumor','pituitary']

    # safety threshold
    if confidence < 60:
        return "Uncertain / Image unclear", round(confidence,2)

    return class_names[class_index], round(confidence,2)