import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("model/dnn_model.h5")

img = image.load_img("test_note.jpg", target_size=(128,128))
img = image.img_to_array(img)/255.0
img = np.expand_dims(img, axis=0)

pred = model.predict(img)

print("Genuine Currency" if pred[0] > 0.5 else "Counterfeit Currency")
