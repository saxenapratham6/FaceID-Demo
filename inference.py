import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from utils import BGR2Gray, BGR2RGB, read_image, crop_face
import tensorflow as tf
from tensorflow import keras
from keras import backend as K
from keras.models import load_model
from tensorflow.keras.utils import img_to_array
from face_verify import FaceVerify
from facenet import basenet
from facenet import triplet_net

xml = 'xmls/haarcascade_frontalface_default.xml'  # Haar Cascade detector
# xml = './xmls/lbpcascade_frontalface_improved.xml'  # LBP Cascade detector



fname = 'images/Wenger_01.jpg'
fname2 = 'images/Amber_02.jpg'

img = read_image(fname)
plt.imshow(img)
plt.show()

img = BGR2Gray(img)
plt.imshow(BGR2RGB(img))
plt.show()

base_model = basenet(output_shape=128)
triplet_model = triplet_net(base_model=base_model, input_shape=(96, 96, 3))

model_path = 'models/facenet-model-apex.h5'
xml_path = 'xmls/haarcascade_frontalface_default.xml'

#print(triplet_model.summary())
base_model.load_weights(model_path)
fv = FaceVerify(base_model,(96,96), xml_path)
_,_, isit = fv.verify(fname,fname2)
print(isit)


