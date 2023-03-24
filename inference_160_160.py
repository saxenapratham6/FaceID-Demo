import numpy as np
from tensorflow import keras
import cv2 as cv
from FaceEmbedding.mtcnn import MTCNN

mtcnn = MTCNN(
    image_size=160, margin=0, min_face_size=20,
    thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True
)

xml = 'xmls/haarcascade_frontalface_default.xml'  # Haar Cascade detector
# xml = './xmls/lbpcascade_frontalface_improved.xml'  # LBP Cascade detector

fname1 = 'images/Wenger_01.jpg'
fname2 = 'images/Wenger_02.jpg'

threshold = 0.8

def process_image(path):

    pic = cv.imread(path)
    x_aligned, prob, box = mtcnn(np.array(pic), return_prob=True)
    if x_aligned is None or prob is None or box is None:
        print('not aligned, discard it ', from_path)
    if prob < 0.99:
        print('less probability, discard it ', from_path)
    box = box.ravel().astype(int)
    pic = np.array(pic)
    sub_img = pic[box[1]:box[3], box[0]:box[2]]

    h, w = sub_img.shape[:2]
    # if min([h, w]) < 160 or w > h:
    #     print('small image, discard it ', from_path)
    #     continue
    try:
      sub_img_resized = cv.resize(sub_img,(160,160))
      sub_img_resized_grey = cv.cvtColor(sub_img_resized,cv.COLOR_BGR2GRAY)
      sub_img_resized_grey = np.expand_dims(sub_img_resized_grey, 2)
      sub_img_resized_grey = sub_img_resized_grey/255.

    except Exception as e:
      print(str(e))

    return sub_img_resized_grey


def get_distance(path1, path2, model):
    """ get the distance between two images from path1 and path2 """

    img1 = process_image(path1)
    img2 = process_image(path2)

    # make predictions
    imgs = np.array([img1, img2])
    predictions = model.predict(imgs)

    pred1 = predictions[0]
    pred2 = predictions[1]

    # calculate the Euclidean distance
    distance = np.sqrt(np.sum(np.square(pred1 - pred2)))

    return img1, img2, distance

def get_embedding(path, model):
    img = process_image(path)
    imgs = np.array([img])
    predictions = model.predict(imgs)
    pred = predictions[0]
    print(pred.shape)
    return pred

basemodel = keras.models.load_model('model_160_160')
#print(basemodel.summary())

img1, img2, distance = get_distance(fname1, fname2, basemodel)
if distance < threshold:
    print('yes')
else:
    print('No')

get_embedding(fname2, basemodel)
