import os
from pprint import pprint
import json
import requests
import urllib.request


# get image embedding from api
image_paths = ['images/center_face.jpg', 'images/left_face.jpg', 'images/right_face.jpg', 'images/chin_down.jpg', 'images/chin_up.jpg']

# Loop through image paths and send request for each image
for image_path in image_paths:
    files = {'file': open(image_path, 'rb')}
    res = requests.post("http://54.183.105.186/embedding", files=files)
    if res.status_code == 200:
        print(f"Embedding for {image_path}:")
        print(res.content)
        print("--------------")
    else:
        print(f"Error getting embedding for {image_path}: {res.status_code}")

# image1 = r'images/Amber_01.jpg'
# files = {'file': open(image1, 'rb')}

# res = requests.post("http://50.18.67.107:8080/embedding", files=files)
# if res.status_code == 200:
#     print(res.content)
# else:
#     print(res.status_code)


# Loop through pairs of images and send request for each pair
for i in range(len(image_paths)):
    for j in range(i+1, len(image_paths)):
        image1 = image_paths[i]
        image2 = image_paths[j]
        files = {'file1': open(image1, 'rb'), 'file2': open(image2, 'rb')}
        res = requests.post("http://54.183.105.186/verify_person", files=files)
        if res.status_code == 200:
            result = res.content
            result = json.loads(result)
            print(f"Are {image1} and {image2} the same person? {result['is_same']}")
        else:
            print(f"Error verifying person for {image1} and {image2}: {res.status_code}")

# # check is person is same 2 different images from api
# image1 = r'images/Amber_01.jpg'
# image2 = r'images/Amber_02.jpg'
# files = {'file1': open(image1, 'rb'), 'file2': open(image2, 'rb')}

# res = requests.post("http://50.18.67.107:8080/verify_person", files=files)
# if res.status_code == 200:
#     result = res.content
#     result = json.loads(result)
#     print(result['is_same'])
# else:
#     print(res.status_code)


