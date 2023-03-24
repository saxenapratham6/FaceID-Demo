import os
from pprint import pprint
import json
import requests
import urllib.request



#################code to add images to dataset######################
# image1 = r'images/Wenger_02.jpg'
# files = {'file': open(image1, 'rb')}
#
# res = requests.post("http://facenet-iot-env5.eba-2bnpdvtb.us-west-1.elasticbeanstalk.com//add_to_dataset", files=files)
# if res.status_code == 200:
#     print(res.content)
# else:
#     print(res.status_code)

#################  check if there is any match in all of images in the dataset  #######################
image1 = r'images/Wenger_01.jpg'
files = {'file': open(image1, 'rb')}

res = requests.post("http://facenet-iot-env7.eba-6tnkzitz.us-west-1.elasticbeanstalk.com/verify_face", files=files)
if res.status_code == 200:
    print(res.content)
else:
    print(res.status_code)




