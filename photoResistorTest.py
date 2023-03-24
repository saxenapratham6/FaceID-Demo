import os
from pprint import pprint
import json
import requests
import urllib.request
import RPi.GPIO as GPIO
import time
import cv2

GPIO.setmode(GPIO.BOARD)

resistorPin = 7

while True:
    GPIO.setup(resistorPin, GPIO.OUT)
    GPIO.output(resistorPin, GPIO.LOW)
    time.sleep(0.1)
    
    GPIO.setup(resistorPin, GPIO.IN)
    currentTime = time.time()
    diff = 0
    
    while(GPIO.input(resistorPin) == GPIO.LOW):
        diff = time.time() - currentTime
        
    print(diff * 1000)
    time.sleep(1)
    
    if(diff < 50):

        # Create a VideoCapture object to capture images from the webcam
        cap = cv2.VideoCapture(0)
        time.sleep(1)

        # Capture 5 images and add them to the dataset
        for i in range(5):
            # Capture an image from the webcam
            ret, frame = cap.read()
    
            # Save the captured image to a file
            image_file = f"image_{i}.jpg"
            cv2.imwrite(image_file, frame)
    
            # Add the image to the dataset using the code from before
            with open(image_file, 'rb') as f:
                files = {'file': f}
                res = requests.post("http://facenet-iot-env7.eba-mvdwuhhv.us-west-1.elasticbeanstalk.com//add_to_dataset", files=files)
                if res.status_code == 200:
                    print(f"Added image {image_file} to dataset")
                else:
                    print(f"Error adding image {image_file} to dataset. Status code: {res.status_code}")
    
        # Release the VideoCapture object and close the window
        cap.release()
        cv2.destroyAllWindows()
        
        #################  check if there is any match in all of images in the dataset  #######################
        image1 = r'images/center_face.jpg'
        files = {'file': open(image1, 'rb')}

        res = requests.post("http://facenet-iot-env7.eba-mvdwuhhv.us-west-1.elasticbeanstalk.com//verify_face", files=files)
        if res.status_code == 200:
            print(res.content)
        else:
            print(res.status_code)


            
