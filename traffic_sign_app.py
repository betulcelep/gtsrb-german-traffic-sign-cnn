import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import cv2

model=load_model('traffic_sign_cnn.h5')

class_names=['Speed limit 20','Speed limit 30','Speed limit 50','Speed limit 60','Speed limit 70',
             'Speed limit 80','End of speed limit 80','Speed limit 100','Speed limit 120','No passing',
             'No passing for vehicles over 3.5 t','Right of way at next intersection','Priority road','Yield','Stop',
             'No vehicles','No vehicles over 3.5 t','No entry','General caution','Dangerous curve left',
             'Dangerous curve right','Double curve','Bumpy road','Slippery road','Road narrows on the right',
             'Road work','Traffic signals','Pedestrians','Children crossing','Bicycles crossing',
             'Beware of ice/snow','Wild animals crossing','End of all speed and passing limits','Turn right ahead','Turn left ahead',
             'Ahead only','Go straight or right','Go straight or left','Keep right','Keep left',
             'Roundabout','End of no passing','End of no passing for vehicles over 3.5 t']

def process_image(image):
    img=np.array(image)
    img=cv2.resize(img,(48,48))
    img=img/255.0 #normalize
    img=np.expand_dims(img,axis=0)
    return img

st.title('German Traffic Sign Recognition :vertical_traffic_light:')
st.write('Upload a photo of a traffic sign and the model will predict what it means.')

file=st.file_uploader('Upload an image', type=['jpg','jpeg','png'])

if file is not None:
    img=Image.open(file).convert('RGB')
    st.image(img, caption='Uploaded Image')
    image=process_image(img)
    prediction=model.predict(image)
    st.write('Prediction:', class_names[np.argmax(prediction)])
    