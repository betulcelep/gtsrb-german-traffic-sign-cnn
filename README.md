# German Traffic Sign Recognition with a CNN

Recognition of 43 types of German traffic signs with a convolutional neural network built from scratch in Keras, and a Streamlit app that names the sign in an uploaded photo. The data is the [GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) from Kaggle (39,209 labelled images in the training folder).

![Streamlit app recognising a Stop sign](app-screenshot.png)

## Approach
- Images resized to 48×48, scaled to 0–1 and split 80% / 20% into training and test sets.
- **CNN:** three convolution and max-pooling blocks (32, 64 and 128 filters), a dense layer with dropout and a softmax output.
- Trained for 10 epochs with the Adam optimizer.

## Results
| | Accuracy | Images |
|---|---|---|
| Training | 99.96% | 31,368 |
| Test | 94.91% | 7,841 |

Common signs are recognised very reliably, such as Yield and Priority road (F1 0.99), No entry (1.00) and Stop (0.98). The most difficult are "End of all speed and passing limits" (recall 0.38) and "Bicycles crossing" (0.44), which have far fewer images.

**Limitations:** the model overfits to some extent. The test images come from the training folder and were also used to follow training; the separate test set provided with the dataset was not used. The images are cropped closely around the sign, so the app works best when the sign fills most of the photo.

## Running the app
```
pip install -r requirements.txt
streamlit run traffic_sign_app.py
```

## Files
- `Traffic_Sign_Classification.ipynb` – full notebook
- `traffic_sign_app.py` – Streamlit app
- `traffic_sign_cnn.h5` – trained model used by the app

## Tools
Python · TensorFlow / Keras · scikit-learn · OpenCV · Streamlit · Google Colab (GPU)

---
Part of my [data science portfolio](https://betulcelep.github.io/#data-science), completed during the *Mastering Applied Data Science with Deep Learning* programme.
