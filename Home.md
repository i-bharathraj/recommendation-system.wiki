Welcome to the recommendation-system!

The Process Workflow for the project is as follows: 

Step 1: Data Acquisition and Setting up

1.1 Collecting images and color information.

Dataset Sources: Finding the data sources from the internet, and using my own photos of rooms, or use publicly available datasets.
Color Information: Each image will be tagged with the room's existing color and light sources. This can be done manually or with a color extraction tool.

1.2 Image Preprocessing.

Resizing: Ensure that all images are resized to a consistent dimension, for example 256x256 pixels.
Normalisation: To improve model training, normalise the pixel values of the images.
Data Augmentation: Use techniques such as rotation, flipping, and scaling to increase the variety in your dataset.

```python

from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


```




1.3 Label Data Color Extraction Tool:

Using colorgram to extract predominant colours from images.
Manual Labelling: If automated tools are not available, label images manually.

```python
import colorgram

def extract_dominant_color(image_path):
    colors = colorgram.extract(image_path, 1)
    return colors[0].rgb
```


Step 2: Extracting the Feature.

2.1 Using a Pretrained CNN Model Choose ResNet50 for feature extraction as it has proven performance in image tasks.
Load Pretrained Model: Import a model that has been pretrained from a library such as PyTorch.

```python

import torch
from torchvision.models import resnet50

model = resnet50(pretrained=True)
model.eval()

def extract_features(image_path):
    image = Image.open(image_path)
    image = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        features = model(image)
    return features.numpy()

```

Step 3: Train the Color Prediction Model

3.1 Model Selection Neural Network: 

Neural Network: Choose a simple feedforward neural network or other machine learning models (e.g., Random Forest, SVM).

3.2 Training the Model.

Split the dataset: 

Divide the data into sets for validation and training.
Train the model. Train your model with characteristics obtained from the images.

```python 

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Assuming features and labels are already prepared
X_train, X_val, y_train, y_val = train_test_split(features, labels, test_size=0.2, random_state=42)

model = MLPClassifier(hidden_layer_sizes=(512, 256), max_iter=1000)
model.fit(X_train, y_train)

# Evaluate model
accuracy = model.score(X_val, y_val)
print(f"Validation Accuracy: {accuracy}")

```

Step 4: Fine-Tuning LLaMA3

_**"STILL WORKING NEED SOME TIME. DON'T PRESS ME. I HAVE A SMALL BRAIN! LOL" **_

Step 5: Building the Recommendation System

5.1 Introduction

Feature Extraction: Use the pretrained CNN model to extract features from new images.

Color Prediction: Use the trained model to predict the best paint color.
LLaMA Refinement: Use LLaMA 3 to refine or provide descriptive color recommendations.

_**"Which I can only do after pretraining"**_

```python

def recommend_paint_color(image_path):
    features = extract_features(image_path)
    predicted_color = model.predict(features)
    # Optionally, using LLaMA 3 for refinement because I love the llama logo LOL!
    return predicted_color

image_path = "path_to_new_room_image.jpg"
recommended_color = recommend_paint_color(image_path)
print(f"Recommended paint color: {recommended_color}")

```


Step 6: Create the user interface.

6.1 Web App Framework: 

Use Django for the backend, and React for the frontend.

"RUTVI HAS TO DECIDE"

Step 7: Test and Validation

7.1 Evaluation

New Images: Put the system to the test with new, previously unseen images.
Metrics: Use accuracy, precision, and recall to evaluate performance.

7.2 Users' Feedback

Collect Feedback: Collect feedback from users to better understand their satisfaction and areas for improvement.
Iterate
