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


