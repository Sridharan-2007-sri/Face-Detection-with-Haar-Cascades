# Exp.No:12-Face Detection with Haar Cascades

## Name : Sridharan B
## Reg No : 212225230272

## Aim

To write a Python program using OpenCV to perform the following image manipulations:

i) Extract ROI from an image.

ii) Perform face detection using Haar Cascades in static images.

## Software Required

  Anaconda - Python 3.7 or above
  
  OpenCV library (opencv-python)
  
  Matplotlib library (matplotlib)
  
  Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm
**I) Load and Display Images**

  Step 1: Import necessary packages: numpy, cv2, matplotlib.pyplot
  
  Step 2: Load grayscale images using cv2.imread() with flag 0
  
  Step 3: Display images using plt.imshow() with cmap='gray'

**II) Load Haar Cascade Classifiers**

  Step 1: Load face and eye cascade XML files

**III) Perform Face Detection in Images**

  Step 1: Define a function detect_face() that copies the input image
  
  Step 2: Use face_cascade.detectMultiScale() to detect faces
  
  Step 3: Draw white rectangles around detected faces with thickness 10
  
  Step 4: Return the processed image with rectangles

**IV) Display Detection Results on Images**

  Step 1: Call detect_face() or detect_eyes() on loaded images
    
  Step 2: Use plt.imshow() with cmap='gray' to display images with detected regions highlighted

## Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('group.jpeg')  # Replace with your image path

if image is None:
    raise FileNotFoundError("Image 'my photo.jpeg' was not found. Check the file name and notebook folder.")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Load the pre-trained Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

if face_cascade.empty():
    raise RuntimeError("Could not load the Haar Cascade face detector.")

# Convert the image to grayscale and detect faces
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print("Number of faces detected:", len(faces))

# Draw a rectangle around each detected face
face_result = image.copy()

for (x, y, w, h) in faces:
    cv2.rectangle(face_result, (x, y), (x + w, y + h), (0, 255, 0), 7)

# Display the face-detection result
face_result_rgb = cv2.cvtColor(face_result, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(8, 6))
plt.imshow(face_result_rgb)
plt.title("Face Detection Result")
plt.axis('off')
plt.show()

# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)

# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

II) Handwriting Detection in an Image

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('group.jpeg')  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)

# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle

# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')

III) Object Detection with Labels in an Image using MobileNet-SSD

import cv2
import numpy as np
import matplotlib.pyplot as plt

config_file = 'deploy.prototxt'  # Path to the config file
weights = 'mobilenet_iter_73000.caffemodel'  # Path to the weights file

# Step 2: Use a pretrained DNN model (MobileNet-SSD v3)
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}

# Step 5: Read the image
image = cv2.imread('group.jpeg')  # Replace with your image path
(h, w) = image.shape[:2]

# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)

# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()

# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
# Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()


```

## Output:
**Original Image**

<Figure size 640x480 with 1 Axes><img width="558" height="434" alt="image" src="https://github.com/user-attachments/assets/6aa9169c-9ef6-419c-bc9b-032975156088" />


**Segmented ROI**

<Figure size 640x480 with 1 Axes><img width="512" height="410" alt="image" src="https://github.com/user-attachments/assets/3ad1504d-f8d7-4dbc-87d9-96e461cbb212" />


**Canny Edge Detection**

<Figure size 640x480 with 1 Axes><img width="512" height="410" alt="image" src="https://github.com/user-attachments/assets/a5622dc2-27ff-405b-b9d3-0dc55266d8c8" />



**Handwriting Detection**

<Figure size 640x480 with 1 Axes><img width="512" height="410" alt="image" src="https://github.com/user-attachments/assets/3c98fc50-f64c-4069-bd17-7361182a1acf" />


**Object Detection with MobileNet-SSD**

<Figure size 640x480 with 1 Axes><img width="512" height="410" alt="image" src="https://github.com/user-attachments/assets/43319ddf-af3f-407f-939e-58f71186ebe0" />



## Result:

Thus, the MobileNet-SSD object detection experiment was successfully implemented using Python and OpenCV. The input image was processed by the pretrained model, and the objects were detected and classified with their corresponding labels, confidence scores, and bounding boxes. The detected objects were displayed successfully using Matplotlib.
