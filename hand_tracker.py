import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import urllib.request
import os

# Download model if not exists
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmarker model (this may take a minute)...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    try:
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded successfully!")
    except Exception as e:
        print(f"Error downloading model: {e}")
        print("Please download manually from:")
        print(url)
        print(f"and save it as '{model_path}' in the same folder as this script")
        exit()

# Hand landmark connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17)  # Palm
]

def draw_landmarks(image, hand_landmarks_list):
    """Draw hand landmarks and connections on image"""
    height, width, _ = image.shape
    
    for hand_landmarks in hand_landmarks_list:
        # Draw connections
        for connection in HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start_point = hand_landmarks[start_idx]
            end_point = hand_landmarks[end_idx]
            
            start_coords = (int(start_point.x * width), int(start_point.y * height))
            end_coords = (int(end_point.x * width), int(end_point.y * height))
            
            cv2.line(image, start_coords, end_coords, (0, 255, 0), 2)
        
        # Draw landmarks
        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
            cv2.circle(image, (x, y), 7, (255, 255, 255), 2)
    
    return image

# Create HandLandmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,  # Use VIDEO mode for webcam
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Initialize webcam
cap = cv2.VideoCapture(0)

# Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Hand Tracking Started!")
print("Press 'q' to quit")
print("Press 's' to save screenshot")

# For FPS calculation
prev_time = 0
frame_timestamp_ms = 0

while cap.isOpened():
    success, frame = cap.read()
    
    if not success:
        print("Failed to capture frame")
        break
    
    # Flip for mirror view
    frame = cv2.flip(frame, 1)
    
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Detect hands with timestamp
    frame_timestamp_ms += 33  # Approximate timestamp increment (~30 fps)
    detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)
    
    # Draw landmarks if hands detected
    if detection_result.hand_landmarks:
        frame = draw_landmarks(frame, detection_result.hand_landmarks)
    
    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
    prev_time = curr_time
    
    # Display info
    num_hands = len(detection_result.hand_landmarks) if detection_result.hand_landmarks else 0
    cv2.putText(frame, f"Hands: {num_hands}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show frame
    cv2.imshow('Hand Tracking - Press Q to quit', frame)
    
    # Handle keypresses
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        print("Quitting...")
        break
    elif key == ord('s'):
        filename = f"hand_screenshot_{int(time.time())}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved as {filename}")

# Cleanup
cap.release()
cv2.destroyAllWindows()
detector.close()
print("Done!")