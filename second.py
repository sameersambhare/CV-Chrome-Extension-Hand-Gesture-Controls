import cv2
import numpy as np
from collections import deque

def run_feature_visualizer():
    """
    Initializes webcam to demonstrate real-time feature extraction concepts from Phase II.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    # --- SIFT Object Creation ---
    try:
        sift = cv2.SIFT_create()
    except cv2.error as e:
        print("SIFT not available. Please ensure you have the correct OpenCV version.")
        print("Try: pip install opencv-python opencv-contrib-python")
        return

    # --- PCA Motion Analysis Setup ---
    tracked_points = deque(maxlen=100)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        roi = frame[100:400, 350:650] # Top, Bottom, Left, Right
        cv2.rectangle(frame, (350, 100), (650, 400), (0, 255, 0), 2)

        # --- Basic Hand Segmentation (from Phase I) ---
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 48, 80], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        mask_filtered = cv2.GaussianBlur(mask, (5, 5), 100)

        # --- Phase II Visualizations ---

        # 1. Edge Detection (Canny)
        edges = cv2.Canny(mask_filtered, 50, 150)
        cv2.imshow('1. Edge Detection (Canny)', edges)

        # 2. Corner Detection (Shi-Tomasi)
        roi_with_features = roi.copy()
        corners = cv2.goodFeaturesToTrack(
            image=mask_filtered,
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=10
        )
        if corners is not None:
            # --- FIX #1 ---
            corners = corners.astype(int)
            for i in corners:
                x, y = i.ravel()
                cv2.circle(roi_with_features, (x, y), 5, (255, 0, 0), -1)
                tracked_points.append((x, y))

        # 3. SIFT (Scale-Invariant Feature Transform)
        keypoints, des = sift.detectAndCompute(gray_roi, None)
        cv2.drawKeypoints(roi_with_features, keypoints, roi_with_features,
                          flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        # 4. PCA for Motion Analysis
        if len(tracked_points) > 20:
            points_array = np.array(list(tracked_points), dtype=np.float32)
            mean, eigenvectors = cv2.PCACompute(points_array, mean=None)
            
            # --- FIX #2 ---
            center = tuple(mean.flatten().astype(int))

            direction_vector = eigenvectors[0].flatten()
            p2 = (
                int(center[0] + direction_vector[0] * 100),
                int(center[1] + direction_vector[1] * 100)
            )
            cv2.line(roi_with_features, center, p2, (0, 0, 255), 3)
            cv2.putText(roi_with_features, "PCA: Motion Axis", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Display the combined feature visualization
        cv2.imshow('2, 3, 4: Corner, SIFT, PCA Features', roi_with_features)
        cv2.imshow('Live Feed', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_feature_visualizer()