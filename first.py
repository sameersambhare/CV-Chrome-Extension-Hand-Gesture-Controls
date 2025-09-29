import cv2
import numpy as np
import math

# --- Main Application Logic ---
def run_finger_counter():
    """
    Initializes webcam and runs the main loop for hand segmentation and finger counting.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    while True:
        # 1. Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            break

        # Flip the frame horizontally for a more intuitive mirror-like display
        frame = cv2.flip(frame, 1)

        # Define a region of interest (ROI) where the user should place their hand
        roi = frame[100:400, 350:650] # Top, Bottom, Left, Right
        cv2.rectangle(frame, (350, 100), (650, 400), (0, 255, 0), 2)

        # --- Phase I: Image Pre-processing ---

        # 2. Convert from BGR to HSV color space (Color Spaces)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 3. Define skin color range in HSV and create a mask (Binary Images)
        # These values might need slight tuning for your skin tone and lighting
        lower_skin = np.array([0, 48, 80], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # 4. Apply a Gaussian Blur to filter out noise (Filters)
        mask = cv2.GaussianBlur(mask, (5, 5), 100)

        # --- Phase II: Feature Extraction ---

        # 5. Find the contours (shapes) in the binary mask (Shape & Segmentation)
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        try:
            # Find the largest contour, which we assume is the hand
            largest_contour = max(contours, key=lambda x: cv2.contourArea(x))

            # 6. Create a convex hull around the hand contour
            # This is like stretching a rubber band around the shape
            hull = cv2.convexHull(largest_contour)

            # Draw the contour and hull on the ROI for visualization
            cv2.drawContours(roi, [largest_contour], -1, (0, 255, 255), 2)
            cv2.drawContours(roi, [hull], -1, (0, 0, 255), 2)

            # 7. Find the convexity defects (the gaps between fingers)
            # This is a key step for finger counting
            hull = cv2.convexHull(largest_contour, returnPoints=False)
            defects = cv2.convexityDefects(largest_contour, hull)

            # 8. Count the fingers based on the defects
            finger_count = 0
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(largest_contour[s][0])
                    end = tuple(largest_contour[e][0])
                    far = tuple(largest_contour[f][0])

                    # Use cosine rule to find the angle of the defect
                    a = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                    b = math.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                    c = math.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                    angle = math.acos((b**2 + c**2 - a**2) / (2 * b * c)) * 180 / np.pi

                    # If the angle is less than 90 degrees, it's a gap between fingers
                    if angle <= 90:
                        finger_count += 1
                        cv2.circle(roi, far, 5, [255, 0, 0], -1)

            # The number of fingers is one more than the number of defects
            finger_count += 1

            # Display the finger count
            cv2.putText(frame, f"Fingers: {finger_count}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        except (ValueError, IndexError):
            # This handles cases where no contour is found
            cv2.putText(frame, "No hand detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


        # Display the main frame and the mask
        cv2.imshow('Live Feed', frame)
        cv2.imshow('Hand Mask', mask)

        # Exit loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_finger_counter()