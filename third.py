import cv2
import numpy as np

def apply_max_pooling(image, pool_size=(2, 2)):
    """A simple manual implementation of max pooling."""
    M, N = image.shape
    pool_h, pool_w = pool_size
    
    # Calculate the dimensions of the output
    out_h = M // pool_h
    out_w = N // pool_w
    
    pooled_image = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            # Extract the window
            window = image[i*pool_h:(i+1)*pool_h, j*pool_w:(j+1)*pool_w]
            # Find the maximum value in the window and assign it
            pooled_image[i, j] = np.max(window)
            
    return pooled_image.astype(np.uint8)

def run_cnn_visualizer():
    """
    Initializes webcam to demonstrate the components of a CNN layer in real-time.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    # --- Phase III: Define CNN Components ---

    # 1. Define Kernels (the "filters" of the CNN)
    # This kernel will detect vertical edges
    kernel_vertical = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]], dtype=np.float32)

    # This kernel will detect horizontal edges
    kernel_horizontal = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]], dtype=np.float32)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        roi = frame[100:400, 350:650]
        cv2.rectangle(frame, (350, 100), (650, 400), (0, 255, 0), 2)

        # --- Get a clean input image (the hand mask) ---
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 48, 80], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        mask = cv2.GaussianBlur(mask, (5, 5), 100)
        
        # --- Visualize the CNN Pipeline ---

        # Step 1: Input to the Layer
        cv2.imshow('1. Input Hand Mask', mask)

        # Step 2: Apply Convolution with the Kernel to get the Feature Map
        feature_map_v = cv2.filter2D(mask, -1, kernel_vertical)
        feature_map_h = cv2.filter2D(mask, -1, kernel_horizontal)
        cv2.imshow('2a. Feature Map (Vertical Kernel)', feature_map_v)
        cv2.imshow('2b. Feature Map (Horizontal Kernel)', feature_map_h)

        # Step 3: Apply an Activation Function (ReLU)
        # ReLU (Rectified Linear Unit) sets all negative pixel values to 0.
        relu_activated_map = np.maximum(0, feature_map_v)
        # Convert to a displayable format (0-255)
        relu_activated_map = relu_activated_map.astype(np.uint8)
        cv2.imshow('3. After ReLU Activation', relu_activated_map)

        # Step 4: Apply Aggregation (Max Pooling)
        # This downsamples the feature map, making the network more efficient.
        pooled_map = apply_max_pooling(relu_activated_map, pool_size=(2, 2))
        # Resize for better visibility
        pooled_map_display = cv2.resize(pooled_map, relu_activated_map.shape, interpolation=cv2.INTER_NEAREST)
        cv2.imshow('4. After Max Pooling (Resized)', pooled_map_display)

        cv2.imshow('Live Feed', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_cnn_visualizer()