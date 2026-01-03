import cv2
import numpy as np
import tensorflow as tf

# 1. Load the NEW high-resolution model
model_path = "best_float32.tflite"
try:
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
except Exception as e:
    print(f"Error: Could not load {model_path}. Make sure it is in this folder. {e}")
    exit()

# Get model details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_h, input_w = input_details[0]['shape'][1], input_details[0]['shape'][2]

# 2. Start Webcam
cap = cv2.VideoCapture(0)

print(f"Surveillance Model Loaded: {input_w}x{input_h}")
print("Monitoring for packages... Press 'q' to stop.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Get original dimensions for drawing
    h_orig, w_orig = frame.shape[:2]

    # 3. Pre-process (Match the 640x640 training)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (input_w, input_h))
    input_data = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0

    # 4. Run AI Inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # Get raw output and reshape
    output = interpreter.get_tensor(output_details[0]['index'])
    output = np.squeeze(output)
    
    # YOLOv8 TFLite usually outputs [5, 8400]. We flip it to [8400, 5]
    if output.shape[0] < output.shape[1]:
        output = output.transpose()

    # 5. Filter and Draw Results
    package_detected = False
    for row in output:
        # row[4] is the confidence score for "package"
        confidence = row[4]
        
        # Adjust 0.5 based on how well it sees the parcel from the high angle
        if confidence > 0.85:
            package_detected = True
            xc, yc, w, h = row[:4]

            # Scale coordinates back to your webcam's real size
            x1 = int((xc - w/2) * (w_orig / input_w))
            y1 = int((yc - h/2) * (h_orig / input_h))
            x2 = int((xc + w/2) * (w_orig / input_w))
            y2 = int((yc + h/2) * (h_orig / input_h))

            # Draw Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Package {int(confidence*100)}%", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Status Overlay for Thesis
    status_color = (0, 255, 0) if package_detected else (0, 0, 255)
    status_text = "STATUS: PACKAGE DETECTED" if package_detected else "STATUS: EMPTY"
    cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, status_color, 2)

    # 6. Show Window
    cv2.imshow('M-BOX Surveillance Feed', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()