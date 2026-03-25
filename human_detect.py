from ultralytics import YOLO
import pyrealsense2 as rs
import numpy as np
import cv2
import time

# -----------------------------
# Load YOLO model
# -----------------------------
model = YOLO("yolov8n.pt")  # lightweight model

# -----------------------------
# Start RealSense pipeline
# -----------------------------
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)

# Allow camera to warm up
time.sleep(2)

print("System started... Press ESC to exit")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # Convert to numpy
        color_image = np.asanyarray(color_frame.get_data())

        # -----------------------------
        # YOLO Detection
        # -----------------------------
        results = model(color_image)

        persons = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])

                if cls == 0:  # person class
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Center of person
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    # Get depth
                    distance = depth_frame.get_distance(cx, cy)

                    # Ignore invalid readings
                    if distance == 0:
                        continue

                    # Store person
                    persons.append((distance, x1, y1, x2, y2, cx, cy))

        # -----------------------------
        # Select nearest person
        # -----------------------------
        if len(persons) > 0:
            target = min(persons, key=lambda x: x[0])

            distance, x1, y1, x2, y2, cx, cy = target

            # Draw target box (RED)
            cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 0, 255), 3)

            cv2.putText(color_image, f"TARGET {distance:.2f}m",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

            # -----------------------------
            # Follow Logic
            # -----------------------------
            img_center = color_image.shape[1] // 2
            error_x = cx - img_center

            # Distance control
            if distance > 1.5:
                move = "FORWARD"
            elif distance < 1.0:
                move = "STOP"
            else:
                move = "SLOW"

            # Direction control
            if error_x > 50:
                turn = "RIGHT"
            elif error_x < -50:
                turn = "LEFT"
            else:
                turn = "STRAIGHT"

            # Display decision
            cv2.putText(color_image, f"{move} | {turn}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 0, 0), 2)

            # Print output (for debugging / future motor control)
            print(f"Distance: {distance:.2f}m | {move} | {turn}")

        else:
            cv2.putText(color_image, "No person detected",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 2)

        # Show output
        cv2.imshow("Human Following System", color_image)

        # Exit on ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()