from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import pyrealsense2 as rs
import numpy as np
import cv2
import time

# -----------------------------
# INIT
# -----------------------------
model = YOLO("yolov8n.pt")

tracker = DeepSort(
    max_age=100,
    n_init=3,
    max_iou_distance=0.7
)

target_id = None
target_hist = None

last_seen_time = time.time()
target_timeout = 3.0
last_known_cx = None

# -----------------------------
# PID PARAMETERS
# -----------------------------
Kp_turn = 0.005
Kd_turn = 0.002
Kp_dist = 0.8

prev_error_x = 0
prev_time = time.time()

# -----------------------------
# COLOR FUNCTION
# -----------------------------
def get_color_hist(frame, bbox):
    x1, y1, x2, y2 = bbox

    if x2 <= x1 or y2 <= y1:
        return None

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    hist = cv2.normalize(hist, hist)

    return hist

# -----------------------------
# REALSENSE SETUP
# -----------------------------
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)
time.sleep(2)

print("PID SYSTEM STARTED... Press ESC to exit")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        frame = np.asanyarray(color_frame.get_data())

        # -----------------------------
        # YOLO (ONLY PERSON)
        # -----------------------------
        results = model(frame, classes=[0], verbose=False)

        detections = []

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.5:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1

                # FILTERS
                if w < 50 or h < 100:
                    continue

                detections.append(([x1, y1, w, h], conf, 'person'))

        # -----------------------------
        # TRACKING
        # -----------------------------
        tracks = tracker.update_tracks(detections, frame=frame)

        current_target = None
        current_time = time.time()

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            l, t, r, b = map(int, track.to_ltrb())

            h_img, w_img, _ = frame.shape

            # Clamp bbox
            l = max(0, min(l, w_img - 1))
            r = max(0, min(r, w_img - 1))
            t = max(0, min(t, h_img - 1))
            b = max(0, min(b, h_img - 1))

            if r <= l or b <= t:
                continue

            # 🔥 Use upper-body center (more stable)
            cx = int((l + r) / 2)
            cy = int(t + 0.3 * (b - t))

            cx = max(0, min(cx, w_img - 1))
            cy = max(0, min(cy, h_img - 1))

            # DEPTH
            try:
                distance = depth_frame.get_distance(cx, cy)
            except:
                continue

            if distance < 0.3 or distance > 5:
                continue

            # FLOOR FILTER
            if cy > int(0.85 * h_img):
                continue

            # SHAPE FILTER
            if (b - t) / (r - l) < 1.2:
                continue

            # COLOR
            hist = get_color_hist(frame, (l, t, r, b))
            if hist is None:
                continue

            # -----------------------------
            # TARGET LOCK
            # -----------------------------
            if target_id is None and distance > 0.5 and (b - t) > 120:
                target_id = track_id
                target_hist = hist
                print(f"Target LOCKED → ID {target_id}")

            # NORMAL TRACKING
            if track_id == target_id:
                current_target = (distance, l, t, r, b, cx)

                last_seen_time = current_time
                last_known_cx = cx

                cv2.rectangle(frame, (l, t), (r, b), (0, 0, 255), 3)
                cv2.putText(frame, f"TARGET {track_id}",
                            (l, t - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2)

            # COLOR RE-ID
            elif (current_time - last_seen_time > 1.0) and target_hist is not None:
                match_score = cv2.compareHist(target_hist, hist, cv2.HISTCMP_CORREL)

                if match_score > 0.8:
                    target_id = track_id
                    target_hist = hist
                    print(f"Re-ID → {target_id}")

            else:
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)

        # -----------------------------
        # PID CONTROL
        # -----------------------------
        if current_target:
            distance, l, t, r, b, cx = current_target

            img_center = frame.shape[1] // 2

            dt = current_time - prev_time if current_time != prev_time else 0.01

            # TURN PID
            error_x = cx - img_center
            derivative = (error_x - prev_error_x) / dt

            turn_speed = Kp_turn * error_x + Kd_turn * derivative

            prev_error_x = error_x
            prev_time = current_time

            # DISTANCE CONTROL
            target_distance = 1.2
            error_dist = distance - target_distance
            forward_speed = Kp_dist * error_dist

            # Clamp
            turn_speed = max(-1.0, min(1.0, turn_speed))
            forward_speed = max(-1.0, min(1.0, forward_speed))

            print(f"ID {target_id} | Dist {distance:.2f} | "
                  f"Fwd {forward_speed:.2f} | Turn {turn_speed:.2f}")

        # SEARCH MODE
        elif current_time - last_seen_time < target_timeout:
            forward_speed = 0.0

            if last_known_cx is not None:
                img_center = frame.shape[1] // 2
                error_x = last_known_cx - img_center
                turn_speed = 0.3 if error_x > 0 else -0.3
            else:
                turn_speed = 0.0

            print("Searching...")

        # FULL LOST
        else:
            forward_speed = 0.0
            turn_speed = 0.0
            target_id = None
            target_hist = None

            print("Target LOST")

        # -----------------------------
        # DISPLAY
        # -----------------------------
        cv2.putText(frame,
                    f"F:{forward_speed:.2f} T:{turn_speed:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 0, 0), 2)

        cv2.imshow("PID Tracking System", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()