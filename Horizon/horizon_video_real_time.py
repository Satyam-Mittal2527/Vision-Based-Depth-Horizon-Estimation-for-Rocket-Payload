import cv2
import numpy as np
import math

pipeline = (
    "libcamerasrc ! "
    "video/x-raw,format=RGB,width=640,height=480,framerate=30/1 ! "
    "videoconvert ! "
    "appsink drop=1"
)

cap = cv2.VideoCapture("horizon_video.mp4")

if not cap.isOpened():
    print("ERROR: Video file could not be opened")
    exit()

print("Video file opened successfully")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    frame = cv2.resize(frame, (320, 240))
    h, w, _ = frame.shape


    b, g, r = cv2.split(frame)

    blueness = b.astype(np.float32) / (r + g + b + 1)
    blueness = np.uint8(blueness * 255)


    _, binary = cv2.threshold(
        blueness, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


    sky_y, sky_x = np.where(binary == 255)
    grd_y, grd_x = np.where(binary == 0)

    if len(sky_x) > 0 and len(grd_x) > 0:
       
        sky_cx, sky_cy = np.mean(sky_x), np.mean(sky_y)
        grd_cx, grd_cy = np.mean(grd_x), np.mean(grd_y)

   
        dx = grd_cx - sky_cx
        dy = grd_cy - sky_cy

      
        roll = math.degrees(math.atan2(dy, dx)) - 90

        
        angle = math.atan2(dy, dx) + math.pi / 2
        cx, cy = w // 2, h // 2
        length = 400

        x1 = int(cx + length * math.cos(angle))
        y1 = int(cy + length * math.sin(angle))
        x2 = int(cx - length * math.cos(angle))
        y2 = int(cy - length * math.sin(angle))

       
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

  
        cv2.circle(frame, (int(sky_cx), int(sky_cy)), 4, (255, 0, 0), -1)
        cv2.circle(frame, (int(grd_cx), int(grd_cy)), 4, (0, 0, 255), -1)

        cv2.putText(
            frame,
            f"Roll: {roll:.2f} deg",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("Horizon Detection (Camera)", frame)
    cv2.imshow("Sky-Ground Mask", binary)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()