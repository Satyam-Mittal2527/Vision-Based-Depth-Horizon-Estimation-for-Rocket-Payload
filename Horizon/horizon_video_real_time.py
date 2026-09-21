import cv2
import numpy as np
import math

# -----------------------------
# Camera / Earth calibration
# -----------------------------
# Set these from your actual camera calibration.
VERTICAL_FOV_DEG = 50.0
CAMERA_PITCH_DEG = 0.0  # +ve = camera points downward relative to local horizontal
EARTH_RADIUS_M = 6_371_000.0

cap = cv2.VideoCapture("horizon_video.mp4")

if not cap.isOpened():
    print("ERROR: Video file could not be opened")
    raise SystemExit

print("Video file opened successfully")


def estimate_height_from_horizon(horizon_y, image_height):
    """
    Estimate height from the geometric horizon dip.

    Assumptions:
    1. The detected boundary is the true/geometric horizon, not a nearby hill/building.
    2. Camera vertical FOV and mounting pitch are calibrated.
    3. Earth is approximated as a sphere.
    4. Atmospheric refraction is ignored.

    Geometry:
        f_y = (H/2) / tan(FOV_v/2)
        delta = atan((y_h - c_y) / f_y)
        dip   = camera_pitch + delta

        h = R * (sec(dip) - 1)

    The exact spherical-Earth relation comes from:
        cos(dip) = R / (R + h)
    """
    cy = image_height / 2.0

    f_y = (image_height / 2.0) / math.tan(
        math.radians(VERTICAL_FOV_DEG / 2.0)
    )

    # Positive image displacement is downward.
    delta = math.atan2(horizon_y - cy, f_y)

    # Convert the image-relative horizon angle into dip below local horizontal.
    dip = math.radians(CAMERA_PITCH_DEG) + delta

    # A non-positive dip is not a valid geometric-horizon altitude estimate.
    if dip <= 0:
        return None, math.degrees(dip)

    height = EARTH_RADIUS_M * (1.0 / math.cos(dip) - 1.0)

    return height, math.degrees(dip)


while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    frame = cv2.resize(frame, (320, 240))
    h, w, _ = frame.shape

    # -----------------------------
    # 1. Sky / ground segmentation
    # -----------------------------
    b, g, r = cv2.split(frame)

    blueness = b.astype(np.float32) / (r + g + b + 1)
    blueness = np.uint8(blueness * 255)

    _, binary = cv2.threshold(
        blueness,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # -----------------------------
    # 2. Extract the horizon boundary
    # -----------------------------
    # For each image column, find the first sky pixel. This gives
    # a set of points lying close to the sky/ground boundary.
    horizon_points = []

    for x in range(w):
        sky_indices = np.where(binary[:, x] == 255)[0]

        if len(sky_indices) > 0:
            y = int(sky_indices[0])

            # Ignore points touching the image border.
            if 2 < y < h - 2:
                horizon_points.append((x, y))

    if len(horizon_points) > 20:
        points = np.asarray(horizon_points, dtype=np.float32)

        # Robust line fit: y = m*x + c
        line = cv2.fitLine(
            points,
            cv2.DIST_L2,
            0,
            0.01,
            0.01
        )

        vx, vy, x0, y0 = [float(v) for v in line]

        if abs(vx) > 1e-6:
            slope = vy / vx
            intercept = y0 - slope * x0

            # Horizon row at the optical center.
            cx = w / 2.0
            horizon_y = slope * cx + intercept

            # -----------------------------
            # 3. Roll estimation
            # -----------------------------
            roll = math.degrees(math.atan2(vy, vx))

            # -----------------------------
            # 4. Height estimation
            # -----------------------------
            height_m, horizon_dip_deg = estimate_height_from_horizon(
                horizon_y,
                h
            )

            # Draw the fitted horizon line.
            length = 500
            angle = math.atan2(vy, vx)

            x1 = int(cx - length * math.cos(angle))
            y1 = int(horizon_y - length * math.sin(angle))
            x2 = int(cx + length * math.cos(angle))
            y2 = int(horizon_y + length * math.sin(angle))

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw detected horizon points.
            for px, py in horizon_points[::5]:
                cv2.circle(frame, (px, py), 1, (255, 255, 0), -1)

            cv2.putText(
                frame,
                f"Roll: {roll:.2f} deg",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Horizon Y: {horizon_y:.1f} px",
                (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            if height_m is not None:
                cv2.putText(
                    frame,
                    f"Estimated Height: {height_m:.1f} m",
                    (10, 66),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Horizon Dip: {horizon_dip_deg:.3f} deg",
                    (10, 88),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )
            else:
                cv2.putText(
                    frame,
                    "Height: calibrate camera / horizon not valid",
                    (10, 66),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 0, 255),
                    2
                )

    cv2.imshow("Horizon Detection + Height Estimation", frame)
    cv2.imshow("Sky-Ground Mask", binary)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
