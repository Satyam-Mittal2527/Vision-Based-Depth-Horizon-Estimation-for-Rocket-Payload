import os
import gc
import time
from statistics import median

import numpy as np
import torch
import cv2
import depth_pro




print("Loading Depth-Pro model...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, transform = depth_pro.create_model_and_transforms()

if device.type == "cuda":
    model = model.to(device).half()
else:
    model = model.to(device)

model.eval()

print(f"Using device: {device}")




cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit()

FOV_DEG = 75.0


def compute_f_px_from_fov(width_px, fov_deg):
    return 0.5 * width_px / np.tan(0.5 * np.deg2rad(fov_deg))


def normalize_depth_for_display(depth_np):
    lo, hi = np.percentile(depth_np, (2, 98))
    img = np.clip(depth_np, lo, hi)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    return (255 * img).astype(np.uint8)




print("Starting Depth-Pro live feed...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

   
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w, _ = rgb.shape
    f_px = compute_f_px_from_fov(w, FOV_DEG)

    input_t = transform(rgb).unsqueeze(0).to(device)

    if device.type == "cuda":
        input_t = input_t.half()

    with torch.no_grad():
        pred = model.infer(input_t, f_px=f_px)
        depth_m = pred["depth"].squeeze().detach().cpu().numpy()

    if depth_m.shape[::-1] != (w, h):
        depth_m = cv2.resize(depth_m, (w, h))

    depth_u8 = normalize_depth_for_display(depth_m)
    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)

    overlay = cv2.addWeighted(frame, 0.5, depth_color, 0.5, 0)

    

    pw, ph = int(w * 0.15), int(h * 0.15)
    cx, cy = w // 2, h // 2

    xmin = cx - pw // 2
    xmax = cx + pw // 2
    ymin = cy - ph // 2
    ymax = cy + ph // 2

    patch = depth_m[ymin:ymax, xmin:xmax]
    dist_m = float(median(patch.ravel())) if patch.size else 0.0

    cv2.rectangle(overlay, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)

    cv2.putText(
        overlay,
        f"Dist: {dist_m:.2f} m",
        (xmin, ymin - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Depth-Pro Live", overlay)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

 
    torch.cuda.empty_cache()
    gc.collect()


cap.release()
cv2.destroyAllWindows()
