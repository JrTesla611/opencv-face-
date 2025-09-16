"""
Face Pose Estimation with MediaPipe and OpenCV
----------------------------------------------
Detects head pose (pitch, yaw, roll) using MediaPipe FaceMesh and OpenCV.
Draws 3D axes from the nose tip for visualization.
"""

import cv2
import mediapipe as mp
import time
import math
import numpy as np
import argparse

# ----------------- Constants -----------------
MODEL_POINTS = np.array([
    [0.0, 0.0, 0.0],        # Nose tip
    [0.0, -63.6, -12.5],    # Chin
    [-43.3, 32.7, -26.0],   # Left eye left corner
    [43.3, 32.7, -26.0],    # Right eye right corner
    [-28.9, -28.9, -24.1],  # Left Mouth corner
    [28.9, -28.9, -24.1]    # Right mouth corner
], dtype=np.float64)

LM_IDX = {
    "nose_tip": 1,
    "chin": 199,
    "left_eye": 33,
    "right_eye": 263,
    "mouth_left": 61,
    "mouth_right": 291
}

# ----------------- Functions -----------------
def get_2d_points(landmarks, img_w, img_h):
    """Get 2D pixel coordinates of key face landmarks."""
    return np.array([(int(landmarks[LM_IDX[k]].x * img_w),
                      int(landmarks[LM_IDX[k]].y * img_h)) for k in LM_IDX], dtype=np.float64)

def rotation_vector_to_euler(rvec):
    """Convert rotation vector to Euler angles (degrees)."""
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0,0]*R[0,0] + R[1,0]*R[1,0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(R[2,1], R[2,2])
        y = math.atan2(-R[2,0], sy)
        z = math.atan2(R[1,0], R[0,0])
    else:
        x = math.atan2(-R[1,2], R[1,1])
        y = math.atan2(-R[2,0], sy)
        z = 0
    return np.degrees([x, y, z])

def draw_axes(img, rvec, tvec, camera_matrix, dist_coeffs, origin_2d):
    """Draw X (red), Y (green), Z (blue) axes from a 2D origin point."""
    axis = np.float32([[50,0,0],[0,50,0],[0,0,50]]).reshape(-1,3)
    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, camera_matrix, dist_coeffs)
    colors = [(0,0,255), (0,255,0), (255,0,0)]
    for pt, color in zip(imgpts, colors):
        cv2.line(img, tuple(origin_2d.astype(int)), tuple(pt.ravel().astype(int)), color, 2)

# ----------------- Main -----------------
def main(camera_idx=0, window_name="Face Pose Estimation", max_faces=1):
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(camera_idx)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    prev_time = time.time()

    with mp_face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5) as face_mesh:

        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot access camera.")
            return
        h, w = frame.shape[:2]
        focal_length = w
        center = (w/2, h/2)
        camera_matrix = np.array([[focal_length,0,center[0]],
                                  [0,focal_length,center[1]],
                                  [0,0,1]], dtype=np.float64)
        dist_coeffs = np.zeros((4,1))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        face_landmarks,
                        mp_face_mesh.FACEMESH_TESSELATION,
                        mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1),
                        mp_drawing.DrawingSpec(color=(0,200,255), thickness=1)
                    )

                    image_points = get_2d_points(face_landmarks.landmark, w, h)
                    success, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points,
                                                       camera_matrix, dist_coeffs,
                                                       flags=cv2.SOLVEPNP_ITERATIVE)
                    if success:
                        draw_axes(frame, rvec, tvec, camera_matrix, dist_coeffs, image_points[0])
                        pitch, yaw, roll = rotation_vector_to_euler(rvec)
                        cv2.putText(frame, f"Pitch: {pitch:.1f}", (w-250,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)
                        cv2.putText(frame, f"Yaw:   {yaw:.1f}", (w-250,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)
                        cv2.putText(frame, f"Roll:  {roll:.1f}", (w-250,90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)

            curr_time = time.time()
            fps = 1 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(frame, f'FPS: {int(fps)}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Pose Estimation with MediaPipe and OpenCV")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default=0)")
    parser.add_argument("--faces", type=int, default=1, help="Max number of faces to track")
    args = parser.parse_args()

    main(camera_idx=args.camera, max_faces=args.faces)

