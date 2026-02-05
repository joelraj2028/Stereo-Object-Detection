import cv2
import cv2.aruco as aruco
import numpy as np
import mediapipe as mp
import math

# ~~~ INITIAL VARS ~~~
LEFT_CAMERA_INDEX = 1
RIGHT_CAMERA_INDEX = 2
GRID_SPACING_X = 1
GRID_SPACING_Y = 1  
FLOOR_LENGTH_X = 18.75
FLOOR_LENGTH_Y = 35.5

CAMERA_HEIGHT = 75.0 
CAMERA_BASELINE = 6.0 
CAMERA_DFOV = 55.0     
FRAME_WIDTH = 1280     
FRAME_HEIGHT = 720     

# ~~~ SETUP ~~~
cap_left = cv2.VideoCapture(LEFT_CAMERA_INDEX)
cap_right = cv2.VideoCapture(RIGHT_CAMERA_INDEX)

mp_hands = mp.solutions.hands

hands_left = mp_hands.Hands(static_image_mode=False,
                            max_num_hands=1,
                            min_detection_confidence=0.7,
                            min_tracking_confidence=0.7)

hands_right = mp_hands.Hands(static_image_mode=False,
                             max_num_hands=1,
                             min_detection_confidence=0.7,
                             min_tracking_confidence=0.7)

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters = aruco.DetectorParameters()

last_valid_markers_left = None
last_valid_markers_right = None

# ~~~ FUNCTIONS ~~~

def compute_focal_length_px(dfov_deg, width_px, height_px):
    dfov_rad = math.radians(dfov_deg)
    diag_px = math.hypot(width_px, height_px)
    focal_length_px = diag_px / (2 * math.tan(dfov_rad / 2))
    return focal_length_px

def triangulate_point(pt_left, pt_right, focal_px, baseline_in):
    disparity = pt_left[0] - pt_right[0]  # difference in x-coordinates (pixels)
    if disparity == 0:
        return None

    Z_in = (focal_px * baseline_in) / disparity  # depth in inches
    X_in = (pt_left[0] - FRAME_WIDTH / 2) * Z_in / focal_px
    Y_in = (pt_left[1] - FRAME_HEIGHT / 2) * Z_in / focal_px
    return np.array([X_in, Y_in, Z_in], dtype=np.float32)

def compute_plane_from_markers(marker_corners_left, marker_corners_right, focal_px, baseline_in):
    # Get points from both left and right cameras:
    p0_left = marker_corners_left[0][0][3]  # bottom-left
    p1_left = marker_corners_left[1][0][2]  # bottom-right
    p3_left = marker_corners_left[3][0][0]  # top-left

    p0_right = marker_corners_right[0][0][3]
    p1_right = marker_corners_right[1][0][2]
    p3_right = marker_corners_right[3][0][0]

    # Triangulate into 3D world coordinates
    p0_world = triangulate_point(p0_left, p0_right, focal_px, baseline_in)
    p1_world = triangulate_point(p1_left, p1_right, focal_px, baseline_in)
    p3_world = triangulate_point(p3_left, p3_right, focal_px, baseline_in)

    if p0_world is None or p1_world is None or p3_world is None:
        return None, None

    # Compute plane normal
    v1 = p1_world - p0_world
    v2 = p3_world - p0_world
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)

    return normal, p0_world

def compute_height_above_floor(point_3d, plane_normal, plane_point):
    vec = point_3d - plane_point
    distance = np.dot(vec, plane_normal)
    return abs(distance)

def detect_floor_markers(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)
    markers = {}
    if ids is not None:
        ids = ids.flatten()
        for i, marker_id in enumerate(ids):
            if marker_id in [0, 1, 2, 3]:
                markers[marker_id] = corners[i]
    return markers

def draw_floor_outline(frame, marker_corners):
    required_ids = [0, 1, 2, 3]
    if not all(mid in marker_corners for mid in required_ids):
        return
    floor_pts = [
        marker_corners[0][0][3],
        marker_corners[1][0][2],
        marker_corners[2][0][1],
        marker_corners[3][0][0]
    ]
    floor_pts = [tuple(map(int, pt)) for pt in floor_pts]
    cv2.polylines(frame, [np.array(floor_pts)], isClosed=True, color=(255, 255, 255), thickness=1)

def draw_floor_axes(frame, marker_corners):
    required_ids = [0, 1, 2, 3]
    if not all(mid in marker_corners for mid in required_ids):
        return
    pts = [
        marker_corners[0][0][3],
        marker_corners[1][0][2],
        marker_corners[2][0][1],
        marker_corners[3][0][0]
    ]
    origin = np.mean([pts[0], pts[3]], axis=0).astype(int)
    pos_x_dir = np.array(pts[3]).astype(int)
    neg_x_dir = np.array(pts[0]).astype(int)
    y_dir = np.mean([pts[1], pts[2]], axis=0).astype(int)
    cv2.line(frame, tuple(origin), tuple(pos_x_dir), (0, 0, 255), 2)
    cv2.line(frame, tuple(origin), tuple(neg_x_dir), (0, 0, 255), 2)
    cv2.line(frame, tuple(origin), tuple(y_dir), (0, 255, 0), 2)

def draw_grid(frame, marker_corners):
    required_ids = [0, 1, 2, 3]
    if not all(mid in marker_corners for mid in required_ids):
        return
    bl = marker_corners[0][0][3]
    br = marker_corners[1][0][2]
    tr = marker_corners[2][0][1]
    tl = marker_corners[3][0][0]
    cl = np.mean([bl, tl], axis=0).astype(int)
    cr = np.mean([br, tr], axis=0).astype(int)

    for i in range(1, int(-(FLOOR_LENGTH_Y // -GRID_SPACING_X))):
        alpha = i * GRID_SPACING_X / FLOOR_LENGTH_Y
        pt1 = (1 - alpha) * bl + alpha * br
        pt2 = (1 - alpha) * tl + alpha * tr
        cv2.line(frame, tuple(pt1.astype(int)), tuple(pt2.astype(int)), (60, 60, 60), 1)

    X_AXIS_LENGTH = FLOOR_LENGTH_X / 2

    for j in range(1, int(-(X_AXIS_LENGTH // -GRID_SPACING_Y))):
        beta = j * GRID_SPACING_Y / X_AXIS_LENGTH
        pt1 = (1 - beta) * cl + beta * tl
        pt2 = (1 - beta) * cr + beta * tr
        cv2.line(frame, tuple(pt1.astype(int)), tuple(pt2.astype(int)), (60, 60, 60), 1)

    for k in range(1, int(-(X_AXIS_LENGTH // -GRID_SPACING_Y))):
        beta = k * GRID_SPACING_Y / X_AXIS_LENGTH
        pt1 = (1 - beta) * cl + beta * bl
        pt2 = (1 - beta) * cr + beta * br
        cv2.line(frame, tuple(pt1.astype(int)), tuple(pt2.astype(int)), (60, 60, 60), 1)

def draw_finger_points(frame, hand_landmarks):
    h, w, _ = frame.shape
    knuckle = hand_landmarks.landmark[5]
    fingertip = hand_landmarks.landmark[8]

    knuckle_pos = (int(knuckle.x * w), int(knuckle.y * h))
    fingertip_pos = (int(fingertip.x * w), int(fingertip.y * h))

    cv2.circle(frame, knuckle_pos, 8, (255, 0, 0), -1)
    cv2.circle(frame, fingertip_pos, 8, (255, 20, 20), -1)
    cv2.line(frame, tuple(knuckle_pos), tuple(fingertip_pos), (100, 0, 0), 3)

    cv2.putText(frame, 'Knuckle', (knuckle_pos[0] + 10, knuckle_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.putText(frame, 'Tip', (fingertip_pos[0] + 10, fingertip_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 20, 20), 1)

def detect_and_remember_floor_markers(frame, last_valid_markers):
    markers = detect_floor_markers(frame)
    if len(markers) >= 4:
        return markers
    else:
        return last_valid_markers

focal_px = compute_focal_length_px(CAMERA_DFOV, FRAME_WIDTH, FRAME_HEIGHT)

# ~~~ MAIN LOOP ~~~

while True:
    ret_l, frame_l = cap_left.read()
    ret_r, frame_r = cap_right.read()
    if not ret_l or not ret_r:
        break

    frame_l_clean = frame_l.copy()
    frame_r_clean = frame_r.copy()

    markers_left = detect_and_remember_floor_markers(frame_l_clean, last_valid_markers_left)
    markers_right = detect_and_remember_floor_markers(frame_r_clean, last_valid_markers_right)

    if len(detect_floor_markers(frame_l_clean)) >= 4:
        last_valid_markers_left = markers_left
    if len(detect_floor_markers(frame_r_clean)) >= 4:
        last_valid_markers_right = markers_right

    results_l = hands_left.process(cv2.cvtColor(frame_l_clean, cv2.COLOR_BGR2RGB))
    results_r = hands_right.process(cv2.cvtColor(frame_r_clean, cv2.COLOR_BGR2RGB))

    if markers_left:
        draw_grid(frame_l, markers_left)
        draw_floor_outline(frame_l, markers_left)
        draw_floor_axes(frame_l, markers_left)
    if markers_right:
        draw_grid(frame_r, markers_right)
        draw_floor_outline(frame_r, markers_right)
        draw_floor_axes(frame_r, markers_right)

    if results_l.multi_hand_landmarks:
        for hl in results_l.multi_hand_landmarks:
            draw_finger_points(frame_l, hl)

    if results_r.multi_hand_landmarks:
        for hl in results_r.multi_hand_landmarks:
            draw_finger_points(frame_r, hl)

    if results_l.multi_hand_landmarks and results_r.multi_hand_landmarks:
        fingertip_lm_left = results_l.multi_hand_landmarks[0].landmark[8]
        fingertip_lm_right = results_r.multi_hand_landmarks[0].landmark[8]

        pt_left = (int(fingertip_lm_left.x * FRAME_WIDTH), int(fingertip_lm_left.y * FRAME_HEIGHT))
        pt_right = (int(fingertip_lm_right.x * FRAME_WIDTH), int(fingertip_lm_right.y * FRAME_HEIGHT))

        point_3d = triangulate_point(pt_left, pt_right, focal_px, CAMERA_BASELINE)

        # Correct: Use BOTH left + right markers for plane computation:
        if point_3d is not None and last_valid_markers_left and last_valid_markers_right:
            floor_normal, floor_point = compute_plane_from_markers(
                last_valid_markers_left, last_valid_markers_right, focal_px, CAMERA_BASELINE)

            if floor_normal is not None and floor_point is not None:
                height_above_floor = compute_height_above_floor(point_3d, floor_normal, floor_point)

                # --- Display (X, Y, Z) coordinates ---
                X_in, Y_in, Z_in = point_3d
                coord_text = f"Coords: X={Y_in:.2f} in, Y={-(X_in-17.75):.2f} in, Z={height_above_floor-20.0:.2f} in"

                cv2.putText(frame_l, coord_text, (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame_r, coord_text, (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                # Plane calculation failed
                cv2.putText(frame_l, "3D Coord unavailable", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame_r, "3D Coord unavailable", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Left Camera Debug", frame_l)
    cv2.imshow("Right Camera Debug", frame_r)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap_left.release()
cap_right.release()
cv2.destroyAllWindows() 