import cv2
import mediapipe as mp
import pyautogui
import threading
import time

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

hand_detector = mp.solutions.hands.Hands(
    model_complexity=1,           # more accurate finger detection
    min_detection_confidence=0.6, # easier to find hand
    min_tracking_confidence=0.5,  # easier to keep tracking
    max_num_hands=1
)
# CLAHE for contrast enhancement — helps in dim/uneven lighting
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
drawing_utils = mp.solutions.drawing_utils
screen_width, screen_height = pyautogui.size()

latest_frame = None
frame_lock = threading.Lock()

def capture_frames():
    global latest_frame
    while True:
        ret, frame = cap.read()
        if ret and frame is not None:
            frame = cv2.flip(frame, 1)
            with frame_lock:
                latest_frame = frame

threading.Thread(target=capture_frames, daemon=True).start()

def dist(lm1, lm2):
    return ((lm1.x - lm2.x) ** 2 + (lm1.y - lm2.y) ** 2) ** 0.5

def draw_guide(frame):
    guide = [
        ("Move",         "Index finger",           (0, 255, 255)),
        ("Left Click",   "Index + Thumb pinch",    (0, 255, 0)),
        ("Right Click",  "Middle + Thumb pinch",   (0, 165, 255)),
        ("Double Click", "2x quick pinch",         (255, 255, 0)),
        ("Drag",         "Hold pinch + move",      (255, 100, 100)),
        ("Scroll",       "Index + Middle + move",  (255, 0, 255)),
    ]
    for i, (action, gesture, color) in enumerate(guide):
        y = 30 + i * 22
        cv2.putText(frame, f"{action}: {gesture}", (frame.shape[1]-370, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

prev_x, prev_y = 0, 0
smoothing = 0.7

click_cooldown    = 0
rclick_cooldown   = 0
last_click_time   = 0
double_click_gap  = 0.35  # seconds between two clicks to count as double

drag_mode         = False
drag_hold_frames  = 0
DRAG_THRESHOLD    = 18    # frames to hold before drag starts

prev_scroll_y     = None
mode_label        = "MOVE"
mode_color        = (0, 255, 255)

while True:
    with frame_lock:
        if latest_frame is None:
            continue
        frame = latest_frame.copy()

    frame_height, frame_width, _ = frame.shape

    # enhance contrast per channel so fingers stand out in any lighting
    small = cv2.resize(frame, (480, 360))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    rgb_frame = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    output = hand_detector.process(rgb_frame)
    rgb_frame.flags.writeable = True

    draw_guide(frame)

    hands = output.multi_hand_landmarks
    if hands:
        for hand in hands:
            drawing_utils.draw_landmarks(frame, hand)
            landmarks = hand.landmark

            index_lm  = landmarks[8]
            thumb_lm  = landmarks[4]
            middle_lm = landmarks[12]

            # bounding box around hand so user knows it's detected
            xs = [int(lm.x * frame_width)  for lm in landmarks]
            ys = [int(lm.y * frame_height) for lm in landmarks]
            cv2.rectangle(frame, (min(xs)-15, min(ys)-15), (max(xs)+15, max(ys)+15), (0,200,0), 2)

            for lm, color in [
                (index_lm,  (0, 255, 255)),
                (thumb_lm,  (0, 255, 0)),
                (middle_lm, (255, 0, 255)),
            ]:
                cx, cy = int(lm.x * frame_width), int(lm.y * frame_height)
                cv2.circle(frame, (cx, cy), 14, color, -1)       # filled dot
                cv2.circle(frame, (cx, cy), 16, (255,255,255), 2) # white outline

            pinch_left   = dist(index_lm, thumb_lm)  < 0.04
            pinch_right  = dist(middle_lm, thumb_lm) < 0.04
            pinch_scroll = dist(index_lm, middle_lm) < 0.05

            index_x = screen_width  * index_lm.x
            index_y = screen_height * index_lm.y

            if pinch_right and not pinch_left:
                # --- RIGHT CLICK ---
                prev_scroll_y = None
                drag_hold_frames = 0
                if drag_mode:
                    pyautogui.mouseUp()
                    drag_mode = False
                if rclick_cooldown == 0:
                    pyautogui.rightClick()
                    rclick_cooldown = 25
                mode_label = "RIGHT CLICK"
                mode_color = (0, 165, 255)

            elif pinch_left and not pinch_right:
                # --- LEFT CLICK / DOUBLE CLICK / DRAG ---
                prev_scroll_y = None
                drag_hold_frames += 1

                if drag_hold_frames >= DRAG_THRESHOLD:
                    # DRAG MODE
                    if not drag_mode:
                        pyautogui.mouseDown()
                        drag_mode = True
                    smooth_x = prev_x + (index_x - prev_x) * smoothing
                    smooth_y = prev_y + (index_y - prev_y) * smoothing
                    pyautogui.moveTo(smooth_x, smooth_y)
                    prev_x, prev_y = smooth_x, smooth_y
                    mode_label = "DRAG"
                    mode_color = (255, 100, 100)
                else:
                    mode_label = "CLICK"
                    mode_color = (0, 255, 0)

            elif pinch_scroll:
                # --- SCROLL ---
                if drag_mode:
                    pyautogui.mouseUp()
                    drag_mode = False
                drag_hold_frames = 0
                cur_y = index_lm.y
                if prev_scroll_y is not None:
                    delta = cur_y - prev_scroll_y
                    if abs(delta) > 0.003:
                        speed = int(delta * -30)
                        pyautogui.scroll(speed)
                prev_scroll_y = cur_y
                mode_label = "SCROLL"
                mode_color = (255, 0, 255)

            else:
                # --- RELEASE click/drag, detect single vs double click ---
                if drag_mode:
                    pyautogui.mouseUp()
                    drag_mode = False

                if 0 < drag_hold_frames < DRAG_THRESHOLD and click_cooldown == 0:
                    now = time.time()
                    if now - last_click_time < double_click_gap:
                        pyautogui.doubleClick()
                        mode_label = "DOUBLE CLICK"
                        mode_color = (255, 255, 0)
                    else:
                        pyautogui.click()
                        mode_label = "CLICK"
                        mode_color = (0, 255, 0)
                    last_click_time = now
                    click_cooldown = 15

                drag_hold_frames = 0
                prev_scroll_y = None

                # MOVE
                smooth_x = prev_x + (index_x - prev_x) * smoothing
                smooth_y = prev_y + (index_y - prev_y) * smoothing
                pyautogui.moveTo(smooth_x, smooth_y)
                prev_x, prev_y = smooth_x, smooth_y
                if mode_label not in ("DOUBLE CLICK", "CLICK"):
                    mode_label = "MOVE"
                    mode_color = (0, 255, 255)

            if click_cooldown > 0:
                click_cooldown -= 1
            if rclick_cooldown > 0:
                rclick_cooldown -= 1
            if click_cooldown == 0 and mode_label in ("DOUBLE CLICK", "CLICK"):
                mode_label = "MOVE"
                mode_color = (0, 255, 255)
    else:
        if drag_mode:
            pyautogui.mouseUp()
            drag_mode = False

    cv2.putText(frame, mode_label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, mode_color, 3)
    cv2.imshow('Virtual Mouse', frame)
    cv2.waitKey(1)
