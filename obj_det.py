import cv2
from ultralytics import YOLO

# Load the ultra-fast nano model optimized for CPU
model = YOLO("yolo11n.pt") 

# Open camera stream
cap = cv2.VideoCapture(0)
cv2.namedWindow("Visual Navigation AI")

BTN_X1, BTN_Y1 = 20, 20
BTN_X2, BTN_Y2 = 120, 60

should_exit = False

    # 2. Mouse click callback function
def handle_click(event, x, y, flags, param):
    global should_exit
    if event == cv2.EVENT_LBUTTONDOWN:  # Left mouse button click
            # Check if the click occurred inside the button box
        if BTN_X1 <= x <= BTN_X2 and BTN_Y1 <= y <= BTN_Y2:
            should_exit = True

cv2.setMouseCallback("Visual Navigation AI", handle_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Red rectangle
    cv2.rectangle(frame, (BTN_X1, BTN_Y1), (BTN_X2, BTN_Y2), (0, 0, 200), -1)
    # White "EXIT" text
    cv2.putText(frame, "EXIT", (BTN_X1 + 15, BTN_Y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    height, width, _ = frame.shape
    # Divide the screen into 3 horizontal zones (Left, Center, Right)
    left_boundary = int(width * 0.33)
    right_boundary = int(width * 0.66)

    # Run blazing fast inference at 320px width
    results = model(frame, imgsz=320, verbose=False)

    # Track if the center path is blocked
    path_blocked = False

    for result in results:
        for box in result.boxes:
            # Get coordinates of the bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            obj_center_x = (x1 + x2) // 2
            
            # Calculate how much height the object takes up (rough proxy for distance)
            object_height_ratio = (y2 - y1) / height
            
            # Get class name (e.g., 'chair', 'person')
            class_id = int(box.cls[0])
            label = model.names[class_id]

            # Navigation Rule: If object is in the center lane and "close" (takes up > 40% height)
            if left_boundary < obj_center_x < right_boundary:
                if object_height_ratio > 0.40:
                    path_blocked = True
                    # Draw a warning box in red
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(frame, f"BLOCKING: {label}", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    continue
            
            # Normal tracking box (Green)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw lane lines on the screen for visual debugging
    cv2.line(frame, (left_boundary, 0), (left_boundary, height), (255, 255, 255), 1)
    cv2.line(frame, (right_boundary, 0), (right_boundary, height), (255, 255, 255), 1)

    # UI Feedback Direction
    if path_blocked:
        cv2.putText(frame, "STOP / TURN ALTERNATE DIRECTION", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
    else:
        cv2.putText(frame, "PATH CLEAR", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Visual Navigation AI", frame)

    # To stop execution of the process 
    if should_exit or (cv2.waitKey(1) & 0xFF == ord('q')):
        break
    if cv2.getWindowProperty("Visual Navigation AI", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
