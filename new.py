from ultralytics import YOLO
import cv2

# Load YOLOv8 small model (more accurate than nano)
model = YOLO("yolov8s.pt")

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

# Optional: set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow("Detection System", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection with confidence threshold 0.5
    results = model(frame, conf=0.5)
    annotated_frame = results[0].plot()

    # Counters for selected classes
    people_count = 0
    car_count = 0
    bike_count = 0
    cycle_count = 0

    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            # COCO classes: 0=person,1=bicycle,2=car,3=motorcycle
            if cls == 0:
                people_count += 1
            elif cls == 1:
                cycle_count += 1
            elif cls == 2:
                car_count += 1
            elif cls == 3:
                bike_count += 1

    # Display counts
    cv2.putText(
        annotated_frame,
        f"People: {people_count} | Cycles: {cycle_count} | Bikes: {bike_count} | Cars: {car_count}",
        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )

    # Show detection window
    cv2.resizeWindow("Detection System", 1280, 720)
    cv2.imshow("Detection System", annotated_frame)

    # Exit loop with 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
