import cv2
import numpy as np
import time
import math
from djitellopy import Tello

# --- Tello Drone Setup ---
# The Tello drone will be initialized here.
# NOTE: Connect to the Tello's Wi-Fi network before running this script.
tello = Tello()
tello.connect()
print(f"Tello battery: {tello.get_battery()}%")

# Enable the drone's video stream
tello.streamon()

# --- Drawing Surface and Path Variables ---
# The drawing surface dimensions.
DRAWING_WIDTH = 960
DRAWING_HEIGHT = 720
# Conversion factor from pixels to centimeters.
SCALE_FACTOR = 0.5  # 1 pixel = 0.5 cm
# The constant speed the drone will fly at while tracing the path (in cm/s).
MOVEMENT_SPEED = 40  # Can be between 10 and 100 cm/s

# Global variables for drawing
drawing = False
path_points_param = []
start_point = None

# Create a blank black image for the drawing surface
img = np.zeros((DRAWING_HEIGHT, DRAWING_WIDTH, 3), np.uint8)
cv2.namedWindow('Tello Tracer')


# --- Mouse Callback Function ---
# This function is called every time a mouse event occurs on the window.
def draw_path(event, x, y, flags, param):
    """
    Handles mouse events to draw a path and record coordinates.
    """
    global drawing, path_points_param, start_point, img

    if event == cv2.EVENT_LBUTTONDOWN:
        # Left mouse button is pressed down, start drawing
        drawing = True
        path_points = [(x, y)]
        start_point = (x, y)
        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)  # Mark the start point in green
        print(f"Drawing started at ({x}, {y})")

    elif event == cv2.EVENT_MOUSEMOVE:
        # Mouse is moving, if drawing is active, add the point to the path
        if drawing:
            current_point = (x, y)
            # Add a check to ensure we don't add the same point repeatedly
            if not path_points or path_points[-1] != current_point:
                path_points.append(current_point)
                # Draw a line from the last point to the current point for continuous drawing
                cv2.line(img, path_points[-2], current_point, (255, 255, 255), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        # Left mouse button is released, stop drawing
        drawing = False
        print("Drawing complete.")

        # Mark the end point in red
        if path_points:
            end_point = path_points[-1]
            cv2.circle(img, end_point, 5, (0, 0, 255), -1)


# Bind the mouse callback function to the window
cv2.setMouseCallback('Tello Tracer', draw_path)


# --- Flight Function ---
def fly_path_by_time():
    """
    Translates the drawn path into time-based Tello flight commands.
    """
    if not path_points_param or len(path_points_param) < 2:
        print("No path drawn or path is too short. Please draw a path first.")
        return

    try:
        print("Taking off...")
        tello.takeoff()
        time.sleep(1)  # Give the drone a moment to stabilize

        print(f"Starting flight at a speed of {MOVEMENT_SPEED} cm/s...")

        for i in range(len(path_points_param) - 1):
            start_x, start_y = path_points_param[i]
            end_x, end_y = path_points_param[i + 1]

            # Calculate the change in screen coordinates
            delta_pixels_x = end_x - start_x
            delta_pixels_y = end_y - start_y

            # Convert pixel change to cm
            dx_cm = delta_pixels_x * SCALE_FACTOR
            dy_cm = delta_pixels_y * SCALE_FACTOR

            # Calculate total distance for this segment
            distance = math.sqrt(dx_cm ** 2 + dy_cm ** 2)

            if distance > 0:
                # Calculate the time needed to travel the distance at MOVEMENT_SPEED
                duration = distance / MOVEMENT_SPEED

                # Calculate the velocity components for send_rc_control
                # Clamp velocities to the Tello's valid range of -100 to 100
                lr_velocity = int(np.clip((dx_cm / duration), -100, 100))
                fb_velocity = int(np.clip((-dy_cm / duration), -100, 100))  # Invert Y-axis

                # Send the continuous RC command
                tello.send_rc_control(lr_velocity, fb_velocity, 0, 0)

                # Wait for the calculated duration for the drone to complete the segment
                time.sleep(duration)

        # After the loop, send a stop command to the drone
        print("Path complete. Stopping drone movement.")
        tello.send_rc_control(0, 0, 0, 0)
        time.sleep(1)  # Give the drone a moment to hover

        print("Landing.")
        tello.land()

    except Exception as e:
        print(f"An error occurred: {e}")
        tello.land()


# --- Main Program Loop ---
while True:
    # Get a frame from the Tello video stream
    frame = tello.get_frame_read().frame

    # Resize the frame to match the height of the drawing surface
    frame = cv2.resize(frame, (int(DRAWING_HEIGHT * (4.0 / 3.0)), DRAWING_HEIGHT))

    # Combine the drawing surface and the drone's camera feed side-by-side
    combined_img = np.hstack((img, frame))

    # Display the combined interface
    cv2.imshow('Tello Tracer', combined_img)

    # Listen for key presses
    key = cv2.waitKey(1) & 0xFF

    # Press 'f' to start the flight
    if key == ord('f'):
        print("Initiating flight...")
        fly_path_by_time()
        # Reset the drawing surface after flight
        img = np.zeros((DRAWING_HEIGHT, DRAWING_WIDTH, 3), np.uint8)
        path_points_param = []

    # Press 'c' to clear the drawing surface
    if key == ord('c'):
        print("Clearing drawing surface...")
        img = np.zeros((DRAWING_HEIGHT, DRAWING_WIDTH, 3), np.uint8)
        path_points_param = []

    # Press 'q' to quit the application
    if key == ord('q'):
        print("Quitting application.")
        tello.streamoff()
        break

cv2.destroyAllWindows()
