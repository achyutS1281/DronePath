import threading
import multiprocessing
import cv2
import numpy as np
import time
import math
from djitellopy import Tello
import queue

# --- Global Variables for Drawing and UI ---
DRAWING_WIDTH = 960
DRAWING_HEIGHT = 720
SCALE_FACTOR = 0.5
MOVEMENT_SPEED = 40
YAW_MULTIPLIER = 2.0
drawing = False
path_points = []
img = np.zeros((DRAWING_HEIGHT, DRAWING_WIDTH, 3), np.uint8)


# --- Mouse Callback Function ---
def draw_path(event, x, y, flags, param, ):
    """Handles mouse events to draw a path and record coordinates."""
    global drawing, path_points
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        path_points = [(x, y)]
        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            current_point = (x, y)
            if not path_points or path_points[-1] != current_point:
                path_points.append(current_point)
                cv2.line(img, path_points[-2], current_point, (255, 255, 255), 2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        if path_points:
            end_point = path_points[-1]
            cv2.circle(img, end_point, 5, (0, 0, 255), -1)


# --- Flight Data Calculation (Separate Process) ---
def calculate_path_commands(path_points_param, scale_factor, movement_speed, yaw_multiplier, command_queue):
    global path_points
    """
    Calculates flight commands and puts them into a queue.
    This process is purely for calculation and does not block.
    """
    if not path_points_param or len(path_points_param) < 2:
        print("No path drawn or path is too short.")
        return

    try:
        command_queue.put({'cmd': 'takeoff'})

        start_x, start_y = path_points_param[0]
        end_x, end_y = path_points_param[1]

        dx_cm = (end_x - start_x) * scale_factor
        dy_cm = (end_y - start_y) * scale_factor
        last_angle = math.degrees(math.atan2(-dy_cm, dx_cm))

        for i in range(len(path_points_param) - 1):
            start_x, start_y = path_points_param[i]
            end_x, end_y = path_points_param[i + 1]

            delta_pixels_x = end_x - start_x
            delta_pixels_y = end_y - start_y
            dx_cm = delta_pixels_x * scale_factor
            dy_cm = delta_pixels_y * scale_factor
            distance = math.sqrt(dx_cm ** 2 + dy_cm ** 2)

            if distance > 0:
                duration = distance / movement_speed
                lr_velocity = int(np.clip((dx_cm / duration), -100, 100))
                fb_velocity = int(np.clip((-dy_cm / duration), -100, 100))
                target_angle = math.degrees(math.atan2(-dy_cm, dx_cm))
                angle_diff = target_angle - last_angle
                if angle_diff > 180:
                    angle_diff -= 360
                elif angle_diff < -180:
                    angle_diff += 360
                yaw_velocity = int(np.clip(angle_diff * yaw_multiplier, -100, 100))

                # Put the calculated command and duration into the queue, along with the segment points
                command_queue.put({
                    'cmd': 'move',
                    'args': [lr_velocity, fb_velocity, 0, yaw_velocity],
                    'duration': duration,
                    'points': (path_points_param[i], path_points_param[i + 1])
                })

                last_angle = target_angle

        command_queue.put({'cmd': 'land'})

    except Exception as e:
        print(f"An error occurred in flight_calculator_process: {e}")
        command_queue.put({'cmd': 'land'})


# --- Tello Worker Thread (New Component) ---
# --- Tello Worker Thread (Corrected) ---
# noinspection PyShadowingNames
def tello_worker(tello_command_queue, tello_instance, running_event, clear_event, shared_img):
    global path_points
    """
    Handles all communication with the Tello drone, including video stream and commands.
    """
    try:
        tello_instance.streamon()

        # Variables for controlling flight segments
        current_segment_end_time = 0
        current_segment_velocities = [0, 0, 0, 0]
        is_flying = False
        current_yaw_angle = 0
        target_yaw_angle = 0
        while running_event.is_set():
            # Check for new commands only if the current segment is completed
            if time.time() >= current_segment_end_time:
                try:
                    command = tello_command_queue.get_nowait()
                    cmd = command.get('cmd')

                    if cmd == 'takeoff':
                        tello_instance.takeoff()
                        is_flying = True
                        current_segment_end_time = time.time() + 1
                        current_segment_velocities = [0, 0, 0, 0]  # Hover after takeoff
                    elif cmd == 'move':
                        current_segment_velocities = command.get('args')
                        duration = command.get('duration')
                        points = command.get('points')
                        cv2.line(shared_img, points[0], points[1], (0, 255, 0), 2)
                        current_segment_end_time = time.time() + duration
                        start_x, start_y = points[0]
                        end_x, end_y = points[1]

                        dx_cm = (end_x - start_x) * SCALE_FACTOR
                        dy_cm = (end_y - start_y) * SCALE_FACTOR
                        target_yaw_angle = math.degrees(math.atan2(dy_cm, dx_cm))
                    elif cmd == 'land':
                        tello_instance.send_rc_control(0, 0, 0, 0)  # Stop any movement
                        time.sleep(1)
                        tello_instance.land()
                        is_flying = False
                        current_segment_velocities = [0, 0, 0, 0]
                        clear_event.set()

                except queue.Empty:
                    # No new commands, continue with the current state
                    pass

            # Flight control logic: Send the current RC command if flying
            if is_flying:
                yaw_error = target_yaw_angle - current_yaw_angle
                if yaw_error > 180:
                    yaw_error -= 360
                elif yaw_error < -180:
                    yaw_error += 360
                current_yaw_angle = tello_instance.get_yaw()
                yaw_velocity = int(np.clip(yaw_error * YAW_MULTIPLIER, -100, 100))
                current_segment_velocities[3] = yaw_velocity
                current_segment_velocities[3] = 0
                tello_instance.send_rc_control(*current_segment_velocities)
            if clear_event.is_set():
                img_new = np.zeros((DRAWING_HEIGHT, DRAWING_WIDTH, 3), np.uint8)
                path_points = []
                shared_img_container['img'] = img_new
                shared_img = img_new  # Reset the shared image
                clear_event.clear()
            # Update the video feed
            frame = tello_instance.get_frame_read().frame
            frame = cv2.resize(frame, (int(DRAWING_HEIGHT * (4.0 / 3.0)), DRAWING_HEIGHT))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Create the final image with the shared drawing surface
            combined_img = np.hstack((shared_img, frame))
            cv2.imshow('Tello Tracer', combined_img)

            # A very short sleep to allow the main thread's UI to update
            time.sleep(0.01)

    except Exception as e:
        print(f"An error occurred in tello_worker: {e}")
        try:
            tello_instance.land()
        except:
            pass
        tello_instance.streamoff()


# --- Main Program Execution ---
if __name__ == '__main__':
    # Initialize shared resources
    manager = multiprocessing.Manager()
    tello_command_queue = multiprocessing.Queue()
    running_event = threading.Event()
    running_event.set()
    clear_event = threading.Event()
    # Create the single Tello instance
    tello = Tello()
    tello.connect()
    print(f"Tello battery: {tello.get_battery()}%")

    # Create the shared memory image
    # Note: cv2 functions need numpy arrays, so we can't use manager.list directly
    with multiprocessing.Manager() as manager:
        # Create a shared list to hold the numpy array data
        shared_list = manager.list()
        shared_list.append(np.zeros((DRAWING_HEIGHT, DRAWING_WIDTH, 3), np.uint8))

        # This is a bit of a hack to get a mutable numpy array, but it works
        shared_img_container = {'img': shared_list[0]}

        # Start the Tello worker thread
        worker_thread = threading.Thread(target=tello_worker,
                                         args=(tello_command_queue, tello, running_event, clear_event,
                                               shared_img_container['img']))
        worker_thread.start()

        flight_process = None

        cv2.namedWindow('Tello Tracer')
        cv2.setMouseCallback('Tello Tracer', draw_path)

        while True:
            # Update the global img from the shared container for the drawing callback
            img = shared_img_container['img']

            key = cv2.waitKey(1) & 0xFF

            if key == ord('f'):
                if flight_process is None or not flight_process.is_alive():
                    print("Initiating flight...")
                    # Update the shared image with the current path points
                    shared_img_container['img'] = img

                    flight_process = multiprocessing.Process(
                        target=calculate_path_commands,
                        args=(path_points, SCALE_FACTOR, MOVEMENT_SPEED, YAW_MULTIPLIER, tello_command_queue)
                    )
                    flight_process.start()
                else:
                    print("Flight process is already running.")

            if key == ord('c'):
                clear_event.set()
            if key == ord('q'):
                print("Quitting application.")
                break

        # Clean up resources
        running_event.clear()
        worker_thread.join()
        if flight_process and flight_process.is_alive():
            flight_process.terminate()

        cv2.destroyAllWindows()
