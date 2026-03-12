import os
import sys
import argparse
import glob
import time
import threading

import cv2
import numpy as np
from ultralytics import YOLO


def exit_with_error(message):
    print(f'ERROR: {message}')
    sys.exit(1)


class LatestFrameReader:
    """Continuously read frames and keep only the newest one."""

    def __init__(self, capture):
        self.capture = capture
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame = None
        self.frame_id = 0
        self.stream_ended = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while not self.stop_event.is_set():
            ret, frame = self.capture.read()
            if not ret or frame is None:
                with self.lock:
                    self.stream_ended = True
                return

            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self, last_frame_id=None, timeout=2.0):
        deadline = None if timeout is None else time.perf_counter() + timeout

        while not self.stop_event.is_set():
            with self.lock:
                frame = self.frame
                frame_id = self.frame_id
                stream_ended = self.stream_ended

            if frame is not None and (last_frame_id is None or frame_id != last_frame_id):
                return True, frame, frame_id

            if stream_ended:
                return False, None, last_frame_id

            if deadline is not None and time.perf_counter() >= deadline:
                return False, None, last_frame_id

            time.sleep(0.001)

        return False, None, last_frame_id

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)


def build_display_frame(frame, resize, target_size=None):
    """Return a copy of the frame prepared for display plus coordinate scales."""

    if resize:
        target_w, target_h = target_size
        interpolation = cv2.INTER_AREA if target_w < frame.shape[1] or target_h < frame.shape[0] else cv2.INTER_LINEAR
        display_frame = cv2.resize(frame, (target_w, target_h), interpolation=interpolation)
    else:
        display_frame = frame.copy()

    src_h, src_w = frame.shape[:2]
    display_h, display_w = display_frame.shape[:2]
    scale_x = display_w / src_w
    scale_y = display_h / src_h

    return display_frame, scale_x, scale_y

# Define and parse user input arguments

parser = argparse.ArgumentParser()
parser.add_argument('--model', help='Path to YOLO model file (example: "runs/detect/train/weights/best.pt")',
                    required=True)
parser.add_argument('--source', help='Image source, can be image file ("test.jpg"), \
                    image folder ("test_dir"), video file ("testvid.mp4"), index of USB camera ("usb0"), or index of Picamera ("picamera0")', 
                    required=True)
parser.add_argument('--thresh', help='Minimum confidence threshold for displaying detected objects (example: "0.4")',
                    type=float,
                    default=0.5)
parser.add_argument('--resolution', help='Resolution in WxH to display inference results at (example: "640x480"), \
                    otherwise, match source resolution',
                    default=None)
parser.add_argument('--record', help='Record results from a video or camera source and save it as "demo1.avi". Must specify --resolution argument to record.',
                    action='store_true')
parser.add_argument('--imgsz', help='YOLO inference size in pixels. Lower is faster (example: "416"). '
                    'If omitted, Ultralytics uses its default inference size.',
                    type=int,
                    default=None)
parser.add_argument('--device', help='Inference device (example: "cpu", "0"). Defaults to Ultralytics auto-detect.',
                    default=None)
parser.add_argument('--skip-frames', help='Number of live frames to drop between inference passes to reduce latency.',
                    type=int,
                    default=0)

args = parser.parse_args()


# Parse user inputs
model_path = args.model
img_source = args.source
img_source_lower = img_source.lower()
min_thresh = args.thresh
user_res = args.resolution
record = args.record
inference_imgsz = args.imgsz
device = args.device
skip_frames = args.skip_frames

# Check if model file exists and is valid
if (not os.path.exists(model_path)):
    exit_with_error('Model path is invalid or model was not found. Make sure the model filename was entered correctly.')

# Load the model into memory and get labemap
model = YOLO(model_path, task='detect')
labels = model.names

# Parse input to determine if image source is a file, folder, video, or USB camera
img_ext_list = ['.jpg', '.jpeg', '.png', '.bmp']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']
source_type = None
usb_idx = None
picam_idx = None
is_http_stream = img_source_lower.startswith("http://") or img_source_lower.startswith("https://")

# Treat HTTP MJPEG streams as video sources (e.g., ustreamer)
if is_http_stream:
    source_type = "video"
elif os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    ext = ext.lower()
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        exit_with_error(f'File extension {ext} is not supported.')
elif img_source_lower.startswith('usb'):
    try:
        usb_idx = int(img_source[3:])
    except ValueError:
        exit_with_error('USB camera source must be in the format "usb0".')
    source_type = 'usb'
elif img_source_lower.startswith('picamera'):
    try:
        picam_idx = int(img_source[8:])
    except ValueError:
        exit_with_error('Picamera source must be in the format "picamera0".')
    source_type = 'picamera'
else:
    exit_with_error(f'Input {img_source} is invalid. Please try again.')

# Parse user-specified display resolution
resize = False
if user_res:
    try:
        resW, resH = [int(dim) for dim in user_res.lower().split('x', 1)]
    except ValueError:
        exit_with_error('Resolution must be in WxH format, for example "640x480".')

    if resW <= 0 or resH <= 0:
        exit_with_error('Resolution values must be greater than zero.')

    resize = True

if skip_frames < 0:
    exit_with_error('--skip-frames must be zero or greater.')

# Check if recording is valid and set up recording
if record:
    if source_type not in ['video', 'usb', 'picamera']:
        exit_with_error('Recording only works for video and camera sources. Please try again.')
    if not user_res:
        exit_with_error('Please specify resolution to record video at.')
    
    # Set up recording
    record_name = 'demo1.avi'
    record_fps = 30
    recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (resW,resH))
    if not recorder.isOpened():
        exit_with_error(f'Unable to open video recorder output file "{record_name}".')

# Load or initialize image source
frame_reader = None
latest_frame_id = None
use_latest_frame_reader = False

if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = []
    filelist = glob.glob(img_source + '/*')
    for file in filelist:
        _, file_ext = os.path.splitext(file)
        if file_ext.lower() in img_ext_list:
            imgs_list.append(file)
elif source_type == 'video' or source_type == 'usb':

    if source_type == 'video': cap_arg = img_source
    elif source_type == 'usb': cap_arg = usb_idx

    if source_type == 'usb' and os.name == 'nt':
        cap = cv2.VideoCapture(cap_arg, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cap_arg)

    if not cap.isOpened():
        exit_with_error(f'Unable to open source "{img_source}".')

    # Keep the capture buffer small so buffered stale frames do not build up.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Set camera or video resolution if specified by user
    if user_res:
        ret = cap.set(3, resW)
        ret = cap.set(4, resH)

    # Use newest-frame capture for live inputs to avoid multi-second delay.
    use_latest_frame_reader = is_http_stream or source_type == 'usb'
    if use_latest_frame_reader:
        frame_reader = LatestFrameReader(cap)

elif source_type == 'picamera':
    from picamera2 import Picamera2
    cap = Picamera2(camera_num=picam_idx)
    picam_config = {"format": 'RGB888'}
    if user_res:
        picam_config["size"] = (resW, resH)
    cap.configure(cap.create_video_configuration(main=picam_config))
    cap.start()

# Set bounding box colors (using the Tableu 10 color scheme)
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
              (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

# Initialize control and status variables
avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0
live_source = source_type in ['usb', 'picamera'] or is_http_stream
predict_kwargs = {'verbose': False, 'conf': min_thresh}
if inference_imgsz is not None:
    predict_kwargs['imgsz'] = inference_imgsz
if device:
    predict_kwargs['device'] = device

# Begin inference loop
while True:

    t_start = time.perf_counter()

    # Load frame from image source
    if source_type == 'image' or source_type == 'folder': # If source is image or image folder, load the image using its filename
        if img_count >= len(imgs_list):
            print('All images have been processed. Exiting program.')
            sys.exit(0)
        img_filename = imgs_list[img_count]
        frame = cv2.imread(img_filename)
        img_count = img_count + 1
    
    elif source_type == 'video': # If source is a video, load next frame from video file
        if use_latest_frame_reader:
            ret, frame, latest_frame_id = frame_reader.read(last_frame_id=latest_frame_id, timeout=2.0)
        else:
            ret, frame = cap.read()
        if not ret:
            print('Reached end of the video file. Exiting program.')
            break
    
    elif source_type == 'usb': # If source is a USB camera, grab frame from camera
        if use_latest_frame_reader:
            ret, frame, latest_frame_id = frame_reader.read(last_frame_id=latest_frame_id, timeout=2.0)
        else:
            ret, frame = cap.read()
        if (frame is None) or (not ret):
            print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    elif source_type == 'picamera': # If source is a Picamera, grab frames using picamera interface
        frame = cap.capture_array()
        if (frame is None):
            print('Unable to read frames from the Picamera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    # Optionally drop whole live frames before inference so output stays current.
    if live_source and skip_frames > 0:
        for _ in range(skip_frames):
            if source_type == 'picamera':
                skipped_frame = cap.capture_array()
                if skipped_frame is None:
                    break
                frame = skipped_frame
            elif use_latest_frame_reader:
                ret, skipped_frame, latest_frame_id = frame_reader.read(last_frame_id=latest_frame_id, timeout=0.2)
                if not ret or skipped_frame is None:
                    break
                frame = skipped_frame

    # Run inference on frame
    results = model(frame, **predict_kwargs)

    # Extract results
    detections = results[0].boxes

    # Initialize variable for basic object counting example
    object_count = 0

    # Go through each detection and get bbox coords, confidence, and class
    if len(detections) > 0:
        boxes_xyxy = detections.xyxy.cpu().numpy().astype(int)
        class_ids = detections.cls.cpu().numpy().astype(int)
        confidences = detections.conf.cpu().numpy()
        valid_detections = confidences > min_thresh
        boxes_xyxy = boxes_xyxy[valid_detections]
        class_ids = class_ids[valid_detections]
        confidences = confidences[valid_detections]
    else:
        boxes_xyxy = []
        class_ids = []
        confidences = []

    display_frame, scale_x, scale_y = build_display_frame(
        frame,
        resize,
        (resW, resH) if resize else None,
    )
    display_h, display_w = display_frame.shape[:2]
    short_side = min(display_w, display_h)
    box_thickness = max(2, int(round(short_side / 260)))
    label_font_scale = max(0.5, short_side / 850.0)
    label_thickness = max(1, box_thickness - 1)
    label_padding = max(4, box_thickness + 2)
    status_font_scale = max(0.7, short_side / 540.0)
    status_thickness = max(2, int(round(status_font_scale)))
    status_margin = max(10, int(round(short_side * 0.03)))
    status_spacing = max(6, int(round(short_side * 0.015)))

    for xyxy, classidx, conf in zip(boxes_xyxy, class_ids, confidences):
        xmin, ymin, xmax, ymax = xyxy
        classname = labels[classidx]

        xmin = int(np.clip(round(xmin * scale_x), 0, display_w - 1))
        ymin = int(np.clip(round(ymin * scale_y), 0, display_h - 1))
        xmax = int(np.clip(round(xmax * scale_x), 0, display_w - 1))
        ymax = int(np.clip(round(ymax * scale_y), 0, display_h - 1))
        color = bbox_colors[classidx % 10]
        cv2.rectangle(display_frame, (xmin, ymin), (xmax, ymax), color, box_thickness, cv2.LINE_AA)

        label = f'{classname}: {int(conf*100)}%'
        label_size, base_line = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            label_font_scale,
            label_thickness,
        )
        text_x = min(max(xmin, 0), max(0, display_w - label_size[0] - (label_padding * 2)))
        label_ymin = max(ymin, label_size[1] + label_padding)
        label_top = max(0, label_ymin - label_size[1] - (label_padding * 2))
        label_bottom = min(display_h - 1, label_ymin + base_line)
        cv2.rectangle(
            display_frame,
            (text_x, label_top),
            (text_x + label_size[0] + (label_padding * 2), label_bottom),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            display_frame,
            label,
            (text_x + label_padding, label_ymin - label_padding),
            cv2.FONT_HERSHEY_SIMPLEX,
            label_font_scale,
            (0, 0, 0),
            label_thickness,
            cv2.LINE_AA,
        )

        # Basic example: count the number of objects in the image
        object_count = object_count + 1

    # Calculate and draw framerate (if using video, USB, or Picamera source)
    status_lines = []
    if source_type == 'video' or source_type == 'usb' or source_type == 'picamera':
        status_lines.append(f'FPS: {avg_frame_rate:0.2f}')
    
    # Display detection results
    status_lines.append(f'Number of objects: {object_count}')
    status_y = status_margin
    for status_text in status_lines:
        (_, text_height), base_line = cv2.getTextSize(
            status_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            status_font_scale,
            status_thickness,
        )
        status_y += text_height
        cv2.putText(
            display_frame,
            status_text,
            (status_margin, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            status_font_scale,
            (0, 0, 0),
            status_thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display_frame,
            status_text,
            (status_margin, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            status_font_scale,
            (0,255,255),
            status_thickness,
            cv2.LINE_AA,
        )
        status_y += base_line + status_spacing

    cv2.imshow('YOLO detection results',display_frame) # Display image
    if record: recorder.write(display_frame)

    # If inferencing on individual images, wait for user keypress before moving to next image. Otherwise, wait 5ms before moving to next frame.
    if source_type == 'image' or source_type == 'folder':
        key = cv2.waitKey()
    elif source_type == 'video' or source_type == 'usb' or source_type == 'picamera':
        key = cv2.waitKey(1)
    
    if key == ord('q') or key == ord('Q'): # Press 'q' to quit
        break
    elif key == ord('s') or key == ord('S'): # Press 's' to pause inference
        cv2.waitKey()
    elif key == ord('p') or key == ord('P'): # Press 'p' to save a picture of results on this frame
        cv2.imwrite('capture.png',display_frame)
    
    # Calculate FPS for this frame
    t_stop = time.perf_counter()
    frame_rate_calc = float(1/(t_stop - t_start))

    # Append FPS result to frame_rate_buffer (for finding average FPS over multiple frames)
    if len(frame_rate_buffer) >= fps_avg_len:
        temp = frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)
    else:
        frame_rate_buffer.append(frame_rate_calc)

    # Calculate average FPS for past frames
    avg_frame_rate = np.mean(frame_rate_buffer)

# Clean up
print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if source_type == 'video' or source_type == 'usb':
    if frame_reader is not None:
        frame_reader.stop()
    cap.release()
elif source_type == 'picamera':
    cap.stop()
if record: recorder.release()
cv2.destroyAllWindows()
