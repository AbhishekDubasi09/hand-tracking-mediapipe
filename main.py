"""Real-time hand tracking with MediaPipe's HandLandmarker and OpenCV.

python main.py                  webcam 0, press q to quit
python main.py --camera 1       use another camera
python main.py --image hand.jpg run once on a photo, save with --output
"""
import argparse
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
POINT_COLOUR = (255, 0, 255)  # BGR
LINE_COLOUR = (0, 255, 0)


def ensure_model(path=MODEL_PATH):
    """Download the hand landmarker model (about 8 MB) the first time it is needed."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading {os.path.basename(path)} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def make_landmarker(running_mode):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
        running_mode=running_mode,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_hands(img, result, print_landmarks=False):
    """Draw the 21 landmarks and their connections of every hand on img, in place."""
    h, w = img.shape[:2]
    for hand in result.hand_landmarks:
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
        for edge in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(img, points[edge.start], points[edge.end], LINE_COLOUR, 2, cv2.LINE_AA)
        for i, (cx, cy) in enumerate(points):
            cv2.circle(img, (cx, cy), 8, POINT_COLOUR, cv2.FILLED)
            if print_landmarks:
                print(i, cx, cy)


def run_image(path, output, show, print_landmarks):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with make_landmarker(vision.RunningMode.IMAGE) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    print(f"{len(result.hand_landmarks)} hand(s) found.")
    draw_hands(img, result, print_landmarks)
    if output:
        cv2.imwrite(output, img)
        print(f"Saved {output}")
    if show:
        cv2.imshow("Hand tracking (press any key to close)", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_webcam(camera, print_landmarks):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {camera}. Try --camera 0 or --camera 1.")
    p_time = time.time()
    with make_landmarker(vision.RunningMode.VIDEO) as landmarker:
        while True:
            success, img = cap.read()
            if not success:
                print("Could not read a frame from the camera.")
                break
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
            draw_hands(img, result, print_landmarks)

            c_time = time.time()
            fps = 1 / max(c_time - p_time, 1e-6)
            p_time = c_time
            cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, POINT_COLOUR, 3)

            cv2.imshow("Hand tracking (press q to quit)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--image", help="run once on this image instead of the webcam")
    parser.add_argument("--output", help="with --image: save the image with the hands drawn on it")
    parser.add_argument("--no-show", action="store_true", help="with --image: do not open a window")
    parser.add_argument("--print-landmarks", action="store_true", help="print the pixel position of every landmark")
    args = parser.parse_args()
    print(f"MediaPipe {mp.__version__}, OpenCV {cv2.__version__}")
    if args.image:
        run_image(args.image, args.output, not args.no_show, args.print_landmarks)
    else:
        run_webcam(args.camera, args.print_landmarks)


if __name__ == "__main__":
    main()
