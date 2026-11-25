# Real-Time Hand Tracking with MediaPipe and OpenCV

This project demonstrates **real-time hand detection and tracking** using a webcam feed with **MediaPipe** and **OpenCV** in Python.

It detects 21 hand landmarks, tracks their coordinates, draws them on the video feed, and displays real-time FPS.

---

##  Features
- Real-time hand landmark detection (21 keypoints)
- Up to two hands at once, with the landmark connections drawn
- Pixel coordinates of every landmark on request (`--print-landmarks`)
- FPS counter
- Easy to run with webcam

---

##  Requirements

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py                  # webcam 0, press q to quit
python main.py --camera 1       # another camera
python main.py --image hand.jpg --output out.png   # one photo instead of the webcam
```

The hand landmarker model (about 8 MB) is downloaded into `models/` the first time you run the script.

Press `q` in the video window to stop. Demo clips and screenshots are in `works samples/`.

## License

Licensed under the [MIT License](LICENSE).
