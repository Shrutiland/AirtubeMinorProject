# Run the model

This folder is for trying the trained gesture model on your webcam. It shows the detected gesture on the
screen. It does not open YouTube. For the full app use airtube_launcher.py in the main folder.

## What you need

- Python 3.9 or newer
- a webcam
- these files in the main folder of the repo: gesture_crnn_model.pth, scalers.pkl, hand_landmarker.task

## Setup

```
git clone https://github.com/Shrutiland/AirtubeMinorProject.git
cd AirtubeMinorProject/run_model
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or Mac use "source venv/bin/activate" instead of the activate line above.

## Run

```
python run_gesture_model.py
```

A camera window opens. Show one hand to the camera and do a gesture. When the model is at least 90% sure, the
gesture name is shown at the bottom and the top bar turns red for one second. Press q to quit.

## Gestures

back filter      swipe hand to the left, palm facing the camera
fwd filter       swipe hand to the right
next_vid         swipe hand down
pre_vids         swipe hand up
play_pause       open palm, close to a fist, open again
volume down      slowly lower the hand
volume up        slowly raise the hand

A gesture is read from 24 frames, which is a bit less than one second. Move smoothly and keep the whole hand
in the frame. The yellow bar at the bottom shows how many frames are collected.

## Options

--camera N        camera number, default 0 (try 1 if the window does not open)
--threshold X     minimum confidence from 0 to 1, default 0.90
--cooldown S      seconds to wait after a detection, default 1.0
--no-clahe        turn off the low light enhancement
--model, --scalers, --task    paths to the files if they are not in the main folder

## Problems

If the camera does not open, close other apps that use it (Zoom, Teams) and try --camera 1.

If nothing is detected, check the lighting and keep only one hand in the frame.

If you get a file not found error, run the script from inside the cloned repo or give the file path with --model,
--scalers or --task.

On a CPU only computer it still works but may be slower.
