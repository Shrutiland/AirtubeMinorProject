# AirTube

AirTube is a hand gesture controller for YouTube. It uses a normal webcam, so no special hardware is needed.
MediaPipe finds the hand landmarks, a CRNN model recognizes the gesture, and Selenium runs the matching
action on YouTube in Chrome.

This was our minor project at Kantipur Engineering College (Tribhuvan University), 2026.

Team: Niraj Lama, Rajat Chandra Ghimire, Samikshya Kshetri, Shruti Sapkota

## What it can do

- play / pause
- next video and previous video
- volume up and volume down
- seek forward and seek back
- study mode, which limits how many times you can skip forward and has an alarm
- works better in low light because of CLAHE

## How it works

The webcam frame is enhanced with CLAHE, then MediaPipe gives 21 hand landmarks. The landmarks are normalized
and 24 frames are sent to the model. If the model is at least 90% sure, the gesture is sent to the server over a
local socket (127.0.0.1:65432) and the server controls YouTube through Selenium.

The camera client and the browser server run as separate programs. The launcher starts both of them.

## Folders and files

airtube_launcher.py    the control window (Tkinter)
client_test.py         webcam and gesture recognition
server_youtube.py      controls Chrome and YouTube
gesture_crnn_model.pth trained model
scalers.pkl            scalers used with the model
hand_landmarker.task   MediaPipe hand model
run_model/             try the model on your webcam without YouTube
model_training/        data collection, preprocessing and training code
docs/                  final report and project documentation (DOCUMENTATION.md)

## Setup

Python 3.9 or newer and Google Chrome are needed.

```
pip install -r requirements.txt
```

## Run

To start the full app:

```
python airtube_launcher.py
```

Press start in the window. Chrome opens on YouTube and the camera window appears. Stay about 0.5 to 1.5 meters
from the camera.

To only test the model without YouTube, see run_model/README.md.

## Result

The model reached 98.48% accuracy on the test set (847 samples, 7 gestures). More details are in
docs/Airtube_Final_Report.pdf.

## Limitations

- only one hand at a time
- needs a steady camera stream of about 30 FPS
- only controls the Chrome window opened by the program
- the alarm sound in the launcher uses winsound, so it works on Windows only

## License and credits

The code is under the MIT license (see the LICENSE file).

The hand landmark model (hand_landmarker.task) is from Google MediaPipe, which is under the Apache 2.0 license.
The gesture videos for training came from the Zenodo hand gesture dataset. Check the license of that dataset
before reusing the data.
