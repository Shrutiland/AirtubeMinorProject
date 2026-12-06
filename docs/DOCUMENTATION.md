# AirTube documentation

This file explains how the project works from data collection to the YouTube control. The final report
(Airtube_Final_Report.pdf) in this folder has the full write up with figures.

## 1. Overview

AirTube recognizes hand gestures from a normal webcam and uses them to control YouTube in Chrome. There are
seven gestures. Each gesture is a short movement of one hand, so the model looks at 24 frames in a row and not
at a single picture.

The project has three parts:

1. a gesture model (trained once, files are in the main folder)
2. a camera client that runs the model on live video (client_test.py)
3. a browser server that controls YouTube (server_youtube.py)

The launcher (airtube_launcher.py) starts and stops both programs and has the study mode settings.

## 2. Gestures

back filter    swipe hand left, rewinds 10 seconds
fwd filter     swipe hand right, forwards 10 seconds
next_vid       swipe hand down, next video
pre_vids       swipe hand up, previous video
play_pause     open palm, close to a fist, open again
volume down    slowly lower the hand, volume minus 5
volume up      slowly raise the hand, volume plus 5

The order of this list is the class number (0 to 6) used by the model.

## 3. Data collection

The model was trained on hand landmarks, not on images. MediaPipe finds 21 points on the hand (wrist, finger
joints and finger tips) and gives x, y and z for each point. One sample is 24 frames, so its shape is (24, 21, 3).

There were two sources of data. Gesture videos from the Zenodo hand gesture dataset were run through MediaPipe
and saved as landmark JSON files. We also have collect_your_gestures.py, which records new samples from the
webcam. Press space to record one sample, n and p to change the gesture, r to delete the samples of a gesture and
q to quit. It saves each sample as a numbered .npy file in a folder named after the gesture.

In total there were 5,645 samples.

## 4. Preprocessing

The same four steps are used for training and for live use.

1. Wrist relative: the wrist point is subtracted from all points, so the position of the hand in the frame does
   not matter.
2. Scale: all points are divided by the distance between the wrist (point 0) and the base of the middle finger
   (point 9), so the size of the hand and the distance from the camera do not matter.
3. MinMax scaling to the range 0 to 1.
4. Standardization (zero mean, unit variance).

Steps 1 and 2 are done on every frame. Steps 3 and 4 need statistics from the whole dataset, so the scalers are
fitted on the training set during training and saved in scalers.pkl. At run time the same saved scalers are used.

preprocessing.py does these steps for the JSON landmark files and saves .npy files.

## 5. Model

The model is called GestureCRNN. The input has 24 frames with 63 numbers each (21 points x 3).

- Three 1D convolution layers with 64, 128 and 256 filters (kernel sizes 5, 5 and 3). Each has batch
  normalization, ReLU and dropout 0.5. A max pool at the end reduces 24 time steps to 12.
- A 2 layer bidirectional LSTM with hidden size 128. It reads the 12 steps forward and backward, so the output
  for each step has 256 values.
- An attention layer that gives a weight to each of the 12 steps. The weighted sum is a vector of 256 values.
- Fully connected layers 256, 128 and 7 with batch normalization, ReLU and dropout. The 7 outputs are the
  scores of the gestures and softmax turns them into probabilities.

The model has 1,084,680 parameters (about 4.1 MB).

## 6. Training

The data was split into 70% training, 15% validation and 15% test (3,951, 847 and 847 samples), keeping the
same share of each gesture in every part. The scalers were fitted on the training part only.

Settings: Adam optimizer, learning rate 0.0005, weight decay 0.001, batch size 16, cross entropy loss. The
learning rate is halved if the validation loss does not improve for 5 epochs. Training stops if the validation
accuracy does not improve for 10 epochs (maximum 150 epochs). The best model by validation accuracy is saved.

Result on the test set: 98.48% accuracy and 98.49% weighted F1 score. The training script also saves the
training curves, the confusion matrix and the per gesture scores.

## 7. Camera client (client_test.py)

For every camera frame the client does this:

1. improves the brightness with CLAHE on the lightness channel
2. flips the frame like a mirror and gives it to MediaPipe
3. applies preprocessing steps 1 and 2 to the landmarks and adds them to a buffer
4. when the buffer has 24 frames, applies the saved scalers and runs the model
5. if the highest probability is above 90%, the gesture is accepted, sent to the server and the buffer is
   cleared; if not, the oldest frame is removed and the window slides on
6. after a command there is a 1 second cooldown

The commands sent to the server are rewind, forward, next, play_pause, prev, vol_down and vol_up. The camera
window shows the hand points, a green or red bar for the cooldown and the study mode status. If the camera
does not open on index 0, the client tries other indexes and backends. Pressing q closes the window.

## 8. Browser server (server_youtube.py)

The server opens Chrome with Selenium, goes to YouTube and listens on 127.0.0.1 port 65432. When a command
arrives it runs JavaScript on the YouTube player of the page:

- vol_up and vol_down change the volume by 5
- play_pause checks the player state and pauses if the video is playing or buffering, otherwise plays
- next calls the next video function of the player
- prev goes back in the browser history
- forward and rewind jump 10 seconds
- quit stops the server

The JavaScript player is used so that the user can open any video normally. The official embedded player was
not used because it needs a custom page.

## 9. Launcher (airtube_launcher.py)

The launcher is a Tkinter window. The big circle button starts or stops the system. Start writes the config,
starts the server, waits until the port is open and then starts the client. Stop sends quit to the server and then
ends both processes. If a virtual environment named air exists next to the launcher, it is used to run them.

The launcher also has the study mode switch (section 10) and a status line that shows the camera and server
state. Errors of the two programs are written to airtube_server.log and airtube_client.log.

## 10. Study mode

Study mode limits how many times the forward gesture can be used, so the user does not skip through a lesson.

- The forward limit is 20 per session. When it is reached the forward gesture is ignored and the launcher shows a
  message. The progress bar turns orange from 60% and red from 90%.
- A stay alert alarm can be set from 1 to 60 minutes. It plays a sound (notify.wav) and shows a message that has
  to be closed with a button.
- The launcher writes the settings to study_mode_config.json. The client reads the file on every frame and the
  server reads it on every command, so changes work immediately. A session number in the file resets the counter
  at every start.

## 11. How the parts talk to each other

client to server      TCP socket on port 65432, short text commands
launcher to both      study_mode_config.json
client to launcher    airtube_runtime_status.json, written every second
launcher to both      starts and stops the processes

The launcher reads the status file every 800 ms. Files were used for the settings because they are simple and
need no shared memory between the three processes.

## 12. Running

```
pip install -r requirements.txt
python airtube_launcher.py
```

Press the circle button, open any video in the Chrome window and do gestures in front of the camera. To test
only the model, use run_model/run_gesture_model.py.

## 13. Known limits

- The best distance from the camera is 0.5 to 1.5 meters.
- Only one hand is tracked.
- The model needs about 30 frames per second, or the 24 frame window covers a longer time.
- Only the Chrome window opened by the program is controlled.
- The alarm sound uses winsound, so it works on Windows only.
