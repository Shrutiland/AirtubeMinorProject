# Model training

This folder has the code we used to build the gesture model: collecting data, preprocessing it and training.
The trained files (gesture_crnn_model.pth and scalers.pkl) are in the main folder of the repo.

## Steps

1. Landmark extraction: the gesture videos (Zenodo hand gesture dataset) were run through MediaPipe to get
   21 landmarks (x, y, z) per frame and saved as JSON files. This script is not in the repo yet.
2. preprocessing.py: reads the JSON files and applies wrist-relative normalization, palm-size scaling, MinMax
   scaling and Z-score standardization. The output is saved as .npy files.
3. collect_your_gestures.py: records your own gestures from the webcam. Each sample is 24 frames of 21
   landmarks, saved as a (24, 21, 3) .npy file. Only the first two normalization steps are applied here.
4. train_gesture_crnn.py: loads the .npy files, splits them 70/15/15, fits the scalers on the training part
   only, trains the model and tests it.

## Gesture classes

back filter, fwd filter, next_vid, play_pause, pre_vids, volume down, volume up

The order matters because it is the label number used by the model and by the live client.

## Model

The input is 24 frames with 63 values each (21 landmarks x 3). It goes through three 1D convolution layers
(64, 128 and 256 filters), then a 2 layer bidirectional LSTM with hidden size 128, then an attention layer, then
fully connected layers (256, 128, 7). Batch normalization and dropout 0.5 are used.

Training settings: Adam, learning rate 0.0005, weight decay 0.001, batch size 16, up to 150 epochs with early
stopping (patience 10) and ReduceLROnPlateau.

## Results

- samples: 5,645 (3,951 train, 847 validation, 847 test)
- test accuracy: 98.48%
- weighted F1: 98.49%
- parameters: 1,084,680 (about 4.1 MB)

## How to run

```
pip install -r requirements.txt
python collect_your_gestures.py
python preprocessing.py --landmarks_dir path/to/landmarks_output --output_dir path/to/preprocessed_landmarks
python train_gesture_crnn.py --data_dir path/to/preprocessed_landmarks
```

The collector needs hand_landmarker.task in this folder. The data folder must have one sub folder per gesture,
named exactly like the classes above.

Training saves gesture_crnn_model.pth, scalers.pkl, model_config.json, training_history.png,
confusion_matrix.png, per_gesture_accuracy.png and gesture_metrics_detailed.txt.

## Note

preprocessing.py applies MinMax and Z-score on each file, and train_gesture_crnn.py applies them again using
the training set. Data from the collector only gets the first two steps before training. Keep this in mind if
you mix both kinds of data.
