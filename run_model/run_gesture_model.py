"""
AirTube - standalone gesture model demo
=======================================
Runs the trained GestureCRNN on your webcam and shows the predicted gesture on screen.
It does NOT need Chrome, Selenium or the AirTube server, so it is the easiest way to
try the model.

    python run_gesture_model.py
    python run_gesture_model.py --camera 1 --threshold 0.8 --no-clahe

Press  q  in the video window to quit.
"""
import argparse
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from mediapipe import Image, ImageFormat
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SEQUENCE_LENGTH = 24          # frames per gesture window (must match training)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Class order used during training -> action name
GESTURE_LABELS = {
    0: "back filter  (rewind)",
    1: "fwd filter   (forward)",
    2: "next_vid     (next video)",
    3: "play_pause   (play / pause)",
    4: "pre_vids     (previous video)",
    5: "volume down",
    6: "volume up",
}


# ---------------------------------------------------------------- model ----
class GestureCRNN(nn.Module):
    """1D CNN -> BiLSTM -> attention -> FC classifier (same as training)."""

    def __init__(self, num_classes=7, num_landmarks=21, num_coords=3,
                 cnn_channels=(64, 128, 256), lstm_hidden=128, lstm_layers=2, dropout=0.5):
        super().__init__()
        c = list(cnn_channels)
        self.cnn = nn.Sequential(
            nn.Conv1d(num_landmarks * num_coords, c[0], kernel_size=5, padding=2),
            nn.BatchNorm1d(c[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c[0], c[1], kernel_size=5, padding=2),
            nn.BatchNorm1d(c[1]), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c[1], c[2], kernel_size=3, padding=1),
            nn.BatchNorm1d(c[2]), nn.ReLU(), nn.MaxPool1d(kernel_size=2), nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(c[2], lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(lstm_hidden * 2, lstm_hidden), nn.Tanh(),
                                       nn.Linear(lstm_hidden, 1))
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):                      # x: (batch, 24, 21, 3)
        b, t, l, c = x.shape
        x = self.cnn(x.reshape(b, l * c, t))   # (batch, 256, 12)
        x = x.transpose(1, 2)                  # (batch, 12, 256)
        out, _ = self.lstm(x)                  # (batch, 12, 256)
        w = torch.softmax(self.attention(out), dim=1)
        return self.fc(torch.sum(out * w, dim=1))


# -------------------------------------------------------- preprocessing ----
def normalize_landmarks(landmarks):
    """Steps 1-2: wrist-relative, then divide by palm size. landmarks: (21, 3)."""
    out = landmarks - landmarks[0:1, :]
    palm = np.linalg.norm(out[9] - out[0])
    return out / palm if palm > 1e-6 else out


def apply_scalers(sequence, scalers):
    """Steps 3-4: the MinMax + Standard scalers fitted on the training set."""
    flat = sequence.reshape(1, -1)
    flat = scalers["minmax"].transform(flat)
    flat = scalers["standard"].transform(flat)
    return flat.reshape(1, SEQUENCE_LENGTH, 21, 3)


# --------------------------------------------------------------- helpers ----
def find_file(name, user_path=None):
    """Look for a model file next to this script, then in the repo root."""
    if user_path:
        return Path(user_path)
    here = Path(__file__).resolve().parent
    for folder in (here, here.parent):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"Could not find {name}. Put it next to this script or pass its path.")


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}. Close other apps using it or try --camera 1.")
    return cap


def main():
    ap = argparse.ArgumentParser(description="Run the AirTube gesture model on your webcam")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--threshold", type=float, default=0.90, help="min confidence to accept a gesture")
    ap.add_argument("--cooldown", type=float, default=1.0, help="seconds to pause after a detection")
    ap.add_argument("--no-clahe", action="store_true", help="turn off low-light enhancement")
    ap.add_argument("--model", help="path to gesture_crnn_model.pth")
    ap.add_argument("--scalers", help="path to scalers.pkl")
    ap.add_argument("--task", help="path to hand_landmarker.task")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(find_file("scalers.pkl", args.scalers), "rb") as f:
        scalers = pickle.load(f)
    model = GestureCRNN(num_classes=len(GESTURE_LABELS)).to(device)
    ckpt = torch.load(find_file("gesture_crnn_model.pth", args.model), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    latest = {"landmarks": None}

    def on_result(result, _img, _ts):
        if result.hand_landmarks:
            latest["landmarks"] = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]],
                                           dtype=np.float32)
        else:
            latest["landmarks"] = None

    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(find_file("hand_landmarker.task", args.task))),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=on_result,
    ))
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)

    cap = open_camera(args.camera)
    print(f"Running on {device}. Show your hand to the camera. Press q to quit.")

    buffer, last_hit, last_text = [], 0.0, "-"
    start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if not args.no_clahe:                          # low-light enhancement on LAB lightness
            l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
            frame = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detector.detect_async(Image(image_format=ImageFormat.SRGB, data=rgb),
                              int((time.time() - start) * 1000))

        cooling = (time.time() - last_hit) < args.cooldown
        lm = latest["landmarks"]

        if lm is not None and not cooling:
            for x, y, _ in lm:
                cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)
            buffer.append(normalize_landmarks(lm))

            if len(buffer) == SEQUENCE_LENGTH:
                x = torch.FloatTensor(apply_scalers(np.array(buffer), scalers)).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), dim=1)[0]
                conf, idx = probs.max(0)
                conf, idx = conf.item(), idx.item()
                if conf >= args.threshold:
                    last_text = f"{GESTURE_LABELS[idx]}  {conf * 100:.0f}%"
                    print("Detected:", last_text)
                    last_hit = time.time()
                    buffer.clear()
                else:
                    buffer.pop(0)                      # slide the window by one frame
        elif lm is None:
            buffer.clear()                             # lost the hand: start a fresh window

        # on-screen feedback
        bar = (0, 0, 255) if cooling else (0, 255, 0)
        cv2.rectangle(frame, (0, 0), (w, 40), bar, -1)
        cv2.putText(frame, "Wait..." if cooling else "Ready for gesture", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(frame, f"Last: {last_text}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.rectangle(frame, (10, h - 25), (10 + int(len(buffer) / SEQUENCE_LENGTH * (w - 20)), h - 10),
                      (255, 255, 0), -1)
        cv2.imshow("AirTube - model demo (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()
