import socket
import time
import cv2
import torch
import torch.nn as nn
import numpy as np
import pickle
import json
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat

# --- CONFIGURATION ---
HOST = '127.0.0.1'
PORT = 65432
MODEL_PATH = 'gesture_crnn_model.pth'
SCALER_PATH = 'scalers.pkl'
TASK_PATH = 'hand_landmarker.task'
SEQUENCE_LENGTH = 24  
CONFIDENCE_THRESHOLD = 0.90
COMMAND_DELAY = 1.0  # 5 Seconds delay
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_mode_config.json")
STATUS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "airtube_runtime_status.json")
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def safe_print(msg):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="ignore").decode("ascii", errors="ignore"))

# Updated Mapping (Index 3 is play_pause)
GESTURE_MAPPING = {
    0: 'rewind',
    1: 'forward',
    2: 'next',
    3: 'play_pause', 
    4: 'prev',
    5: 'vol_down',
    6: 'vol_up'
}

# --- MODEL ARCHITECTURE ---
class GestureCRNN(nn.Module):
    def __init__(self, num_classes=7, num_landmarks=21, num_coords=3, 
                 cnn_channels=[64, 128, 256], lstm_hidden=128, lstm_layers=2, dropout=0.5):
        super(GestureCRNN, self).__init__()
        input_features = num_landmarks * num_coords
        
        self.cnn = nn.Sequential(
            nn.Conv1d(input_features, cnn_channels[0], kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(cnn_channels[0], cnn_channels[1], kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels[1]), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(cnn_channels[1], cnn_channels[2], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels[2]), nn.ReLU(), nn.MaxPool1d(kernel_size=2), nn.Dropout(dropout),
        )
        self.cnn_output_size = cnn_channels[2]
        self.lstm = nn.LSTM(input_size=self.cnn_output_size, hidden_size=lstm_hidden,
                            num_layers=lstm_layers, batch_first=True, dropout=dropout, bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(lstm_hidden * 2, lstm_hidden), nn.Tanh(), nn.Linear(lstm_hidden, 1))
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        batch_size, seq_len, landmarks, coords = x.shape
        x = x.view(batch_size, landmarks * coords, seq_len)
        x = self.cnn(x)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        x = torch.sum(lstm_out * attn_weights, dim=1)
        return self.fc(x)

# --- PREPROCESSING ---
def normalize_landmarks_local(landmarks):
    wrist = landmarks[0:1, :].copy()
    normalized = landmarks - wrist
    wrist_point = normalized[0, :]
    middle_finger_base = normalized[9, :]
    palm_size = np.linalg.norm(middle_finger_base - wrist_point)
    if palm_size > 1e-6:
        normalized = normalized / palm_size
    return normalized

def apply_global_scalers(sequence, scalers):
    seq_flat = sequence.reshape(1, -1)
    seq_flat = scalers['minmax'].transform(seq_flat)
    seq_flat = scalers['standard'].transform(seq_flat)
    return seq_flat.reshape(1, 24, 21, 3)

# --- CLIENT CLASS ---
class GestureClient:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Resources
        with open(SCALER_PATH, 'rb') as f:
            self.scalers = pickle.load(f)
            
        self.model = GestureCRNN(num_classes=7).to(self.device)
        checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # MediaPipe Setup
        base_options = python.BaseOptions(model_asset_path=TASK_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self.mp_callback
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
        # State Variables
        self.landmark_buffer = [] 
        self.latest_landmarks = None
        self.last_command_time = 0
        self.consecutive_frames = 0
        self.last_predicted_class = -1
        self.study_mode_enabled = False
        self.max_forward = 20
        self.alarm_minutes = 25
        self.session_id = 0
        self.applied_session_id = None
        self.study_forward_count = 0
        self.last_limit_warning_time = 0.0
        self.sock = None
        self.last_connect_attempt = 0.0
        self.connect_retry_seconds = 2.0
        self.last_status_write = 0.0
        self.low_light_enhancement = True
        self.clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID,
        )

    def _write_status(self, camera_state, server_state, note=""):
        payload = {
            "camera": camera_state,
            "server": server_state,
            "note": note,
            "forward_used": int(self.study_forward_count),
            "max_forward": int(self.max_forward),
            "study_mode": bool(self.study_mode_enabled),
            "alarm_minutes": int(self.alarm_minutes),
            "ts": time.time(),
        }
        try:
            with open(STATUS_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        except Exception:
            pass

    def _load_runtime_config(self):
        defaults = {
            'study_mode': False,
            'max_forward': 20,
            'alarm_minutes': 25,
            'session_id': 0,
        }
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
            defaults.update(data)
        except Exception:
            pass
        return defaults

    def _refresh_runtime_config(self):
        cfg = self._load_runtime_config()
        self.study_mode_enabled = bool(cfg.get('study_mode', False))
        self.max_forward = int(cfg.get('max_forward', 20))
        self.alarm_minutes = int(cfg.get('alarm_minutes', 25))
        self.session_id = int(cfg.get('session_id', 0))

        if self.applied_session_id != self.session_id:
            self.study_forward_count = 0
            self.applied_session_id = self.session_id

        if not self.study_mode_enabled:
            self.study_forward_count = 0

    def _allow_forward_command(self):
        if not self.study_mode_enabled:
            return True
        if self.study_forward_count >= self.max_forward:
            now = time.time()
            if now - self.last_limit_warning_time > 1.5:
                print(f"[STUDY MODE] Forward blocked. Limit reached: {self.max_forward}/{self.max_forward}")
                self.last_limit_warning_time = now
                self._write_status("active", "connected" if self.sock is not None else "waiting", "forward limit reached")
            return False
        self.study_forward_count += 1
        print(f"[STUDY MODE] Forward used: {self.study_forward_count}/{self.max_forward}")
        self._write_status("active", "connected" if self.sock is not None else "waiting", "forward count updated")
        return True

    def mp_callback(self, result, output_image, timestamp_ms):
        if result.hand_landmarks:
            landmarks = []
            for lm in result.hand_landmarks[0]:
                landmarks.append([lm.x, lm.y, lm.z])
            self.latest_landmarks = np.array(landmarks, dtype=np.float32)
        else:
            self.latest_landmarks = None

    def connect_socket(self):
        try:
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(1.0)
            self.sock.connect((HOST, PORT))
            self.sock.settimeout(None)
            safe_print(f"[OK] Connected to Server at {HOST}:{PORT}")
            self._write_status("unknown", "connected", "socket connected")
            return True
        except Exception as e:
            self.sock = None
            safe_print(f"Server not reachable yet: {e}")
            self._write_status("unknown", "waiting", "socket retrying")
            return False

    def _ensure_socket(self):
        if self.sock is not None:
            return True
        now = time.time()
        if now - self.last_connect_attempt < self.connect_retry_seconds:
            return False
        self.last_connect_attempt = now
        return self.connect_socket()

    def send_command(self, cmd):
        if self.sock is None and not self._ensure_socket():
            safe_print(f"Skipped '{cmd}' (server offline)")
            return
        try:
            self.sock.sendall(cmd.encode('utf-8'))
            safe_print(f">>> SENT: {cmd}")
        except Exception:
            self.sock = None
            self._write_status("unknown", "waiting", "socket dropped; reconnecting")
            self._ensure_socket()

    def _open_camera(self):
        # Try common Windows backends and indices because camera 0 may be unavailable.
        attempts = [
            (0, cv2.CAP_DSHOW),
            (0, cv2.CAP_MSMF),
            (1, cv2.CAP_DSHOW),
            (1, cv2.CAP_MSMF),
            (0, None),
            (1, None),
            (2, cv2.CAP_DSHOW),
            (2, None),
        ]
        for idx, backend in attempts:
            cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                safe_print(
                    f"[OK] Camera opened on index {idx}"
                    + (" with backend" if backend is not None else "")
                )
                server_state = "connected" if self.sock is not None else "waiting"
                self._write_status("active", server_state, f"camera index {idx}")
                return cap
            if cap is not None:
                cap.release()
        self._write_status("failed", "waiting" if self.sock is None else "connected", "no camera index opened")
        return None

    def _enhance_low_light(self, frame_bgr):
        """Improve low-light visibility using CLAHE on LAB lightness channel."""
        if not self.low_light_enhancement:
            return frame_bgr
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self.clahe.apply(l_chan)
        lab_eq = cv2.merge((l_eq, a_chan, b_chan))
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    def run(self):
        self._ensure_socket()
        cap = self._open_camera()
        if cap is None:
            safe_print("Could not open webcam on indices 0/1/2. Close apps using camera and try again.")
            return
        
        safe_print(f"\nSystem Ready! Commands sent every {COMMAND_DELAY} seconds max.")
        start_time = time.time()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            self._refresh_runtime_config()
            self._ensure_socket()

            # Low-light enhancement before hand landmark detection.
            frame = self._enhance_low_light(frame)

            if time.time() - self.last_status_write > 1.0:
                self._write_status(
                    "active",
                    "connected" if self.sock is not None else "waiting",
                    "running",
                )
                self.last_status_write = time.time()
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            
            self.detector.detect_async(mp_image, int((time.time() - start_time) * 1000))
            
            # Cooldown Logic
            time_since_last = time.time() - self.last_command_time
            on_cooldown = time_since_last < COMMAND_DELAY
            
            # Visual Feedback
            if on_cooldown:
                cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 255), -1)
                cv2.putText(frame, f"Wait: {COMMAND_DELAY - time_since_last:.1f}s", (240, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                cv2.rectangle(frame, (0, 0), (640, 40), (0, 255, 0), -1)
                cv2.putText(frame, "Ready for Gesture", (220, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

            mode_text = "Study: ON" if self.study_mode_enabled else "Study: OFF"
            mode_color = (0, 200, 0) if self.study_mode_enabled else (120, 120, 120)
            cv2.putText(frame, mode_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mode_color, 2)
            if self.study_mode_enabled:
                cv2.putText(
                    frame,
                    f"Forwards: {self.study_forward_count}/{self.max_forward} | Alert: {self.alarm_minutes}m",
                    (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (20, 20, 255) if self.study_forward_count >= self.max_forward else (255, 255, 255),
                    2,
                )

            socket_text = "Server: Connected" if self.sock is not None else "Server: Waiting"
            socket_color = (0, 200, 0) if self.sock is not None else (0, 140, 255)
            cv2.putText(frame, socket_text, (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, socket_color, 2)

            if self.latest_landmarks is not None and not on_cooldown:
                # 1. Collect Data
                norm_local = normalize_landmarks_local(self.latest_landmarks)
                self.landmark_buffer.append(norm_local)
                
                # Draw skeleton
                for lm in self.latest_landmarks:
                    x, y = int(lm[0]*640), int(lm[1]*480)
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

                # Progress Bar
                buffer_len = len(self.landmark_buffer)
                cv2.rectangle(frame, (10, 460), (10 + (buffer_len * 10), 470), (255, 255, 0), -1)

                # 2. Predict ONLY when buffer is FULL
                if len(self.landmark_buffer) == SEQUENCE_LENGTH:
                    seq_np = np.array(self.landmark_buffer)
                    seq_scaled = apply_global_scalers(seq_np, self.scalers)
                    input_tensor = torch.FloatTensor(seq_scaled).to(self.device)
                    
                    with torch.no_grad():
                        outputs = self.model(input_tensor)
                        probs = torch.softmax(outputs, dim=1)
                        max_prob, predicted_class = torch.max(probs, 1)
                        confidence = max_prob.item()
                        pred_idx = predicted_class.item()

                    # 3. Check Confidence & Send
                    if confidence > CONFIDENCE_THRESHOLD:
                        cmd = GESTURE_MAPPING.get(pred_idx)
                        safe_print(f"Detected: {cmd} ({confidence:.2f})")
                        
                        if cmd:
                            if cmd == 'forward' and not self._allow_forward_command():
                                self.landmark_buffer.clear()
                                self.latest_landmarks = None
                                continue
                            self.send_command(cmd)
                            # RESET: Wait 5s and clear buffer
                            self.last_command_time = time.time()
                            self.landmark_buffer.clear() 
                            self.latest_landmarks = None 
                    else:
                        # Sliding window (remove oldest)
                        self.landmark_buffer.pop(0)

            cv2.imshow("Gesture Control", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        if self.sock is not None:
            self.sock.close()
        self._write_status("stopped", "disconnected", "client closed")

if __name__ == "__main__":
    client = GestureClient()
    client.run()