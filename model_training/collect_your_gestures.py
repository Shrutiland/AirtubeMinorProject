"""
Gesture Data Collection Tool
Record your own gestures to train a personalized model
"""
import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat
import numpy as np
from pathlib import Path
import time
from collections import deque
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class GestureCollector:
    """Tool to collect gesture data from webcam"""
    
    def __init__(self, output_dir='my_gestures', num_frames=24):
        self.output_dir = Path(output_dir)
        self.num_frames = num_frames
        
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        # Gesture classes
        self.gestures = [
            'back filter',
            'fwd filter', 
            'next_vid',
            'play_pause',
            'pre_vids',
            'volume down',
            'volume up'
        ]
        
        # Initialize MediaPipe HandLandmarker
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hands = vision.HandLandmarker.create_from_options(options)
        self.hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
        
        # Recording state
        self.current_gesture = 0
        self.recording = False
        self.landmark_buffer = []
        self.samples_collected = {}
        
        # Initialize sample counts
        for gesture in self.gestures:
            gesture_dir = self.output_dir / gesture
            gesture_dir.mkdir(exist_ok=True)
            existing_files = list(gesture_dir.glob("*.npy"))
            self.samples_collected[gesture] = len(existing_files)
        
        print("Gesture Collector Initialized")
        print(f"Output directory: {self.output_dir}")
        print(f"Frames per gesture: {num_frames}")
    
    def extract_landmarks_from_result(self, hand_landmarks):
        """Extract landmarks from HandLandmarker result as (21, 3) array"""
        landmarks = []
        for landmark in hand_landmarks:
            landmarks.append([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks, dtype=np.float32)
    
    def draw_hand_landmarks(self, frame, hand_landmarks):
        """Draw hand landmarks on the frame"""
        height, width, _ = frame.shape
        
        # Draw landmarks
        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        
        # Draw connections
        for connection in self.hand_connections:
            start_idx = connection.start
            end_idx = connection.end
            
            start_landmark = hand_landmarks[start_idx]
            end_landmark = hand_landmarks[end_idx]
            
            start_x = int(start_landmark.x * width)
            start_y = int(start_landmark.y * height)
            end_x = int(end_landmark.x * width)
            end_y = int(end_landmark.y * height)
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), (255, 255, 255), 2)
    
    def extract_landmarks(self, hand_landmarks):
        """Extract landmarks as (21, 3) array (deprecated, kept for compatibility)"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.append([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks, dtype=np.float32)
    
    def normalize_landmarks(self, landmarks):
        """Apply proper normalization for single sample collection"""
        # Step 1: Wrist-relative normalization (translation invariance)
        wrist = landmarks[0:1, :].copy()  # Shape: (1, 3)
        normalized = landmarks - wrist
        
        # Step 2: Scale normalization by palm size (scale invariance)
        # Landmark 0 is wrist, landmark 9 is middle finger base
        wrist_point = normalized[0, :]
        middle_finger_base = normalized[9, :]
        palm_size = np.linalg.norm(middle_finger_base - wrist_point)
        
        # Avoid division by zero
        if palm_size > 1e-6:
            normalized = normalized / palm_size
        
        # That's it! Don't apply MinMax or StandardScaler on single samples
        # Those should only be applied on the entire dataset during training
        
        return normalized
    
    def save_gesture(self):
        """Save collected gesture data"""
        try:
            gesture_name = self.gestures[self.current_gesture]
            gesture_dir = self.output_dir / gesture_name
            
            # Convert to numpy array (frames, 21, 3)
            data = np.array(self.landmark_buffer)
            
            # Validate data - check if it contains actual landmarks
            if np.allclose(data, 0) or np.isnan(data).any():
                print(f"ERROR: Invalid data detected (all zeros or NaN). Discarding sample.")
                print(f"Data stats - min: {data.min()}, max: {data.max()}, mean: {data.mean()}")
                self.landmark_buffer = []
                return
            
            print(f"DEBUG: Saving gesture data - shape: {data.shape}")
            print(f"DEBUG: Data range - min: {data.min():.4f}, max: {data.max():.4f}, mean: {data.mean():.4f}")
            print(f"DEBUG: Current sample count for {gesture_name}: {self.samples_collected[gesture_name]}")
            
            # Save with unique filename
            sample_id = self.samples_collected[gesture_name]
            filename = gesture_dir / f"{sample_id:04d}.npy"
            
            # Check if file already exists
            if filename.exists():
                print(f"WARNING: File {filename} already exists! Overwriting...")
            
            np.save(filename, data)
            
            # Verify file was saved
            if filename.exists():
                file_size = filename.stat().st_size
                print(f"✓ Saved {gesture_name} sample #{sample_id} ({file_size} bytes)")
                self.samples_collected[gesture_name] += 1
            else:
                print(f"ERROR: Failed to save {filename}")
            
        except Exception as e:
            print(f"ERROR in save_gesture: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # Clear buffer
            self.landmark_buffer = []
    
    def draw_ui(self, frame):
        """Draw user interface"""
        height, width, _ = frame.shape
        
        gesture_name = self.gestures[self.current_gesture]
        total_samples = sum(self.samples_collected.values())
        
        # Semi-transparent panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (width - 10, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(frame, "GESTURE DATA COLLECTION", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        # Current gesture
        status_color = (0, 255, 0) if self.recording else (255, 255, 255)
        status_text = "RECORDING" if self.recording else "READY"
        cv2.putText(frame, f"Gesture: {gesture_name} [{status_text}]", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        # Samples collected
        samples = self.samples_collected[gesture_name]
        cv2.putText(frame, f"Samples: {samples} (Total: {total_samples})", (20, 115),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Recording progress
        if self.recording:
            progress = len(self.landmark_buffer)
            cv2.putText(frame, f"Frames: {progress}/{self.num_frames}", (20, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Progress bar
            bar_width = int((progress / self.num_frames) * (width - 40))
            cv2.rectangle(frame, (20, 165), (20 + bar_width, 185), (0, 255, 0), -1)
            cv2.rectangle(frame, (20, 165), (width - 20, 185), (255, 255, 255), 2)
        
        # Instructions
        instructions = [
            "Controls:",
            "SPACE - Start/Stop recording",
            "N - Next gesture",
            "P - Previous gesture",
            "Q - Quit and process data",
            "R - Reset current gesture samples"
        ]
        
        y_offset = height - 200
        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (20, y_offset + i * 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def show_gesture_guide(self):
        """Show what each gesture should look like"""
        print("\n" + "="*60)
        print("GESTURE GUIDE - How to perform each gesture:")
        print("="*60)
        print("\n1. BACK FILTER: Swipe hand LEFT")
        print("   - Start with hand on right side")
        print("   - Move smoothly to left")
        print("   - Keep palm facing camera")
        
        print("\n2. FWD FILTER: Swipe hand RIGHT")
        print("   - Start with hand on left side")
        print("   - Move smoothly to right")
        print("   - Keep palm facing camera")
        
        print("\n3. NEXT VID: Swipe hand DOWN")
        print("   - Start with hand at top")
        print("   - Move smoothly downward")
        print("   - Keep palm facing camera")
        
        print("\n4. PLAY/PAUSE: Open and close fist")
        print("   - Start with open palm")
        print("   - Close fingers into fist")
        print("   - Open again")
        
        print("\n5. PRE VIDS: Swipe hand UP")
        print("   - Start with hand at bottom")
        print("   - Move smoothly upward")
        print("   - Keep palm facing camera")
        
        print("\n6. VOLUME DOWN: Move hand DOWN (slow)")
        print("   - Start with hand up")
        print("   - Slowly lower hand")
        print("   - Keep palm facing camera")
        
        print("\n7. VOLUME UP: Move hand UP (slow)")
        print("   - Start with hand down")
        print("   - Slowly raise hand")
        print("   - Keep palm facing camera")
        
        print("\n" + "="*60)
        print("TIP: Perform each gesture 10-15 times for best results!")
        print("     Try variations: fast/slow, large/small movements")
        print("="*60 + "\n")
    
    def run(self, camera_index=0):
        """Run data collection"""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        self.show_gesture_guide()
        
        print("Starting data collection...")
        print("Press SPACE to start recording each gesture\n")
        
        frame_timestamp_ms = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Create MediaPipe Image
                mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
                
                # Process with MediaPipe
                results = self.hands.detect_for_video(mp_image, frame_timestamp_ms)
                frame_timestamp_ms += 33  # Approximately 30 fps
                
                # Draw hand landmarks and collect data
                if results.hand_landmarks:
                    for hand_landmarks in results.hand_landmarks:
                        # Draw landmarks
                        self.draw_hand_landmarks(frame, hand_landmarks)
                        
                        # If recording, collect landmarks
                        if self.recording:
                            landmarks = self.extract_landmarks_from_result(hand_landmarks)
                            print(f"DEBUG: Raw landmarks shape: {landmarks.shape}, sample: {landmarks[0]}")
                            print(f"DEBUG: Raw landmarks range - min: {landmarks.min():.4f}, max: {landmarks.max():.4f}")
                            
                            normalized = self.normalize_landmarks(landmarks)
                            print(f"DEBUG: Normalized shape: {normalized.shape}, sample: {normalized[0]}")
                            print(f"DEBUG: Normalized range - min: {normalized.min():.4f}, max: {normalized.max():.4f}")
                            
                            self.landmark_buffer.append(normalized)
                            
                            # Check if we have enough frames
                            if len(self.landmark_buffer) >= self.num_frames:
                                self.save_gesture()
                                self.recording = False
                else:
                    # No hand detected - show warning if recording
                    if self.recording:
                        cv2.putText(frame, "NO HAND DETECTED - SHOW YOUR HAND!", 
                                   (frame.shape[1]//2 - 300, 250),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                
                # Draw UI
                frame = self.draw_ui(frame)
                
                # Show frame
                cv2.imshow('Gesture Data Collection', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nQuitting and processing data...")
                    break
                elif key == ord(' '):
                    if not self.recording:
                        self.recording = True
                        self.landmark_buffer = []
                        print(f"Recording {self.gestures[self.current_gesture]}...")
                    else:
                        self.recording = False
                        self.landmark_buffer = []
                        print("Recording cancelled")
                elif key == ord('n'):
                    self.current_gesture = (self.current_gesture + 1) % len(self.gestures)
                    print(f"Switched to: {self.gestures[self.current_gesture]}")
                elif key == ord('p'):
                    self.current_gesture = (self.current_gesture - 1) % len(self.gestures)
                    print(f"Switched to: {self.gestures[self.current_gesture]}")
                elif key == ord('r'):
                    gesture_name = self.gestures[self.current_gesture]
                    # Get screen size from current frame
                    height, width, _ = frame.shape
                    
                    # Create fullscreen window
                    cv2.namedWindow('Confirm Reset', cv2.WINDOW_NORMAL)
                    cv2.setWindowProperty('Confirm Reset', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    
                    # Create dialog with screen dimensions
                    dialog = np.zeros((height, width, 3), dtype=np.uint8)
                    
                    # Add semi-transparent background
                    cv2.rectangle(dialog, (50, 50), (width-50, height-50), (40, 40, 40), -1)
                    cv2.rectangle(dialog, (50, 50), (width-50, height-50), (255, 255, 255), 3)
                    
                    # Warning icon area
                    cv2.rectangle(dialog, (width//2 - 60, 120), (width//2 + 60, 240), (0, 0, 255), -1)
                    cv2.putText(dialog, "!", (width//2 - 25, 210),
                               cv2.FONT_HERSHEY_SIMPLEX, 3.5, (255, 255, 255), 8)
                    
                    # Main text - larger and bolder
                    cv2.putText(dialog, "RESET ALL SAMPLES?", (width//2 - 280, height//2 - 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 4)
                    cv2.putText(dialog, f"Gesture: {gesture_name}", (width//2 - 200, height//2 + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
                    
                    # Instruction text - bold and clear
                    cv2.putText(dialog, "Press Y to CONFIRM", (width//2 - 220, height//2 + 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    cv2.putText(dialog, "Press N to CANCEL", (width//2 - 210, height//2 + 150),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 100, 255), 3)
                    
                    cv2.imshow('Confirm Reset', dialog)
                    
                    # Wait for confirmation
                    while True:
                        confirm_key = cv2.waitKey(0) & 0xFF
                        if confirm_key == ord('y') or confirm_key == ord('Y'):
                            gesture_dir = self.output_dir / gesture_name
                            for file in gesture_dir.glob("*.npy"):
                                file.unlink()
                            self.samples_collected[gesture_name] = 0
                            print(f"Reset {gesture_name} samples")
                            cv2.destroyWindow('Confirm Reset')
                            break
                        elif confirm_key == ord('n') or confirm_key == ord('N'):
                            print("Reset cancelled")
                            cv2.destroyWindow('Confirm Reset')
                            break
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.hands.close()
            self.show_summary()
    
    def show_summary(self):
        """Show collection summary"""
        print("\n" + "="*60)
        print("DATA COLLECTION SUMMARY")
        print("="*60)
        
        total = 0
        for gesture, count in self.samples_collected.items():
            print(f"{gesture:15s}: {count:3d} samples")
            total += count
        
        print("-"*60)
        print(f"{'TOTAL':15s}: {total:3d} samples")
        print("="*60)
        
        if total > 0:
            print(f"\nData saved to: {self.output_dir}")
            print("\nNext steps:")
            print(f"Train with: python train_gesture_crnn.py --data_dir {self.output_dir}")
        else:
            print("\nNo data collected. Try again!")


def main():
    print("="*60)
    print("PERSONALIZED GESTURE DATA COLLECTION")
    print("="*60)
    print("\nThis tool will help you create a gesture dataset")
    print("trained specifically on YOUR hand movements!")
    print("\nRecommendation: Collect 10-15 samples per gesture")
    print("="*60 + "\n")
    
    collector = GestureCollector(
        output_dir='my_gestures',
        num_frames=24
    )
    
    collector.run()


if __name__ == "__main__":
    main()
