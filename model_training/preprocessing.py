import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os


def load_hand_data_from_json(filepath):
    """
    Load hand landmark data from JSON file (pandas DataFrame format).
    Returns:
        DataFrame with hand landmark coordinates
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    return df


def extract_landmark_coordinates(df, num_landmarks=21):
    """
    Extract x, y, z coordinates for all landmarks from DataFrame.
    Returns:
        numpy array of shape (num_frames, num_landmarks, 3) containing x, y, z coordinates
    """
    num_frames = len(df)
    coordinates = np.zeros((num_frames, num_landmarks, 3))
    
    # Assuming:
    for landmark_idx in range(num_landmarks):
        x_col = f'hand_0_Left_landmark_{landmark_idx}_x'
        y_col = f'hand_0_Left_landmark_{landmark_idx}_y'
        z_col = f'hand_0_Left_landmark_{landmark_idx}_z'


        #load only if columns exist x,y,z cordinets 
        if x_col in df.columns and y_col in df.columns and z_col in df.columns:
            coordinates[:, landmark_idx, 0] = df[x_col].values
            coordinates[:, landmark_idx, 1] = df[y_col].values
            coordinates[:, landmark_idx, 2] = df[z_col].values
    
    return coordinates


def normalize_coordinates_wrist(coordinates):
    """
    this is just for 0 landmark of wrist
    Normalize hand coordinates relative to the wrist
    Makes the representation translation-invariant.    
    Returns:
        Normalized coordinates relative to wrist
    """
    wrist = coordinates[:, 0:1, :] # Shape: (num_frames, 1, 3)
    normalized = coordinates - wrist
    return normalized


def normalize_coordinates_scale(coordinates):
    """
    Normalize coordinates by the palm size (distance between wrist and middle finger base).
    Makes the representation scale-invariant.    
    Returns:
        Scale-normalized coordinates
    """
    # Landmark 0 is wrist, landmark 9 is middle finger base
    wrist = coordinates[:, 0, :]  # Shape: (num_frames, 3)
    middle_finger_base = coordinates[:, 9, :]  # Shape: (num_frames, 3)
    
    # Calculate palm size (Euclidean distance)
    palm_size = np.linalg.norm(middle_finger_base - wrist, axis=1, keepdims=True)  # Shape: (num_frames, 1)
    
    # Avoid division by zero
    palm_size = np.where(palm_size == 0, 1, palm_size)
    palm_size = palm_size.reshape(-1, 1, 1)  # Shape: (num_frames, 1, 1)
    
    # Normalize by palm size
    normalized = coordinates / palm_size
    
    return normalized


def normalize_minmax(coordinates):
    """
    Min-max normalization to scale coordinates to [0, 1] range.     
    Returns:
        Min-max normalized coordinates
    """
    num_frames, num_landmarks, num_coords = coordinates.shape
    
    # Reshape for scaling
    reshaped = coordinates.reshape(num_frames, -1)  # (num_frames, num_landmarks * 3)
    
    # Apply min-max scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    normalized = scaler.fit_transform(reshaped)
    
    # Reshape back
    normalized = normalized.reshape(num_frames, num_landmarks, num_coords)
    
    return normalized


def normalize_standardize(coordinates):
    """
    Standardization (z-score normalization) - zero mean and unit variance.
    Returns:
        Standardized coordinates
    """
    num_frames, num_landmarks, num_coords = coordinates.shape
    
    # Reshape for scaling
    reshaped = coordinates.reshape(num_frames, -1)  # (num_frames, num_landmarks * 3)
    
    # Apply standardization
    scaler = StandardScaler()
    standardized = scaler.fit_transform(reshaped)
    
    # Reshape back
    standardized = standardized.reshape(num_frames, num_landmarks, num_coords)
    
    return standardized


def preprocess_hand_landmarks(filepath, method='wrist_relative'):
    """
    function call of all predefined functions 
    Complete preprocessing pipeline for hand landmark data.
    Returns:
        Preprocessed and normalized coordinates
    """
    # Load data
    df = load_hand_data_from_json(filepath)
    
    # Extract coordinates (num_frames, num_landmarks, with numpy array)
    coordinates = extract_landmark_coordinates(df)
    
    # Apply normalization based on method
    #wrist is main anchored point to call all other functions
    if method == 'all_steps': #main used is this above is for 
        # Apply all preprocessing steps sequentially
        preprocessed = normalize_coordinates_wrist(coordinates)
        preprocessed = normalize_coordinates_scale(preprocessed)
        preprocessed = normalize_minmax(preprocessed)
        preprocessed = normalize_standardize(preprocessed)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return preprocessed


def process_all_landmarks(input_dir, output_dir, method='all_steps'):
    """
    Process all JSON files in a directory and save preprocessed data.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process all JSON files
    json_files = list(input_path.glob('*_landmarks.json'))
    
    print(f"Found {len(json_files)} JSON files in {input_dir}")
    
    for json_file in json_files:
        try:
            # Preprocess
            preprocessed = preprocess_hand_landmarks(json_file, method=method)
            
            # Save as numpy array with method name in filename
            output_file = output_path / f"{json_file.stem}_preprocessed_{method}.npy"
            np.save(output_file, preprocessed)
            
            print(f"Processed: {json_file.name} -> {output_file.name}")
        except Exception as e:
            print(f"Error processing {json_file.name}: {e}")
    
    print(f"\nPreprocessing complete! Saved to {output_dir}")


def process_all_gesture_folders(base_dir, output_base_dir, method='all_steps'):
    """
    Process all gesture folders in landmarks_output directory.
    """
    base_path = Path(base_dir)
    
    # Get all subdirectories (gesture folders)
    gesture_folders = [d for d in base_path.iterdir() if d.is_dir()]
    
    print(f"Processing {len(gesture_folders)} gesture folders...\n")
    
    for gesture_folder in gesture_folders:
        print(f"Processing gesture folder: {gesture_folder.name}")
        output_dir = Path(output_base_dir) / gesture_folder.name
        process_all_landmarks(gesture_folder, output_dir, method=method)
        print()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess landmark JSON files into .npy arrays")
    parser.add_argument("--landmarks_dir", required=True,
                        help="Folder with one sub-folder per gesture, each holding *_landmarks.json files")
    parser.add_argument("--output_dir", required=True,
                        help="Where the preprocessed .npy files are written (same sub-folder layout)")
    args = parser.parse_args()

    print("Preprocessing steps: wrist-relative -> palm-size scale -> MinMax -> Z-score")
    process_all_gesture_folders(args.landmarks_dir, args.output_dir, method='all_steps')
    print("All preprocessing complete!")
