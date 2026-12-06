"""
CRNN (CNN + LSTM) Training Script for Gesture Recognition
Designed for hand landmark data (24 frames, 21 landmarks, 3 coordinates)
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import json


class GestureDataset(Dataset):
    """Dataset class for loading gesture landmark data"""
    
    def __init__(self, data, labels, transform=None):
        """
        Args:
            data: numpy array of shape (N, 24, 21, 3)
            labels: numpy array of shape (N,)
            transform: optional data augmentation
        """
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        
        if self.transform:
            x = self.transform(x)
        
        return x, y


class GestureCRNN(nn.Module):
    """
    CRNN model for gesture recognition using 1D CNN
    Architecture: 1D CNN for temporal-spatial features -> LSTM for temporal dependencies -> FC classifier
    More suitable for sequential landmark data
    """
    
    def __init__(self, num_classes=7, num_landmarks=21, num_coords=3, 
                 cnn_channels=[64, 128, 256], lstm_hidden=128, lstm_layers=2, dropout=0.5):
        """
        Args:
            num_classes: Number of gesture classes (default: 7)
            num_landmarks: Number of hand landmarks (default: 21)
            num_coords: Number of coordinates per landmark (default: 3 for x,y,z)
            cnn_channels: List of 1D CNN output channels for each layer
            lstm_hidden: Hidden size of LSTM
            lstm_layers: Number of LSTM layers
            dropout: Dropout rate (increased for regularization)
        """
        super(GestureCRNN, self).__init__()
        
        self.num_landmarks = num_landmarks
        self.num_coords = num_coords
        input_features = num_landmarks * num_coords  # 21 * 3 = 63
        
        # 1D CNN layers for temporal-spatial feature extraction
        # Input shape: (batch, features=63, seq_len=24)
        # This treats landmarks*coords as channels and applies 1D conv across time
        
        self.cnn = nn.Sequential(
            # First conv block
            nn.Conv1d(input_features, cnn_channels[0], kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Second conv block with increased receptive field
            nn.Conv1d(cnn_channels[0], cnn_channels[1], kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Third conv block with max pooling
            nn.Conv1d(cnn_channels[1], cnn_channels[2], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels[2]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),  # Reduce temporal dimension: 24 -> 12
            nn.Dropout(dropout),
        )
        
        # Calculate CNN output size
        self.cnn_output_size = cnn_channels[2]
        
        # LSTM for capturing long-term temporal dependencies
        self.lstm = nn.LSTM(
            input_size=self.cnn_output_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism to focus on important timesteps
        self.attention = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.Tanh(),
            nn.Linear(lstm_hidden, 1)
        )
        
        # Fully connected classifier with stronger regularization
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch, seq_len=24, landmarks=21, coords=3)
        Returns:
            Output logits of shape (batch, num_classes)
        """
        batch_size, seq_len, landmarks, coords = x.shape
        
        # Reshape to (batch, features=63, seq_len=24) for 1D CNN
        x = x.view(batch_size, landmarks * coords, seq_len)
        
        # Apply 1D CNN
        x = self.cnn(x)  # Shape: (batch, cnn_channels[-1], seq_len/2)
        
        # Transpose for LSTM: (batch, seq_len, features)
        x = x.transpose(1, 2)  # Shape: (batch, seq_len/2, cnn_output_size)
        
        # Apply LSTM
        lstm_out, _ = self.lstm(x)  # Shape: (batch, seq_len/2, lstm_hidden*2)
        
        # Apply attention mechanism
        attention_weights = self.attention(lstm_out)  # Shape: (batch, seq_len/2, 1)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        # Weighted sum of LSTM outputs
        x = torch.sum(lstm_out * attention_weights, dim=1)  # Shape: (batch, lstm_hidden*2)
        
        # Apply classifier
        x = self.fc(x)  # Shape: (batch, num_classes)
        
        return x


def load_data(data_dir, gesture_classes):
    """
    Load all gesture data from directory structure
    
    Args:
        data_dir: Path to preprocessed_landmarks directory
        gesture_classes: List of gesture class names
    
    Returns:
        X: numpy array of shape (N, 24, 21, 3)
        y: numpy array of shape (N,) with class indices
    """
    X_list = []
    y_list = []
    
    print("Loading data...")
    for class_idx, gesture in enumerate(gesture_classes):
        gesture_path = Path(data_dir) / gesture
        
        if not gesture_path.exists():
            print(f"Warning: {gesture} directory not found at {gesture_path}")
            continue
        
        npy_files = list(gesture_path.glob("*.npy"))
        print(f"  {gesture}: {len(npy_files)} samples")
        
        for npy_file in npy_files:
            try:
                data = np.load(npy_file)
                
                # Validate shape
                if data.shape != (24, 21, 3):
                    print(f"Warning: Skipping {npy_file.name} - invalid shape {data.shape}")
                    continue
                
                # Check for invalid data
                if np.isnan(data).any() or np.isinf(data).any():
                    print(f"Warning: Skipping {npy_file.name} - contains NaN or Inf")
                    continue
                
                X_list.append(data)
                y_list.append(class_idx)
                
            except Exception as e:
                print(f"Error loading {npy_file}: {e}")
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    print(f"\nTotal samples loaded: {len(X)}")
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    return X, y


def apply_final_normalization(X_train, X_val, X_test):
    """
    Apply MinMax scaling and Standardization to the entire dataset
    These are the missing steps from collect_your_gesture.py
    
    Args:
        X_train: Training data (N, 24, 21, 3)
        X_val: Validation data
        X_test: Test data
    
    Returns:
        Normalized X_train, X_val, X_test
    """
    print("\nApplying final normalization (MinMax + Standardization)...")
    
    # Get original shapes
    train_shape = X_train.shape
    val_shape = X_val.shape
    test_shape = X_test.shape
    
    # Reshape to 2D for scaling (samples, features)
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_val_flat = X_val.reshape(len(X_val), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)
    
    # Step 1: MinMax scaling [0, 1]
    minmax_scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_flat = minmax_scaler.fit_transform(X_train_flat)
    X_val_flat = minmax_scaler.transform(X_val_flat)
    X_test_flat = minmax_scaler.transform(X_test_flat)
    
    # Step 2: Standardization (zero mean, unit variance)
    standard_scaler = StandardScaler()
    X_train_flat = standard_scaler.fit_transform(X_train_flat)
    X_val_flat = standard_scaler.transform(X_val_flat)
    X_test_flat = standard_scaler.transform(X_test_flat)
    
    # Reshape back to original shape
    X_train = X_train_flat.reshape(train_shape)
    X_val = X_val_flat.reshape(val_shape)
    X_test = X_test_flat.reshape(test_shape)
    
    print(f"  Train - Min: {X_train.min():.4f}, Max: {X_train.max():.4f}, Mean: {X_train.mean():.4f}")
    print(f"  Val   - Min: {X_val.min():.4f}, Max: {X_val.max():.4f}, Mean: {X_val.mean():.4f}")
    print(f"  Test  - Min: {X_test.min():.4f}, Max: {X_test.max():.4f}, Mean: {X_test.mean():.4f}")
    
    # Save scalers for inference later
    scalers = {
        'minmax': minmax_scaler,
        'standard': standard_scaler
    }
    
    return X_train, X_val, X_test, scalers


def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_per_gesture_accuracy(all_labels, all_preds, class_names, save_path='per_gesture_accuracy.png'):
    """
    Plot per-gesture accuracy metrics (Precision, Recall, F1-Score)
    
    Args:
        all_labels: True labels
        all_preds: Predicted labels
        class_names: List of class names
        save_path: Path to save the plot
    """
    from sklearn.metrics import precision_recall_fscore_support
    
    # Calculate per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=range(len(class_names))
    )
    
    # Convert to percentages
    precision = precision * 100
    recall = recall * 100
    f1 = f1 * 100
    
    # Calculate per-class accuracy
    accuracy_per_class = []
    for i in range(len(class_names)):
        class_mask = np.array(all_labels) == i
        if class_mask.sum() > 0:
            correct = ((np.array(all_preds)[class_mask]) == i).sum()
            acc = 100.0 * correct / class_mask.sum()
            accuracy_per_class.append(acc)
        else:
            accuracy_per_class.append(0.0)
    
    # Create grouped bar chart
    x = np.arange(len(class_names))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    bars1 = ax.bar(x - 1.5*width, precision, width, label='Precision', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x - 0.5*width, recall, width, label='Recall', color='#2ecc71', alpha=0.8)
    bars3 = ax.bar(x + 0.5*width, f1, width, label='F1-Score', color='#e74c3c', alpha=0.8)
    bars4 = ax.bar(x + 1.5*width, accuracy_per_class, width, label='Accuracy', color='#f39c12', alpha=0.8)
    
    ax.set_xlabel('Gesture Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Per-Gesture Performance Metrics', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim([85, 102])
    
    # Add value labels on bars
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    add_value_labels(bars3)
    add_value_labels(bars4)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Per-gesture accuracy plot saved to {save_path}")
    plt.close()
    
    return precision, recall, f1, accuracy_per_class, support


def save_per_gesture_metrics(all_labels, all_preds, class_names, save_path='gesture_metrics_detailed.txt'):
    """
    Save detailed per-gesture metrics to a text file
    
    Args:
        all_labels: True labels
        all_preds: Predicted labels
        class_names: List of class names
        save_path: Path to save the text file
    """
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    
    # Calculate per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=range(len(class_names))
    )
    
    # Calculate per-class accuracy
    accuracy_per_class = []
    for i in range(len(class_names)):
        class_mask = np.array(all_labels) == i
        if class_mask.sum() > 0:
            correct = ((np.array(all_preds)[class_mask]) == i).sum()
            acc = correct / class_mask.sum()
            accuracy_per_class.append(acc)
        else:
            accuracy_per_class.append(0.0)
    
    # Overall accuracy
    overall_accuracy = accuracy_score(all_labels, all_preds)
    
    # Write to file
    with open(save_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("DETAILED PER-GESTURE PERFORMANCE METRICS\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Total Test Samples: {len(all_labels)}\n")
        f.write(f"Overall Test Accuracy: {overall_accuracy*100:.2f}%\n\n")
        
        f.write("-"*80 + "\n")
        f.write(f"{'Gesture':<20} {'Acc%':<10} {'Prec%':<10} {'Rec%':<10} {'F1%':<10} {'Support':<10}\n")
        f.write("-"*80 + "\n")
        
        for i, gesture in enumerate(class_names):
            f.write(f"{gesture:<20} "
                   f"{accuracy_per_class[i]*100:>8.2f}% "
                   f"{precision[i]*100:>8.2f}% "
                   f"{recall[i]*100:>8.2f}% "
                   f"{f1[i]*100:>8.2f}% "
                   f"{int(support[i]):>8d}\n")
        
        f.write("-"*80 + "\n\n")
        
        # Best and worst performing gestures
        best_idx = np.argmax(f1)
        worst_idx = np.argmin(f1)
        
        f.write("SUMMARY:\n")
        f.write(f"  Best Performing Gesture:  {class_names[best_idx]} (F1: {f1[best_idx]*100:.2f}%)\n")
        f.write(f"  Worst Performing Gesture: {class_names[worst_idx]} (F1: {f1[worst_idx]*100:.2f}%)\n")
        f.write(f"  Average F1-Score: {f1.mean()*100:.2f}%\n")
        f.write(f"  Average Accuracy: {np.mean(accuracy_per_class)*100:.2f}%\n\n")
        
        f.write("="*80 + "\n")
    
    print(f"Detailed metrics saved to {save_path}")


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        # Forward pass
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += batch_y.size(0)
        correct += predicted.eq(batch_y).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def test_model(model, dataloader, device, class_names):
    """Test the model and generate detailed metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    # Generate classification report
    report = classification_report(all_labels, all_preds, 
                                   target_names=class_names, 
                                   digits=4)
    print("\nClassification Report:")
    print(report)
    
    # Generate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    return report, cm, all_preds, all_labels


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train the GestureCRNN model")
    parser.add_argument("--data_dir", required=True,
                        help="Folder with one sub-folder per gesture class holding (24, 21, 3) .npy files")
    args = parser.parse_args()

    # Configuration
    config = {
        'data_dir': args.data_dir,
        'gesture_classes': [
            'back filter',
            'fwd filter', 
            'next_vid',
            'play_pause',
            'pre_vids',
            'volume down',
            'volume up'
        ],
        'batch_size': 16,  # Reduced for better generalization
        'num_epochs': 150,  # More epochs with early stopping
        'learning_rate': 0.0005,  # Lower learning rate
        'weight_decay': 1e-3,  # Stronger L2 regularization
        'patience': 10,  # Stop training if no improvement after 10 epochs
        'seed': 42,
        
        # Model architecture - 1D CNN
        'cnn_channels': [64, 128, 256],
        'lstm_hidden': 128,
        'lstm_layers': 2,
        'dropout': 0.5,  # Increased dropout for regularization
        
        # Save paths
        'model_save_path': 'gesture_crnn_model.pth',
        'scalers_save_path': 'scalers.pkl',
        'config_save_path': 'model_config.json',
    }
    
    # Set random seeds for reproducibility
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['seed'])
        torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Device configuration - Force GPU usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("\n" + "="*70)
    print(f"DEVICE CONFIGURATION")
    print("="*70)
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("WARNING: CUDA not available, using CPU")
    print("="*70)
    
    # Load data
    X, y = load_data(config['data_dir'], config['gesture_classes'])
    
    if len(X) == 0:
        print("Error: No data loaded! Please check your data directory.")
        return
    
    # Print class distribution
    print("\nClass distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for class_idx, count in zip(unique, counts):
        print(f"  {config['gesture_classes'][class_idx]}: {count} samples")
    
    # Split data: 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=config['seed'], stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=config['seed'], stratify=y_temp
    )
    
    print(f"\nDataset split:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    
    # Apply final normalization (MinMax + Standardization)
    X_train, X_val, X_test, scalers = apply_final_normalization(X_train, X_val, X_test)
    
    # Create datasets and dataloaders
    train_dataset = GestureDataset(X_train, y_train)
    val_dataset = GestureDataset(X_val, y_val)
    test_dataset = GestureDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                           shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], 
                            shuffle=False, num_workers=0)
    
    # Create model
    model = GestureCRNN(
        num_classes=len(config['gesture_classes']),
        num_landmarks=21,
        num_coords=3,
        cnn_channels=config['cnn_channels'],
        lstm_hidden=config['lstm_hidden'],
        lstm_layers=config['lstm_layers'],
        dropout=config['dropout']
    ).to(device)
    
    # Print model architecture
    print("\nModel Architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], 
                          weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     factor=0.5, patience=5)
    
    # Training loop
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(config['num_epochs']):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print progress
        print(f"Epoch [{epoch+1}/{config['num_epochs']}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, config['model_save_path'])
            print(f"  → Best model saved! Val Acc: {val_acc:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
    
    # Load best model
    checkpoint = torch.load(config['model_save_path'])
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best model loaded from epoch {checkpoint['epoch']+1}")
    
    # Test the model
    print("\n" + "="*70)
    print("TESTING ON TEST SET")
    print("="*70)
    
    report, cm, preds, labels = test_model(model, test_loader, device, config['gesture_classes'])
    
    # Generate detailed per-gesture accuracy plots and metrics
    print("\nGenerating per-gesture accuracy visualizations...")
    plot_per_gesture_accuracy(labels, preds, config['gesture_classes'])
    save_per_gesture_metrics(labels, preds, config['gesture_classes'])
    
    # Plot training history
    plot_training_history(history)
    
    # Plot confusion matrix
    plot_confusion_matrix(cm, config['gesture_classes'])
    
    # Save scalers
    import pickle
    with open(config['scalers_save_path'], 'wb') as f:
        pickle.dump(scalers, f)
    print(f"\nScalers saved to {config['scalers_save_path']}")
    
    # Save config
    # Convert numpy types to python types for JSON serialization
    config_to_save = {k: (int(v) if isinstance(v, np.integer) else 
                          float(v) if isinstance(v, np.floating) else v) 
                      for k, v in config.items() 
                      if k not in ['model_save_path', 'scalers_save_path', 'config_save_path']}
    
    with open(config['config_save_path'], 'w') as f:
        json.dump(config_to_save, f, indent=4)
    print(f"Config saved to {config['config_save_path']}")
    
    print("\n" + "="*70)
    print("ALL DONE!")
    print("="*70)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {config['model_save_path']}")
    print(f"Scalers saved to: {config['scalers_save_path']}")
    print(f"Visualizations saved:")
    print(f"  - training_history.png")
    print(f"  - confusion_matrix.png")
    print(f"  - per_gesture_accuracy.png")
    print(f"Metrics saved:")
    print(f"  - gesture_metrics_detailed.txt")


if __name__ == "__main__":
    main()
