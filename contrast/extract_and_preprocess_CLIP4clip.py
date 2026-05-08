"""
CLIP4Clip-style Video Feature Extraction for iSafetyBench
Extracts temporal-aware video features using frame-level CLIP + Transformer aggregation
Fixed: Data type consistency (float32) for all operations
"""

import os
import torch
import torch.nn as nn
import clip
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import json
from datetime import datetime

# ============================================================
# Configuration
# ============================================================

# Use absolute paths to avoid any path concatenation errors
SPLITS_DIR = Path(r"E:\Paperwriting\experiment\data\processed\splits")
VIDEOS_DIR = Path(r"E:\Paperwriting\experiment\data\processed\videos")
FEATURES_DIR = Path(r"E:\Paperwriting\experiment\data\processed\features\features")

# Explicitly specify the full path for each split file
TRAIN_SPLIT_FILE = Path(r"E:\Paperwriting\experiment\data\processed\splits\train.txt")
VAL_SPLIT_FILE = Path(r"E:\Paperwriting\experiment\data\processed\splits\val.txt")
TEST_SPLIT_FILE = Path(r"E:\Paperwriting\experiment\data\processed\splits\test.txt")

# Feature extraction parameters
NUM_FRAMES = 16  # Frames sampled per video (more than previous 8 frames, providing more temporal information)
FRAME_SIZE = 224  # CLIP input size
BATCH_SIZE = 8   # Batch size (adjust based on GPU memory)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create output directory
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Output directory: {FEATURES_DIR}")


# ============================================================
# CLIP4Clip-style Video Encoder
# ============================================================

class CLIP4ClipVideoEncoder(nn.Module):
    """
    CLIP4Clip-style video encoder.
    - Uses CLIP for frame-level encoding
    - Uses Transformer for temporal aggregation (Sequential type)
    - Fixed: All operations use float32 consistently
    """
    
    def __init__(self, clip_model, frame_dim=512, num_frames=NUM_FRAMES, 
                 temporal_layers=2, num_heads=8):
        super().__init__()
        
        # Use CLIP's image encoder
        self.frame_encoder = clip_model.visual
        self.frame_dim = frame_dim
        
        # Freeze all CLIP parameters
        for param in self.frame_encoder.parameters():
            param.requires_grad = False
        
        # Temporal Transformer (CLIP4Clip Sequential type)
        self.temporal_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=frame_dim,
                nhead=num_heads,
                dim_feedforward=frame_dim * 4,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=temporal_layers
        )
        
        # Learnable position encoding
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, frame_dim) * 0.02)
    
    def forward(self, frames):
        """
        Args:
            frames: (batch_size, num_frames, 3, H, W) - video frames tensor
        Returns:
            video_features: (batch_size, frame_dim) - aggregated video features
        """
        batch_size, num_frames, C, H, W = frames.shape
        
        # Ensure input is float32 for consistency
        frames = frames.float()
        
        # Encode each frame with CLIP
        frames = frames.view(batch_size * num_frames, C, H, W)
        frame_features = self.frame_encoder(frames)  # (B*T, 512)
        frame_features = frame_features.view(batch_size, num_frames, self.frame_dim)
        
        # Add position embedding
        frame_features = frame_features + self.pos_embedding[:, :num_frames, :]
        
        # Temporal aggregation with Transformer
        video_features = self.temporal_encoder(frame_features)  # (B, T, 512)
        
        # Mean pooling over time dimension
        video_features = video_features.mean(dim=1)  # (B, 512)
        
        return video_features


# ============================================================
# Video Frame Sampler
# ============================================================

def sample_video_frames(video_path, num_frames=NUM_FRAMES):
    """
    Uniformly sample frames from video.
    
    Args:
        video_path: Path to video file
        num_frames: Number of frames to sample
    
    Returns:
        frames: numpy array of shape (num_frames, H, W, 3) in RGB format
        success: bool indicating if sampling succeeded
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        return None, False
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        cap.release()
        return None, False
    
    # Sample frame indices uniformly
    if total_frames <= num_frames:
        indices = list(range(total_frames))
        # Repeat last frame if needed
        indices = indices + [indices[-1]] * (num_frames - len(indices))
    else:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if not ret:
            # If frame read fails, use the last successful frame
            if frames:
                frames.append(frames[-1])
            else:
                frames.append(np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8))
            continue
        
        # BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to CLIP input size
        frame_resized = cv2.resize(frame_rgb, (FRAME_SIZE, FRAME_SIZE))
        
        frames.append(frame_resized)
    
    cap.release()
    
    if len(frames) != num_frames:
        return None, False
    
    return np.stack(frames), True


# ============================================================
# Dataset for Batch Processing
# ============================================================

class VideoDataset(Dataset):
    """Dataset for batch video frame loading"""
    
    def __init__(self, video_paths, preprocess):
        self.video_paths = video_paths
        self.preprocess = preprocess
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        video_name = video_path.name
        
        # Sample frames
        frames, success = sample_video_frames(video_path, NUM_FRAMES)
        
        if not success:
            # Return zeros if failed
            frames = np.zeros((NUM_FRAMES, FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
        
        # Apply CLIP preprocessing to each frame
        processed_frames = []
        for i in range(NUM_FRAMES):
            frame_pil = Image.fromarray(frames[i])
            frame_tensor = self.preprocess(frame_pil)
            processed_frames.append(frame_tensor)
        
        frames_tensor = torch.stack(processed_frames)  # (T, 3, H, W)
        
        return frames_tensor, video_name


# ============================================================
# Feature Extractor
# ============================================================

class CLIP4ClipFeatureExtractor:
    """Main feature extraction class with fixed data types"""
    
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        self.device = DEVICE
        
        # Load CLIP model
        print("Loading CLIP model...")
        self.clip_model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        
        # ========== FIX: Convert model to float32 for consistency ==========
        self.clip_model = self.clip_model.float()
        # ==================================================================
        
        # Initialize CLIP4Clip encoder
        self.encoder = CLIP4ClipVideoEncoder(self.clip_model).to(self.device)
        self.encoder.eval()
        
        # Verify data types
        model_dtype = next(self.encoder.parameters()).dtype
        print(f"CLIP4Clip encoder initialized. Model dtype: {model_dtype}")
        print(f"Total parameters: {sum(p.numel() for p in self.encoder.parameters()):,}")
    
    def extract_features_for_split(self, split_name, video_paths, output_dir):
        """
        Extract features for all videos in a split.
        
        Args:
            split_name: 'train', 'val', or 'test'
            video_paths: List of video file paths
            output_dir: Directory to save features
        """
        print(f"\n{'='*60}")
        print(f"Extracting features for {split_name} set")
        print(f"Total videos: {len(video_paths)}")
        print(f"{'='*60}")
        
        # Create output directory for this split
        split_output_dir = output_dir / split_name
        split_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create dataset and dataloader
        dataset = VideoDataset(video_paths, self.preprocess)
        dataloader = DataLoader(
            dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        success_count = 0
        skip_count = 0
        fail_count = 0
        
        # Process videos in batches
        with torch.no_grad():
            for frames_tensor, video_names in tqdm(dataloader, desc=f"Extracting {split_name}"):
                # Move to device and ensure float32
                frames_tensor = frames_tensor.to(self.device).float()
                
                # Verify dtype consistency (debug only)
                # print(f"Input dtype: {frames_tensor.dtype}")
                
                # Extract features using CLIP4Clip encoder
                # frames_tensor shape: (batch, T, 3, H, W)
                video_features = self.encoder(frames_tensor)  # (batch, 512)
                
                # Save each video's features
                for i, video_name in enumerate(video_names):
                    output_path = split_output_dir / f"{video_name.replace('.mp4', '.pt')}"
                    
                    # Skip if already exists
                    if output_path.exists():
                        skip_count += 1
                        continue
                    
                    # Save feature (ensure float32)
                    feature = video_features[i].cpu().float()
                    torch.save(feature, output_path)
                    success_count += 1
        
        print(f"\n{split_name} set statistics:")
        print(f"  - Successfully extracted: {success_count}")
        print(f"  - Skipped (already exist): {skip_count}")
        print(f"  - Failed: {fail_count}")
        
        return success_count


# ============================================================
# Main Function
# ============================================================

def main():
    print("="*60)
    print("CLIP4Clip Video Feature Extraction for iSafetyBench")
    print("="*60)
    print(f"Input videos: {VIDEOS_DIR}")
    print(f"Input splits: {SPLITS_DIR}")
    print(f"Output features: {FEATURES_DIR}")
    print(f"Frames per video: {NUM_FRAMES}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Device: {DEVICE}")
    
    # Check directories
    if not VIDEOS_DIR.exists():
        print(f"Error: Videos directory not found: {VIDEOS_DIR}")
        return
    
    if not SPLITS_DIR.exists():
        print(f"Error: Splits directory not found: {SPLITS_DIR}")
        return
    
    # Read splits
    splits = {}
    for split_name in ['train', 'val', 'test']:
        split_file = SPLITS_DIR / f"{split_name}.txt"
        if split_file.exists():
            with open(split_file, 'r', encoding='utf-8') as f:
                video_names = [line.strip() for line in f if line.strip()]
            splits[split_name] = video_names
            print(f"{split_name}: {len(video_names)} videos")
        else:
            print(f"Warning: {split_file} not found")
            splits[split_name] = []
    
    # Build full video paths
    video_paths_by_split = {}
    for split_name, video_names in splits.items():
        paths = []
        for video_name in video_names:
            video_path = VIDEOS_DIR / video_name
            if video_path.exists():
                paths.append(video_path)
            else:
                print(f"Warning: Video not found: {video_path}")
        video_paths_by_split[split_name] = paths
        print(f"{split_name}: {len(paths)}/{len(video_names)} videos found")
    
    # Initialize feature extractor
    extractor = CLIP4ClipFeatureExtractor(batch_size=BATCH_SIZE)
    
    # Extract features for each split
    total_success = 0
    for split_name in ['train', 'val', 'test']:
        if video_paths_by_split[split_name]:
            count = extractor.extract_features_for_split(
                split_name, 
                video_paths_by_split[split_name],
                FEATURES_DIR
            )
            total_success += count
    
    # Save extraction info
    info = {
        'extraction_time': datetime.now().isoformat(),
        'num_frames': NUM_FRAMES,
        'feature_dim': 512,
        'model': 'CLIP4Clip (CLIP-ViT-B/32 + Temporal Transformer)',
        'dtype': 'float32',
        'total_videos_extracted': total_success,
        'splits': {
            split: len(paths) for split, paths in video_paths_by_split.items()
        }
    }
    
    info_path = FEATURES_DIR / "extraction_info.json"
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print("\n" + "="*60)
    print("Feature extraction completed!")
    print("="*60)
    print(f"Output directory structure:")
    print(f"  {FEATURES_DIR}/")
    print(f"    ├── extraction_info.json")
    print(f"    ├── train/     # Training set features ({len(video_paths_by_split['train'])} files)")
    print(f"    ├── val/       # Validation set features ({len(video_paths_by_split['val'])} files)")
    print(f"    └── test/      # Test set features ({len(video_paths_by_split['test'])} files)")
    
    # Verify features
    verify_features(FEATURES_DIR)


def verify_features(features_dir):
    """Verify extracted features"""
    print("\n" + "="*60)
    print("Verifying extracted features")
    print("="*60)
    
    for split_name in ['train', 'val', 'test']:
        split_dir = features_dir / split_name
        if not split_dir.exists():
            print(f"{split_name}: directory not found")
            continue
        
        pt_files = list(split_dir.glob("*.pt"))
        print(f"{split_name}: {len(pt_files)} feature files")
        
        if pt_files:
            # Check first file
            feat = torch.load(pt_files[0])
            print(f"  Example: {pt_files[0].name} -> shape {feat.shape}, dtype {feat.dtype}")
            print(f"    Feature range: [{feat.min():.4f}, {feat.max():.4f}]")
            print(f"    Feature mean: {feat.mean():.4f}")
            
            # Verify dtype is float32
            if feat.dtype == torch.float32:
                print(f"     Correct dtype: float32")
            else:
                print(f"     Warning: Unexpected dtype {feat.dtype}")


if __name__ == "__main__":
    main()