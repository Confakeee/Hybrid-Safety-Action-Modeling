"""
VideoMAE Video Feature Extraction for iSafetyBench
Extracts video-level features using VideoMAE (Masked Autoencoder)
Fixed: Data type consistency (float32) for all operations
"""

import os
import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import json
from datetime import datetime


# ============================================================
# Configuration
# ============================================================

# Paths (reuse your existing structure)
SPLITS_DIR = Path(r"E:\Paperwriting\experiment\data\processed\splits")
VIDEOS_DIR = Path(r"E:\Paperwriting\experiment\data\processed\videos")
FEATURES_DIR = Path(r"E:\Paperwriting\experiment\data\processed\feature\features_videomae")  

TRAIN_SPLIT_FILE = Path(r"E:\Paperwriting\experiment\data\processed\splits\train.txt")
VAL_SPLIT_FILE = Path(r"E:\Paperwriting\experiment\data\processed\splits\val.txt")
TEST_SPLIT_FILE = Path(r"E:\Paperwriting\experiment\data\processed\splits\test.txt")

# Feature extraction parameters
NUM_FRAMES = 16          # VideoMAE uses 16 frames by default
FRAME_SIZE = 224         # VideoMAE-Base input size
BATCH_SIZE = 4           # VideoMAE is heavier, reduce batch size
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create output directory
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Output directory: {FEATURES_DIR}")


# ============================================================
# Video Frame Sampler (Same as your CLIP4Clip version)
# ============================================================

def sample_video_frames(video_path, num_frames=NUM_FRAMES, uniform=True):
    """
    Uniformly sample frames from video.
    
    Args:
        video_path: Path to video file
        num_frames: Number of frames to sample
        uniform: If True, uniform sampling; If False, random sampling
    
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
    
    if total_frames <= num_frames:
        indices = list(range(total_frames))
        indices = indices + [indices[-1]] * (num_frames - len(indices))
    else:
        if uniform:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        else:
            indices = sorted(np.random.choice(total_frames, num_frames, replace=False))
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if not ret:
            if frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8))
            continue
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (FRAME_SIZE, FRAME_SIZE))
        frames.append(frame_resized)
    
    cap.release()
    
    if len(frames) != num_frames:
        return None, False
    
    return np.stack(frames), True


# ============================================================
# Dataset for Batch Processing (Same structure as yours)
# ============================================================

class VideoDataset(Dataset):
    """Dataset for batch video frame loading"""
    
    def __init__(self, video_paths, num_frames=NUM_FRAMES, frame_size=FRAME_SIZE):
        self.video_paths = video_paths
        self.num_frames = num_frames
        self.frame_size = frame_size
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        video_name = video_path.name
        
        frames, success = sample_video_frames(video_path, self.num_frames)
        
        if not success:
            frames = np.zeros((self.num_frames, self.frame_size, self.frame_size, 3), dtype=np.uint8)
        
        # Convert to tensor and normalize (VideoMAE uses specific normalization)
        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()  # (T, 3, H, W)
        
        # Normalize to [0, 1]
        frames_tensor = frames_tensor / 255.0
        
        # Standard ImageNet normalization (VideoMAE pretrained on Kinetics uses this)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames_tensor = (frames_tensor - mean) / std
        if idx == 0:
            print(f"DEBUG __getitem__: frames_tensor shape = {frames_tensor.shape}")
        
        return frames_tensor, video_name


# ============================================================
# VideoMAE Feature Extractor
# ============================================================
# ============================================================
# VideoMAE Feature Extractor (using official repository code)
# ============================================================

# Add import at the beginning of the file
import sys
sys.path.append(r"E:\Paperwriting\experiment\VideoMAE")  

class VideoMAEFeatureExtractor:
    """Extract video features using official VideoMAE code"""
    
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        self.device = DEVICE
        
        print("Loading VideoMAE model from official repository...")
        
        # Import official model files and helper functions
        from modeling_pretrain import PretrainVisionTransformer, _cfg
        from functools import partial
        
        # 1. Create model with exactly the same parameters as pretrain_videomae_base_patch16_224
        print("Building model architecture...")
        self.model = PretrainVisionTransformer(
            img_size=224,
            patch_size=16, 
            encoder_embed_dim=768, 
            encoder_depth=12, 
            encoder_num_heads=12,
            encoder_num_classes=0,
            decoder_num_classes=1536,
            decoder_embed_dim=384,
            decoder_num_heads=6,
            mlp_ratio=4, 
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )
        
        # 2. Load your downloaded pretrained weights
        checkpoint_path = r"E:\Paperwriting\experiment\VideoMAE\checkpoints\checkpoint.pth"
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        print(f"Loading pretrained weights from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 3. Process weight loading
        # Official weights are usually stored under the 'model' key
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # 4. Load weights into model (strict=False because we may not need decoder part)
        msg = self.model.load_state_dict(state_dict, strict=False)
        print(f"Weights loaded. Missing keys (decoder, expected): {len(msg.missing_keys)}, Unexpected keys: {len(msg.unexpected_keys)}")
        
        # 5. We only need the encoder for feature extraction, set decoder to None to save memory
        self.model.decoder = None
        self.model.encoder_to_decoder = None
        self.model.mask_token = None
        self.model.pos_embed = None
        print("Removed decoder for efficient feature extraction.")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.feature_dim = 768  # VideoMAE-Base encoder output dimension
        self.use_transformers = False
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"VideoMAE model loaded. Feature dimension: {self.feature_dim}")
        print(f"Total parameters (encoder only): {total_params:,}")
        
    def extract_features_for_split(self, split_name, video_paths, output_dir):
        """
        Extract video features
        """
        print(f"\n{'='*60}")
        print(f"Extracting features for {split_name} set")
        print(f"Total videos: {len(video_paths)}")
        print(f"{'='*60}")
        
        split_output_dir = output_dir / split_name
        split_output_dir.mkdir(parents=True, exist_ok=True)
        
        dataset = VideoDataset(video_paths)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        success_count = 0
        skip_count = 0
        debug_printed = False
        
        with torch.no_grad():
            for frames_tensor, video_names in tqdm(dataloader, desc=f"Extracting {split_name}"):
                frames_tensor = frames_tensor.to(self.device)
                
                # Ensure correct shape: (B, C, T, H, W)
                if frames_tensor.shape[1] != 3:
                    frames_tensor = frames_tensor.permute(0, 2, 1, 3, 4)
                
                if not debug_printed:
                    print(f"Input shape: {frames_tensor.shape}")
                    print(f"Value range: [{frames_tensor.min():.4f}, {frames_tensor.max():.4f}]")
                    debug_printed = True
                
                # Official model forward pass
                # Input: (B, C, T, H, W)
                # Output: (B, 768) — encoder's [CLS] token
                # Create an all-False mask, indicating all patches are visible
                B, C, T, H, W = frames_tensor.shape
                # Calculate the actual number of patches used by the model
                # PatchEmbed processes video of size (16, 224, 224) into 1568 patches
                # Formula: (T // tubelet_size) * (H // patch_size) * (W // patch_size)
                num_patches = (T // 2) * (H // 16) * (W // 16)  # 8 * 14 * 14 = 1568
                mask = torch.zeros(B, num_patches, dtype=torch.bool, device=self.device)  # All False = all visible

                # Use only encoder for feature extraction
                x_vis = self.model.encoder(frames_tensor, mask)  # [B, N_vis, 768]
                video_features = x_vis.mean(dim=1)  # Average over visible patches, get (B, 768)
                print(f"x_vis shape: {x_vis.shape}")  # Should be (B, 1568, 768)
                print(f"x_vis mean: {x_vis.mean():.4f}, std: {x_vis.std():.4f}")

                video_features = x_vis.mean(dim=1)  # Average over patch dimension
                print(f"video_features shape: {video_features.shape}")  # Should be (B, 768)
                print(f"video_features mean: {video_features.mean():.4f}, std: {video_features.std():.4f}")

                if success_count == 0:
                    print(f"Feature shape: {video_features.shape}")
                    print(f"Feature mean: {video_features.mean():.4f}, std: {video_features.std():.4f}")
                
                for i, video_name in enumerate(video_names):
                    output_path = split_output_dir / f"{video_name.replace('.mp4', '.pt')}"
                    
                    if output_path.exists():
                        skip_count += 1
                        continue
                    
                    feature = video_features[i].cpu().float()
                    torch.save(feature, output_path)
                    success_count += 1
        
        print(f"\n{split_name} set statistics:")
        print(f"  - Successfully extracted: {success_count}")
        print(f"  - Skipped (already exist): {skip_count}")
        
        return success_count

                    
                            

# ============================================================
# Main Function (Almost identical to your CLIP4Clip version)
# ============================================================

def main():
    print("="*60)
    print("VideoMAE Video Feature Extraction for iSafetyBench")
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
    
    # Initialize extractor
    extractor = VideoMAEFeatureExtractor(batch_size=BATCH_SIZE)
    
    # Extract features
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
        'feature_dim': extractor.feature_dim,
        'model': 'VideoMAE-Base',
        'pretrained': 'MCG-NJU/videomae-base (Kinetics-400)',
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
    
    # Verify features
    verify_features(FEATURES_DIR, extractor.feature_dim)


def verify_features(features_dir, expected_dim=768):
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
            feat = torch.load(pt_files[0])
            print(f"  Example: {pt_files[0].name} -> shape {feat.shape}, dtype {feat.dtype}")
            print(f"    Feature range: [{feat.min():.4f}, {feat.max():.4f}]")
            print(f"    Feature mean: {feat.mean():.4f}")
            
            if feat.shape[0] == expected_dim:
                print(f"     Correct dimension: {feat.shape[0]}")
            else:
                print(f"     Unexpected dimension: {feat.shape[0]}, expected: {expected_dim}")


if __name__ == "__main__":
    main()