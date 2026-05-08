"""
Usage: python preprocess_and_extract_opticalflow_mean.py
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import random
import json
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ==================== Configuration ====================
HAZARD_DIR = r"E:\Paperwriting\dataset-iSafetyBench\isafety-bench\hazard"
NORMAL_DIR = r"E:\Paperwriting\dataset-iSafetyBench\isafety-bench\normal"
OUTPUT_DIR = r"E:\Paperwriting\experiment\results"
NUM_FRAMES = 16
UNIFORM_RATIO = 0.4
PEAK_WINDOW = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Pooling method (modify here to switch) ──
# "mean"           → average all tokens
# "motion_weighted" → optical flow magnitude weighted (recommended for zero-shot)
# "max"            → max value per dimension
POOLING_METHOD = "mean"

# ── Acceleration options ──
FLOW_STRIDE = 5        # optical flow stride
RESIZE_SIZE = 160      # frame resize size
SAVE_EVERY = 20        # save every 20 new videos

# ── Random seed (for reproducibility) ──
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================== Sampler (reproducible version) ====================
class DualTVL1Sampler:
    def __init__(self, num_frames=16, uniform_ratio=0.5, peak_window=5, seed=42):
        self.num_frames = num_frames
        self.uniform_ratio = uniform_ratio
        self.peak_window = peak_window
        self.flow_calc = cv2.optflow.createOptFlow_DualTVL1()
        self.rng = np.random.default_rng(seed)

    def compute_flow(self, video_path, stride=3):
        """Sparse optical flow: compute every stride frames"""
        cap = cv2.VideoCapture(str(video_path))
        frames, flows = [], []
        ret, prev = cap.read()
        if not ret:
            cap.release()
            return [], np.array([])
        prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        frames.append(prev)
        flows.append(0.0)
        frame_idx = 0
        while True:
            ret, curr = cap.read()
            if not ret:
                break
            frame_idx += 1
            frames.append(curr)
            
            if frame_idx % stride == 0:
                curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
                flow = self.flow_calc.calc(prev_gray, curr_gray, None)
                mag = float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)))
                flows.append(mag)
                prev_gray = curr_gray
            else:
                flows.append(flows[-1] if len(flows) > 0 else 0.0)
        cap.release()
        return frames, np.array(flows, dtype=np.float32)

    def detect_peaks(self, flows):
        if len(flows) == 0:
            return np.array([], dtype=int)
        mean_f, std_f = float(np.mean(flows)), float(np.std(flows))
        if std_f < 1e-6 and mean_f < 1e-6:
            return np.array([], dtype=int)
        thresh = max(mean_f + 1.5 * std_f, 0.5)
        suppressed = np.zeros(len(flows), dtype=bool)
        peaks = []
        for i in range(len(flows)):
            if flows[i] > thresh and not suppressed[i]:
                peaks.append(i)
                suppressed[max(0, i-self.peak_window):min(len(flows), i+self.peak_window+1)] = True
        return np.array(peaks, dtype=int)

    def sample(self, frames, flows):
        T = len(frames)
        
        # Pad short videos to NUM_FRAMES
        if T < self.num_frames:
            padded_frames = frames + [frames[-1]] * (self.num_frames - T)
            padded_indices = list(range(T)) + [T - 1] * (self.num_frames - T)
            return padded_frames, padded_indices
        
        if T == self.num_frames:
            return frames, list(range(T))
        
        # T > NUM_FRAMES: optical flow guided sampling
        peaks = self.detect_peaks(flows)
        n_peak = int(self.num_frames * (1 - self.uniform_ratio))
        
        if len(peaks) >= n_peak:
            peak_idx = np.sort(self.rng.choice(peaks, n_peak, replace=False))
        else:
            peak_idx = peaks

        n_uniform = self.num_frames - len(peak_idx)
        if n_uniform > 0:
            uniform_idx = np.linspace(0, T - 1, n_uniform, dtype=int)
        else:
            uniform_idx = np.array([], dtype=int)
        
        all_idx = np.unique(np.concatenate([peak_idx, uniform_idx]))

        # Supplement insufficient frames
        if len(all_idx) < self.num_frames:
            remaining = np.setdiff1d(np.arange(T), all_idx)
            n_extra = min(self.num_frames - len(all_idx), len(remaining))
            if n_extra > 0:
                extra = self.rng.choice(remaining, n_extra, replace=False)
                all_idx = np.sort(np.concatenate([all_idx, extra]))
        
        # Truncate excess frames
        if len(all_idx) > self.num_frames:
            all_idx = np.sort(self.rng.choice(all_idx, self.num_frames, replace=False))

        return [frames[i] for i in all_idx], all_idx.tolist()
    
    
# ==================== VideoMAE Loading ====================
def load_video_encoder():
    from transformers import VideoMAEImageProcessor, VideoMAEModel
    model_name = "MCG-NJU/videomae-large"
    print(f"   Loading {model_name} ...")
    processor = VideoMAEImageProcessor.from_pretrained(model_name)
    model = VideoMAEModel.from_pretrained(model_name, torch_dtype=torch.float16).to(DEVICE).eval()
    print(f"   Pooling method: {POOLING_METHOD}")
    return processor, model


# ==================== Pluggable Pooling Module ====================
class FramePooling:
    def __init__(self, method="mean"):
        self.method = method

    def __call__(self, hidden, flows=None, num_frames=None):
        if self.method == "mean":
            video_feat = hidden.mean(dim=1)
        elif self.method == "max":
            video_feat = hidden.max(dim=1).values
        elif self.method == "motion_weighted":
            if flows is None or num_frames is None:
                video_feat = hidden.mean(dim=1)
            else:
                L = hidden.shape[1]
                tokens_per_frame = L // num_frames
                flows_t = torch.tensor(flows, dtype=torch.float32)
                frame_weights = flows_t / (flows_t.sum() + 1e-8)
                token_weights = frame_weights.repeat_interleave(tokens_per_frame)
                token_weights = token_weights.to(hidden.device).unsqueeze(0).unsqueeze(-1)
                video_feat = (hidden * token_weights).sum(dim=1)
        else:
            video_feat = hidden.mean(dim=1)
        
        return video_feat / (video_feat.norm(dim=-1, keepdim=True) + 1e-8)


# ==================== Feature Extraction ====================
@torch.no_grad()
def extract_video_feature(processor, model, frames_tensor, pooler, flows=None, verbose=False):
    from PIL import Image
    
    pil_frames = []
    for i in range(frames_tensor.shape[0]):
        frame_np = frames_tensor[i].permute(1, 2, 0).numpy().astype(np.uint8)
        pil_frames.append(Image.fromarray(frame_np))
    
    inputs = processor(images=pil_frames, return_tensors="pt")
    inputs = {k: v.to(DEVICE).half() for k, v in inputs.items()}
    outputs = model(**inputs)   # no output_hidden_states=True, to avoid extra memory
    
    hidden = outputs.last_hidden_state
    video_feat = pooler(hidden, flows=flows, num_frames=frames_tensor.shape[0])
    
    if verbose:
        print(f"     Video feature dimension: {video_feat.shape}")
        print(f"     Pooling method: {pooler.method}")
    
    # Only return video-level feature, no frame-level feature
    return video_feat.cpu()


# ==================== Batch Processing (save every 20 + resume + no frame-level features) ====================
def process_videos(video_dir, category, sampler, processor, model, pooler):
    videos = list(Path(video_dir).glob("*.mp4"))
    output_path = os.path.join(OUTPUT_DIR, f"{category}_features.pt")
    flow_path = os.path.join(OUTPUT_DIR, f"{category}_flow_data.json")
    
    features = {}
    flow_data = {}

    # Load existing features, clean old frame-level features if any
    if os.path.exists(output_path):
        features = torch.load(output_path, map_location="cpu")
        cleaned = 0
        for k, v in features.items():
            if isinstance(v, dict) and "frames" in v:
                del v["frames"]
                cleaned += 1
        print(f"   Loaded {len(features)} existing features")
        if cleaned > 0:
            print(f"   Cleaned frame-level features from {cleaned} videos")
            torch.save(features, output_path)

    if os.path.exists(flow_path):
        with open(flow_path, "r", encoding="utf-8") as f:
            flow_data = json.load(f)
    
    failed = []
    peak_stats = {"no_peaks": 0, "few_peaks": 0, "many_peaks": 0}
    first_video = True
    new_count = 0
    
    for vp in tqdm(videos, desc=f"Processing {category}"):
        if vp.stem in features:
            continue
        
        try:
            frames, flows = sampler.compute_flow(vp, stride=FLOW_STRIDE)
            if len(frames) == 0:
                failed.append(f"{vp.stem}: no frames")
                continue
            
            peaks = sampler.detect_peaks(flows)
            if len(peaks) == 0:
                peak_stats["no_peaks"] += 1
            elif len(peaks) < 3:
                peak_stats["few_peaks"] += 1
            else:
                peak_stats["many_peaks"] += 1
            
            sampled_frames, indices = sampler.sample(frames, flows)
            sampled_flows = flows[indices] if pooler.method == "motion_weighted" else None
            
            processed_frames = []
            for f in sampled_frames:
                f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                f_resized = cv2.resize(f_rgb, (RESIZE_SIZE, RESIZE_SIZE))
                processed_frames.append(f_resized)
            
            frames_tensor = torch.from_numpy(np.stack(processed_frames))
            frames_tensor = frames_tensor.permute(0, 3, 1, 2).half()
            
            video_feat = extract_video_feature(
                processor, model, frames_tensor, pooler,
                flows=sampled_flows,
                verbose=first_video
            )
            first_video = False
            
            # Only save video, no frames
            features[vp.stem] = {"video": video_feat}
            flow_data[vp.stem] = {
                "flows": [round(float(x), 4) for x in flows],
                "sampled_indices": indices
            }
            
            new_count += 1

            # Save every SAVE_EVERY new videos
            if new_count % SAVE_EVERY == 0:
                torch.save(features, output_path)
                with open(flow_path, "w", encoding="utf-8") as f:
                    json.dump(flow_data, f, indent=2)
                print(f"\n   Saved checkpoint: {new_count} new videos processed for {category}")
            
        except Exception as e:
            print(f"\n   ERROR on {vp.stem}: {str(e)[:200]}")
            failed.append(f"{vp.stem}: {str(e)[:100]}")
    
    # Final save for remaining videos
    torch.save(features, output_path)
    with open(flow_path, "w", encoding="utf-8") as f:
        json.dump(flow_data, f, indent=2)
    
    if failed:
        print(f"\n    {len(failed)}/{len(videos)} videos failed")
    
    if first_video:
        print(f"    No new videos processed (all may already exist)")
    
    print(f"   Final saved: {len(features)} features to {output_path}")
    return features, flow_data
    
    
# ==================== Main ====================
def main():
    print("=" * 60)
    print("iSafetyBench — Optical Flow Sampling + VideoMAE Feature Extraction")
    print(f"  Pooling: {POOLING_METHOD}")
    print(f"  Flow Stride: {FLOW_STRIDE}")
    print(f"  Resize: {RESIZE_SIZE}")
    print(f"  Seed: {SEED}")
    print("=" * 60)
    
    processor, model = load_video_encoder()
    pooler = FramePooling(method=POOLING_METHOD)
    sampler = DualTVL1Sampler(NUM_FRAMES, UNIFORM_RATIO, PEAK_WINDOW, seed=SEED)
    
    print("\nProcessing videos...")
    hazard_feats, hazard_flows = process_videos(HAZARD_DIR, "hazard", sampler, processor, model, pooler)
    normal_feats, normal_flows = process_videos(NORMAL_DIR, "normal", sampler, processor, model, pooler)
    
    print(f"\nHazard: {len(hazard_feats)}, Normal: {len(normal_feats)}")
    print(f"\n✓ Done! All features saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()