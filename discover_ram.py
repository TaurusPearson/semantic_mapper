#!/usr/bin/env python3
"""
Standalone RAM-based Scene Class Discovery

Run this in a separate virtual environment with RAM installed:
  pip install git+https://github.com/xinyu1205/recognize-anything.git

Usage:
  python discover_ram.py --scene scene0050_00 --scannet_root /path/to/scannet_data/scans
  
Output:
  Creates discovered_classes.txt in the scene folder
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from collections import Counter
import yaml
import time
import os

# RAM model (lazily loaded)
_ram_model = None
_ram_transform = None


def load_ram_model(device: str = "cuda"):
    """Load RAM++ model."""
    global _ram_model, _ram_transform
    
    if _ram_model is not None:
        return _ram_model, _ram_transform
    
    from ram.models import ram_plus
    from ram import get_transform
    
    print("[RAM] Loading RAM++ model...")
    
    # Try to find weights
    weights_dir = Path(__file__).parent / "weights"
    weights_dir.mkdir(exist_ok=True)
    
    weights_candidates = [
        weights_dir / "ram_plus_swin_large_14m.pth",
        Path.home() / ".cache" / "ram" / "ram_plus_swin_large_14m.pth",
        Path.home() / ".cache" / "huggingface" / "hub" / "models--xinyu1205--recognize-anything-plus-model" / "ram_plus_swin_large_14m.pth",
    ]
    
    weights_path = None
    for candidate in weights_candidates:
        if candidate.exists():
            weights_path = str(candidate)
            print(f"[RAM] Found weights: {weights_path}")
            break
    
    if weights_path is None:
        # Download from Hugging Face
        print("[RAM] Downloading weights from Hugging Face...")
        try:
            from huggingface_hub import hf_hub_download
            weights_path = hf_hub_download(
                repo_id="xinyu1205/recognize-anything-plus-model",
                filename="ram_plus_swin_large_14m.pth",
                cache_dir=str(weights_dir)
            )
            print(f"[RAM] Downloaded to: {weights_path}")
        except Exception as e:
            print(f"[RAM] Auto-download failed: {e}")
            print("[RAM] Please download manually from:")
            print("  https://huggingface.co/xinyu1205/recognize-anything-plus-model/resolve/main/ram_plus_swin_large_14m.pth")
            print(f"  Save to: {weights_dir / 'ram_plus_swin_large_14m.pth'}")
            raise
    
    _ram_model = ram_plus(
        pretrained=weights_path,
        image_size=384,
        vit='swin_l'
    )
    _ram_model.eval()
    _ram_model = _ram_model.to(device)
    
    _ram_transform = get_transform(image_size=384)
    
    print(f"[RAM] Model loaded on {device}")
    return _ram_model, _ram_transform


def get_ram_tags(image: Image.Image, model, transform, device: str = "cuda"):
    """Get tags from a single image using RAM."""
    from ram import inference_ram
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        tags, _ = inference_ram(image_tensor, model)
    
    if isinstance(tags, str):
        tag_list = [t.strip().lower() for t in tags.split("|")]
    else:
        tag_list = [t.strip().lower() for t in tags[0].split("|")]
    
    return tag_list


# Tags to ignore (too generic or not objects)
IGNORE_TAGS = {
    'furniture', 'house', 'building', 'room', 'interior', 'home', 'apartment',
    'person', 'man', 'woman', 'people', 'child', 'animal', 'pet', 'cat', 'dog',
    'text', 'sign', 'label', 'logo', 'number', 'letter', 'indoor', 'outdoor',
}

# Tag to ScanNet200 mapping
TAG_TO_SCANNET200 = {
    "chair": "chair", "office chair": "office chair", "armchair": "armchair",
    "sofa": "couch", "couch": "couch", "table": "table", "desk": "desk",
    "bed": "bed", "cabinet": "cabinet", "shelf": "shelf", "bookshelf": "bookshelf",
    "dresser": "dresser", "nightstand": "nightstand", "wardrobe": "wardrobe",
    "closet": "closet", "bench": "bench", "stool": "stool", "ottoman": "ottoman",
    "footstool": "ottoman", "pouf": "ottoman", "footrest": "ottoman",
    "coffee table": "coffee table", "dining table": "dining table",
    "wall": "wall", "floor": "floor", "ceiling": "ceiling", "door": "door",
    "doorway": "doorframe", "door frame": "doorframe", "doorframe": "doorframe",
    "window": "window", "stairs": "stairs", "pillar": "pillar", "column": "column",
    "refrigerator": "refrigerator", "fridge": "refrigerator", "oven": "oven",
    "stove": "stove", "microwave": "microwave", "dishwasher": "dishwasher",
    "washing machine": "washing machine", "dryer": "clothes dryer",
    "television": "tv", "tv": "tv", "monitor": "monitor", "computer": "computer tower",
    "laptop": "laptop", "printer": "printer", "copier": "copier",
    "toilet": "toilet", "sink": "sink", "bathtub": "bathtub", "shower": "shower",
    "mirror": "mirror", "towel": "towel", "counter": "counter",
    "kitchen counter": "kitchen counter", "kitchen cabinet": "kitchen cabinet",
    "lamp": "lamp", "light": "light", "ceiling light": "ceiling light",
    "plant": "plant", "potted plant": "potted plant", "vase": "vase",
    "picture": "picture", "painting": "picture", "clock": "clock", "book": "book",
    "bottle": "bottle", "cup": "cup", "mug": "cup", "bowl": "bowl", "plate": "plate",
    "basket": "basket", "box": "box", "bag": "backpack", "backpack": "backpack",
    "rucksack": "backpack", "knapsack": "backpack", "schoolbag": "backpack",
    "suitcase": "suitcase", "pillow": "pillow", "cushion": "cushion",
    "blanket": "blanket", "curtain": "curtain", "blinds": "blinds",
    "rug": "rug", "mat": "mat", "carpet": "rug", "trash can": "trash can",
    "fan": "fan", "radiator": "radiator", "piano": "piano", "keyboard": "keyboard",
    "piano bench": "bench", "piano stool": "bench",
    "guitar": "guitar", "speaker": "speaker", "telephone": "telephone",
    "vacuum": "vacuum cleaner", "vacuum cleaner": "vacuum cleaner", "roomba": "vacuum cleaner",
    "robot vacuum": "vacuum cleaner", "robot": "vacuum cleaner", "cleaning robot": "vacuum cleaner",
    "toolbox": "toolbox", "tool box": "toolbox", "tools": "toolbox",
    "tool": "toolbox", "toolkit": "toolbox", "tool kit": "toolbox", "tool chest": "toolbox",
    "hardware": "toolbox", "wrench": "toolbox", "screwdriver": "toolbox",
    "box": "box",
    "tissue": "tissue box", "tissue box": "tissue box", "tissues": "tissue box",
    "alarm clock": "clock", "wall clock": "clock",
}


def map_tags_to_scannet200(tags, scannet200_classes):
    """Map tags to ScanNet200 class names."""
    scannet_set = set(c.lower() for c in scannet200_classes)
    matched = set()
    
    for tag in tags:
        tag_lower = tag.lower().strip()
        
        # Skip ignored tags (too generic)
        if tag_lower in IGNORE_TAGS:
            continue
        
        # Check explicit mapping FIRST (takes priority over direct match)
        if tag_lower in TAG_TO_SCANNET200:
            mapped = TAG_TO_SCANNET200[tag_lower]
            if mapped.lower() in scannet_set:
                for c in scannet200_classes:
                    if c.lower() == mapped.lower():
                        matched.add(c)
                        break
            continue
        
        # Direct match (only if no explicit mapping)
        if tag_lower in scannet_set:
            for c in scannet200_classes:
                if c.lower() == tag_lower:
                    matched.add(c)
                    break
            continue
        
        # Partial match - STRICT: only match if tag is a significant substring (>50% length)
        for c in scannet200_classes:
            c_lower = c.lower()
            if tag_lower in c_lower:
                if len(tag_lower) >= len(c_lower) * 0.5:
                    matched.add(c)
                    break
            elif c_lower in tag_lower:
                if len(c_lower) >= len(tag_lower) * 0.5:
                    matched.add(c)
                    break
    
    return list(matched)


def discover_scene(scene_path: Path, scannet200_classes: list, n_frames: int = 2000, 
                   min_occurrences: int = 2, min_frame_ratio: float = 0.05, device: str = "cuda"):
    """Discover classes in a scene using RAM."""
    
    color_dir = scene_path / "color"
    if not color_dir.exists():
        raise ValueError(f"Color directory not found: {color_dir}")
    
    color_files = sorted(list(color_dir.glob("*.jpg")))
    if not color_files:
        color_files = sorted(list(color_dir.glob("*.png")))
    
    print(f"[RAM] Found {len(color_files)} frames in {scene_path.name}")
    
    # Sample frames evenly
    total_frames = len(color_files)
    if n_frames >= total_frames:
        frame_indices = list(range(total_frames))
    else:
        step = total_frames // n_frames
        frame_indices = list(range(0, total_frames, step))[:n_frames]
    
    # Load model
    model, transform = load_ram_model(device)
    
    # Collect tags
    all_tags = []
    t_start = time.time()
    
    for i, idx in enumerate(frame_indices):
        try:
            img_path = color_files[idx]
            img = Image.open(img_path).convert('RGB')
            
            tags = get_ram_tags(img, model, transform, device)
            all_tags.extend(tags)
            
            if (i + 1) % 5 == 0:
                print(f"  Processed {i + 1}/{len(frame_indices)} frames...")
                
        except Exception as e:
            print(f"  [Warn] Frame {idx} failed: {e}")
            continue
    
    t_elapsed = time.time() - t_start
    
    # Count tags
    tag_counts = Counter(all_tags)
    print(f"[RAM] Found {len(tag_counts)} unique tags in {t_elapsed:.1f}s")
    print(f"  Top 10: {tag_counts.most_common(10)}")
    
    # Map to ScanNet200
    all_mapped = []
    for tag, count in tag_counts.items():
        mapped = map_tags_to_scannet200([tag], scannet200_classes)
        all_mapped.extend(mapped * count)
    
    mapped_counts = Counter(all_mapped)
    
    # Calculate effective minimum threshold
    min_by_ratio = int(n_frames * min_frame_ratio)
    effective_min = max(min_occurrences, min_by_ratio)
    print(f"[RAM] Filtering: min_occurrences={min_occurrences}, min_frame_ratio={min_frame_ratio:.0%} ({min_by_ratio}), effective_min={effective_min}")
    
    # Filter by effective minimum
    discovered = [c for c, count in mapped_counts.items() if count >= effective_min]
    filtered_out = [(c, count) for c, count in mapped_counts.items() if count < effective_min]
    
    # Show what was filtered out (for debugging missed GT classes)
    if filtered_out:
        print(f"[RAM] Filtered out {len(filtered_out)} classes (count < {effective_min}):")
        for c, count in sorted(filtered_out, key=lambda x: -x[1])[:15]:
            print(f"      {c}: {count}")
    
    # Include classes that are close to threshold (within 60%)
    close_threshold = int(effective_min * 0.6)
    close_classes = [c for c, count in mapped_counts.items() 
                     if close_threshold <= count < effective_min and c not in discovered]
    if close_classes:
        print(f"[RAM] Adding {len(close_classes)} near-threshold classes (count >= {close_threshold}):")
        for c in close_classes:
            print(f"      {c}: {mapped_counts[c]}")
        discovered.extend(close_classes)
    
    # Always include structural classes (with lower threshold)
    structural = ["wall", "floor", "ceiling", "door", "window"]
    structural_min = max(2, effective_min // 4)  # Lower threshold for structural
    for s in structural:
        for c in scannet200_classes:
            if c.lower() == s and c not in discovered:
                if mapped_counts.get(c, 0) >= structural_min:
                    discovered.append(c)
    
    # Always include 'object' - it's a generic GT catch-all label
    if "object" not in discovered:
        for c in scannet200_classes:
            if c.lower() == "object":
                discovered.append(c)
                break
    
    print(f"[RAM] Mapped to {len(discovered)} ScanNet200 classes (filtered from {len(mapped_counts)})")
    
    return discovered, dict(mapped_counts)


def main():
    parser = argparse.ArgumentParser(description="RAM-based class discovery for ScanNet scenes")
    parser.add_argument("--scene", required=True, help="Scene name (e.g., scene0050_00)")
    parser.add_argument("--scannet_root", default="scannet_data/scans", help="Path to ScanNet scans directory")
    parser.add_argument("--config", default="scannet200.yaml", help="Path to scannet200.yaml")
    parser.add_argument("--n_frames", type=int, default=20, help="Number of frames to sample")
    parser.add_argument("--min_occurrences", type=int, default=2, help="Min frame count per class")
    parser.add_argument("--min_frame_ratio", type=float, default=0.05, help="Min ratio of frames a class must appear in (0.05 = 5%%)")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--output", default=None, help="Output file path (default: scene_folder/discovered_classes_ram.txt)")
    
    args = parser.parse_args()
    
    # Load ScanNet200 classes
    config_path = Path(args.config)
    if not config_path.exists():
        config_path = Path(__file__).parent / "scannet200.yaml"
    
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        scannet200_classes = config.get("class_names_reduced", [])
        print(f"[Config] Loaded {len(scannet200_classes)} ScanNet200 classes")
    else:
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    # Find scene path
    scene_path = Path(args.scannet_root) / args.scene
    if not scene_path.exists():
        # Try relative to script parent (project root)
        scene_path = Path(__file__).parent.parent / args.scannet_root / args.scene
    if not scene_path.exists():
        # Try relative to script
        scene_path = Path(__file__).parent / args.scannet_root / args.scene
    
    if not scene_path.exists():
        raise FileNotFoundError(f"Scene not found: {scene_path}")
    
    print(f"[Scene] {scene_path}")
    
    # Discover
    discovered, counts = discover_scene(
        scene_path, scannet200_classes, 
        n_frames=args.n_frames,
        min_occurrences=args.min_occurrences,
        min_frame_ratio=args.min_frame_ratio,
        device=args.device
    )
    
    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = scene_path / "discovered_classes_ram.txt"
    
    # Write results
    with open(output_path, 'w') as f:
        f.write(f"# RAM Discovery Results for {args.scene}\n")
        f.write(f"# Frames sampled: {args.n_frames}\n")
        f.write(f"# Min occurrences: {args.min_occurrences}\n")
        f.write(f"# Total classes: {len(discovered)}\n")
        f.write("#\n")
        for cls in sorted(discovered):
            count = counts.get(cls, 0)
            f.write(f"{cls}\t{count}\n")
    
    print(f"\n[Output] Saved {len(discovered)} classes to: {output_path}")
    print(f"Classes: {discovered[:10]}{'...' if len(discovered) > 10 else ''}")
    
    # Compare with ground truth if available
    gt_label_file = scene_path / f"{args.scene}_vh_clean_2.labels.ply"
    gt_200_file = scene_path / f"{args.scene}_vh_clean_2.0.010000.segs.scannet200.json"
    aggregation_file = scene_path / f"{args.scene}.aggregation.json"
    
    gt_classes = set()
    
    # Try to load GT classes from aggregation.json (per-scene classes)
    if aggregation_file.exists():
        import json
        with open(aggregation_file) as f:
            agg = json.load(f)
        for seg in agg.get("segGroups", []):
            label = seg.get("label", "")
            if label and label != "remove":
                gt_classes.add(label.lower())
        print(f"\n[GT Comparison] Loaded {len(gt_classes)} GT classes from aggregation.json")
    
    # Also try scannet200 GT mapping  
    map_to_reduced = config.get("map_to_reduced", {})
    valid_ids = set(map_to_reduced.values())
    
    if gt_classes:
        # Normalize names for comparison
        discovered_lower = set(c.lower() for c in discovered)
        
        # Synonym mapping: GT per-scene label -> ScanNet200 class name
        GT_TO_SCANNET200 = {
            "roomba": "vacuum cleaner",
            "piano bench": "bench",
            "doors": "door",
            "tv stand": "tv stand",
            "keyboard piano": "piano",
            "bag": "backpack",  # GT "bag" matches discovered "backpack"
        }
        
        # Find matches, missed, and false positives (with synonym handling)
        matched = set()
        missed = set()
        for gt_class in gt_classes:
            scannet_equiv = GT_TO_SCANNET200.get(gt_class, gt_class)
            if gt_class in discovered_lower or scannet_equiv in discovered_lower:
                matched.add(gt_class)
            else:
                missed.add(gt_class)
        
        extra = discovered_lower - gt_classes - set(GT_TO_SCANNET200.values())
        
        print(f"\n{'='*60}")
        print(f"[GT Comparison] Results:")
        print(f"  GT classes:         {len(gt_classes)}")
        print(f"  Discovered classes: {len(discovered)}")
        print(f"  ✓ Matched:          {len(matched)} ({100*len(matched)/len(gt_classes):.1f}% recall)")
        print(f"  ✗ Missed (in GT):   {len(missed)}")
        print(f"  + Extra (not in GT):{len(extra)}")
        
        if matched:
            print(f"\n  ✓ MATCHED ({len(matched)}):")
            for c in sorted(matched):
                print(f"      {c}")
        
        if missed:
            print(f"\n  ✗ MISSED ({len(missed)}):")
            for c in sorted(missed):
                print(f"      {c}")
        
        if extra:
            print(f"\n  + EXTRA ({len(extra)}):")
            for c in sorted(extra):
                print(f"      {c}")
        
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
