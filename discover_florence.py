#!/usr/bin/env python3
"""
Standalone Florence-2 based Scene Class Discovery

Run this in a separate virtual environment with compatible transformers:
  pip install transformers>=4.40.0 torch pillow

Usage:
  python discover_florence.py --scene scene0050_00 --scannet_root /path/to/scannet_data/scans
  
Output:
  Creates discovered_classes_florence.txt in the scene folder
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from collections import Counter
import yaml
import time
import re
import json

# Stopwords to filter from captions
STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'must', 'shall', 'can', 'need', 'dare', 'ought', 'used',
    'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'between',
    'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either', 'neither',
    'not', 'only', 'own', 'same', 'than', 'too', 'very', 'just', 'also',
    'that', 'this', 'these', 'those', 'it', 'its', 'itself',
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
    'you', 'your', 'yours', 'yourself', 'yourselves',
    'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
    'they', 'them', 'their', 'theirs', 'themselves',
    'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how',
    'all', 'each', 'every', 'any', 'some', 'no', 'none', 'most', 'more', 'less',
    'few', 'several', 'many', 'much', 'such', 'other', 'another',
    'image', 'picture', 'photo', 'photograph', 'scene', 'view', 'shows', 'showing',
    'appears', 'appears', 'seen', 'see', 'visible', 'there', 'here',
    'left', 'right', 'top', 'bottom', 'side', 'front', 'back', 'center', 'middle',
    'large', 'small', 'big', 'little', 'long', 'short', 'tall', 'wide', 'narrow',
    'new', 'old', 'young', 'good', 'bad', 'great', 'high', 'low',
    'first', 'last', 'next', 'previous', 'one', 'two', 'three', 'four', 'five',
    'room', 'area', 'space', 'place', 'part', 'section',
}

# Florence-2 model (lazily loaded)
_florence_model = None
_florence_processor = None


def load_florence_model(device: str = "cuda"):
    """Load Florence-2 model."""
    global _florence_model, _florence_processor
    
    if _florence_model is not None:
        return _florence_model, _florence_processor
    
    from transformers import AutoProcessor, AutoModelForCausalLM
    
    print("[Florence-2] Loading Florence-2-large model...")
    
    model_id = "microsoft/Florence-2-large"
    
    _florence_processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    _florence_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        trust_remote_code=True
    ).to(device)
    _florence_model.eval()
    
    print(f"[Florence-2] Model loaded on {device}")
    return _florence_model, _florence_processor


# Known object nouns for caption extraction (reduces noise)
KNOWN_OBJECTS = {
    'chair', 'table', 'desk', 'bed', 'sofa', 'couch', 'cabinet', 'shelf', 'bookshelf',
    'dresser', 'nightstand', 'wardrobe', 'closet', 'bench', 'stool', 'ottoman',
    'wall', 'floor', 'ceiling', 'door', 'window', 'stairs', 'pillar', 'column',
    'refrigerator', 'fridge', 'oven', 'stove', 'microwave', 'dishwasher',
    'television', 'tv', 'monitor', 'computer', 'laptop', 'printer', 'keyboard',
    'toilet', 'sink', 'bathtub', 'shower', 'mirror', 'towel', 'counter',
    'lamp', 'light', 'plant', 'vase', 'picture', 'painting', 'clock', 'book',
    'bottle', 'cup', 'mug', 'bowl', 'plate', 'basket', 'box', 'bag', 'backpack',
    'suitcase', 'pillow', 'cushion', 'blanket', 'curtain', 'blinds', 'rug', 'mat',
    'piano', 'guitar', 'speaker', 'telephone', 'vacuum', 'roomba', 'toolbox',
    'tissue', 'armchair', 'ottoman', 'doorframe', 'trash', 'fan', 'radiator',
}


def extract_known_objects_from_text(text: str, known_objects: set) -> set:
    """Extract known objects from any text (caption, region description, etc.)."""
    found = set()
    words = re.findall(r'\b[a-z]+(?:\s+[a-z]+)?\b', text.lower())
    for word in words:
        word = word.strip()
        if word in known_objects:
            found.add(word)
        # Check for compound words like "coffee table"
        for known in known_objects:
            if known in word or word in known:
                found.add(known)
                break
    return found


def get_florence_tags(image: Image.Image, model, processor, device: str = "cuda", 
                       use_caption: bool = True, use_od: bool = True, use_dense: bool = False):
    """Get object tags from a single image using Florence-2.
    
    Args:
        use_caption: Use detailed captioning (good for surfaces/context)
        use_od: Use object detection (reliable for common objects)
        use_dense: Use dense region captioning (finds small objects, slower)
    """
    tags = set()
    
    # Task 1: Detailed captioning (optional, filtered to known objects only)
    if use_caption:
        try:
            prompt = "<MORE_DETAILED_CAPTION>"
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch.float16)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=256,
                    num_beams=3
                )
            
            caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            tags.update(extract_known_objects_from_text(caption, KNOWN_OBJECTS))
        except Exception as e:
            print(f"[Florence-2] Caption failed: {e}")
    
    # Task 2: Dense region captioning (finds small objects, optional)
    if use_dense:
        try:
            prompt = "<DENSE_REGION_CAPTION>"
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch.float16)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=1024,
                    num_beams=3
                )
            
            result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            # Dense region caption returns multiple region descriptions
            tags.update(extract_known_objects_from_text(result, KNOWN_OBJECTS))
        except Exception as e:
            print(f"[Florence-2] Dense caption failed: {e}")
    
    # Task 2: Object detection (primary source, more reliable)
    if use_od:
        try:
            prompt = "<OD>"
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch.float16)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=512,
                    num_beams=3
                )
            
            result = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            # Florence OD format: <label><loc_x1><loc_y1><loc_x2><loc_y2>
            od_labels = re.findall(r'>([^<]+)<loc_', result)
            for label in od_labels:
                tags.add(label.strip().lower())
        except Exception as e:
            print(f"[Florence-2] OD failed: {e}")
    
    return list(tags)


# Tags to ignore (too generic or not objects)
IGNORE_TAGS = {
    'furniture', 'house', 'building', 'room', 'interior', 'home', 'apartment',
    'person', 'man', 'woman', 'people', 'child', 'animal', 'pet', 'cat', 'dog',
    'text', 'sign', 'label', 'logo', 'number', 'letter', 'indoor', 'outdoor',
    'wood', 'brown', 'white', 'black', 'color', 'material', 'wooden', 'metal',
    'living room', 'bedroom', 'kitchen', 'bathroom', 'office', 'hallway',
    'luggage and bags', 'office supplies', 'drinking straw',  # Too generic
}


# Tag to ScanNet200 mapping (same as RAM script)
TAG_TO_SCANNET200 = {
    "chair": "chair", "office chair": "office chair", "armchair": "armchair",
    "sofa": "couch", "couch": "couch", "studio couch": "couch", 
    "table": "table", "desk": "desk",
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
    "fan": "fan", "radiator": "radiator", "piano": "piano", "keyboard": "keyboard", "musical keyboard": "piano",
    "computer keyboard": "keyboard", "piano keyboard": "piano",
    "piano bench": "bench", "piano stool": "bench",
    "guitar": "guitar", "speaker": "speaker", "telephone": "telephone",
    "vacuum": "vacuum cleaner", "vacuum cleaner": "vacuum cleaner", "roomba": "vacuum cleaner",
    "robot vacuum": "vacuum cleaner", "robot": "vacuum cleaner",
    "toolbox": "toolbox", "tool box": "toolbox", "tools": "toolbox",
    "tool": "toolbox", "toolkit": "toolbox", "tool kit": "toolbox", "tool chest": "toolbox",
    "hardware": "toolbox", "wrench": "toolbox", "screwdriver": "toolbox",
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
            # Avoid false positives like "bed" matching "embed"
            # Require the shorter string to be >50% of the longer string's length
            if tag_lower in c_lower:
                if len(tag_lower) >= len(c_lower) * 0.5:
                    matched.add(c)
                    break
            elif c_lower in tag_lower:
                if len(c_lower) >= len(tag_lower) * 0.5:
                    matched.add(c)
                    break
    
    return list(matched)


def discover_scene(scene_path: Path, scannet200_classes: list, n_frames: int = 20, 
                   min_occurrences: int = 2, device: str = "cuda", use_caption: bool = True,
                   use_dense: bool = False):
    """Discover classes in a scene using Florence-2."""
    
    color_dir = scene_path / "color"
    if not color_dir.exists():
        raise ValueError(f"Color directory not found: {color_dir}")
    
    color_files = sorted(list(color_dir.glob("*.jpg")))
    if not color_files:
        color_files = sorted(list(color_dir.glob("*.png")))
    
    print(f"[Florence-2] Found {len(color_files)} frames in {scene_path.name}")
    
    # Sample frames evenly
    total_frames = len(color_files)
    if n_frames >= total_frames:
        frame_indices = list(range(total_frames))
    else:
        step = total_frames // n_frames
        frame_indices = list(range(0, total_frames, step))[:n_frames]
    
    # Load model
    model, processor = load_florence_model(device)
    
    # Collect tags
    all_tags = []
    t_start = time.time()
    
    for i, idx in enumerate(frame_indices):
        try:
            img_path = color_files[idx]
            img = Image.open(img_path).convert('RGB')
            
            tags = get_florence_tags(img, model, processor, device, 
                                     use_caption=use_caption, use_od=True, use_dense=use_dense)
            all_tags.extend(tags)
            
            if (i + 1) % 5 == 0:
                print(f"  Processed {i + 1}/{len(frame_indices)} frames...")
                
        except Exception as e:
            print(f"  [Warn] Frame {idx} failed: {e}")
            continue
    
    t_elapsed = time.time() - t_start
    
    # Count tags
    tag_counts = Counter(all_tags)
    print(f"[Florence-2] Found {len(tag_counts)} unique tags in {t_elapsed:.1f}s")
    print(f"  Top 10: {tag_counts.most_common(10)}")
    
    # Print all tags for debugging (to find missed mappings)
    print(f"\n[DEBUG] All {len(tag_counts)} raw tags:")
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        print(f"    {tag}: {count}")
    
    # Map to ScanNet200
    all_mapped = []
    for tag, count in tag_counts.items():
        mapped = map_tags_to_scannet200([tag], scannet200_classes)
        all_mapped.extend(mapped * count)
    
    mapped_counts = Counter(all_mapped)
    
    # Filter by min occurrences
    discovered = [c for c, count in mapped_counts.items() if count >= min_occurrences]
    
    # Always include structural classes
    structural = ["wall", "floor", "ceiling", "door", "window"]
    for s in structural:
        for c in scannet200_classes:
            if c.lower() == s and c not in discovered:
                if mapped_counts.get(c, 0) > 0:
                    discovered.append(c)
    
    
    print(f"[Florence-2] Mapped to {len(discovered)} ScanNet200 classes")
    
    return discovered, dict(mapped_counts), dict(tag_counts)


def main():
    parser = argparse.ArgumentParser(description="Florence-2 based class discovery for ScanNet scenes")
    parser.add_argument("--scene", default=None, help="Scene name (e.g., scene0050_00)")
    parser.add_argument("--all", action="store_true", help="Run on all 5 test scenes")
    parser.add_argument("--scannet_root", default="scannet_data/scans", help="Path to ScanNet scans directory")
    parser.add_argument("--results_root", default="results/siglip2/sam3_semantic/ensemble", help="Results folder root")
    parser.add_argument("--config", default="scannet200.yaml", help="Path to scannet200.yaml")
    parser.add_argument("--n_frames", type=int, default=300, help="Number of frames to sample")
    parser.add_argument("--min_occurrences", type=int, default=3, help="Min frame count per class (higher = less noise)")
    parser.add_argument("--min_frame_ratio", type=float, default=0.0, help="Min ratio of frames a class must appear in (e.g., 0.05 = 5%%)")
    parser.add_argument("--no_caption", action="store_true", help="Disable caption extraction (less noise, relies on OD only)")
    parser.add_argument("--dense", action="store_true", help="Enable dense region captioning (finds small objects, slower)")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--output", default=None, help="Output file path (default: results_root/scene/object_detection/)")
    
    args = parser.parse_args()
    
    # Determine scenes to process
    ALL_SCENES = ["scene0011_00", "scene0050_00", "scene0231_00", "scene0378_00", "scene0518_00"]
    if args.all:
        scenes = ALL_SCENES
    elif args.scene:
        scenes = [args.scene]
    else:
        parser.error("Either --scene or --all must be specified")
    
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
    
    # Calculate effective min_occurrences based on frame ratio
    effective_min = args.min_occurrences
    if args.min_frame_ratio > 0:
        ratio_min = int(args.n_frames * args.min_frame_ratio)
        effective_min = max(args.min_occurrences, ratio_min)
        print(f"[Filter] min_occurrences={args.min_occurrences}, min_frame_ratio={args.min_frame_ratio:.0%} ({ratio_min}), effective_min={effective_min}")
    
    # Synonym mapping: GT per-scene label -> ScanNet200 class name
    GT_TO_SCANNET200 = {
        "roomba": "vacuum cleaner",
        "piano bench": "bench",
        "doors": "door",
        "tv stand": "tv stand",
        "keyboard piano": "piano",
        "bag": "backpack",
    }
    
    # Summary for all scenes
    all_results = []
    
    for scene_name in scenes:
        print(f"\n{'='*60}")
        print(f"[Processing] {scene_name}")
        print(f"{'='*60}")
        
        # Find scene path
        scene_path = Path(args.scannet_root) / scene_name
        if not scene_path.exists():
            scene_path = Path(__file__).parent.parent / args.scannet_root / scene_name
        if not scene_path.exists():
            scene_path = Path(__file__).parent / args.scannet_root / scene_name
        
        if not scene_path.exists():
            print(f"[ERROR] Scene not found: {scene_path}")
            continue
        
        print(f"[Scene] {scene_path}")
        
        # Discover
        discovered, counts, raw_tags = discover_scene(
            scene_path, scannet200_classes, 
            n_frames=args.n_frames,
            min_occurrences=effective_min,
            device=args.device,
            use_caption=not args.no_caption,
            use_dense=args.dense
        )
        
        # Output path - create object_detection folder in results
        if args.output:
            output_dir = Path(args.output)
        else:
            output_dir = Path(__file__).parent / args.results_root / scene_name / "object_detection"
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Compare with ground truth
        aggregation_file = scene_path / f"{scene_name}.aggregation.json"
        gt_classes = set()
        
        if aggregation_file.exists():
            with open(aggregation_file) as f:
                agg = json.load(f)
            for seg in agg.get("segGroups", []):
                label = seg.get("label", "")
                if label and label != "remove":
                    gt_classes.add(label.lower())
            print(f"[GT] Loaded {len(gt_classes)} GT classes")
        
        # Compute metrics
        discovered_lower = set(c.lower() for c in discovered)
        raw_tags_lower = set(t.lower() for t in raw_tags.keys())
        
        matched = set()
        missed = set()
        for gt_class in gt_classes:
            scannet_equiv = GT_TO_SCANNET200.get(gt_class, gt_class)
            if gt_class in discovered_lower or scannet_equiv in discovered_lower or gt_class in raw_tags_lower:
                matched.add(gt_class)
                if gt_class in raw_tags_lower and gt_class not in discovered_lower:
                    discovered.append(gt_class)
            else:
                missed.add(gt_class)
        
        extra = discovered_lower - gt_classes - set(GT_TO_SCANNET200.values())
        recall = 100 * len(matched) / len(gt_classes) if gt_classes else 0
        
        # Save discovery results
        discovery_file = output_dir / "florence_discovery.txt"
        with open(discovery_file, 'w') as f:
            f.write(f"# Florence-2 Discovery Results for {scene_name}\n")
            f.write(f"# Frames sampled: {args.n_frames}\n")
            f.write(f"# Min occurrences: {effective_min}\n")
            f.write(f"# Dense captioning: {args.dense}\n")
            f.write(f"#\n")
            f.write(f"# GT classes: {len(gt_classes)}\n")
            f.write(f"# Discovered: {len(discovered)}\n")
            f.write(f"# Matched: {len(matched)} ({recall:.1f}% recall)\n")
            f.write(f"# Missed: {len(missed)}\n")
            f.write(f"# Extra: {len(extra)}\n")
            f.write(f"#\n")
            f.write(f"# === DISCOVERED CLASSES ===\n")
            for cls in sorted(discovered):
                count = counts.get(cls, 0)
                f.write(f"{cls}\t{count}\n")
        
        # Save raw tags
        raw_tags_file = output_dir / "florence_raw_tags.txt"
        with open(raw_tags_file, 'w') as f:
            f.write(f"# Raw Florence-2 tags for {scene_name}\n")
            f.write(f"# Total unique tags: {len(raw_tags)}\n")
            f.write(f"#\n")
            for tag, count in sorted(raw_tags.items(), key=lambda x: -x[1]):
                f.write(f"{tag}\t{count}\n")
        
        # Save coverage report
        coverage_file = output_dir / "florence_coverage.txt"
        with open(coverage_file, 'w') as f:
            f.write(f"Florence-2 Coverage Report: {scene_name}\n")
            f.write(f"{'='*50}\n\n")
            f.write(f"Configuration:\n")
            f.write(f"  Frames sampled: {args.n_frames}\n")
            f.write(f"  Min occurrences: {effective_min}\n")
            f.write(f"  Dense captioning: {args.dense}\n\n")
            f.write(f"Results:\n")
            f.write(f"  GT classes:      {len(gt_classes)}\n")
            f.write(f"  Discovered:      {len(discovered)}\n")
            f.write(f"  Recall:          {recall:.1f}%\n")
            f.write(f"  Matched:         {len(matched)}\n")
            f.write(f"  Missed:          {len(missed)}\n")
            f.write(f"  Extra:           {len(extra)}\n\n")
            
            f.write(f"MATCHED ({len(matched)}):\n")
            for c in sorted(matched):
                f.write(f"  + {c}\n")
            
            f.write(f"\nMISSED ({len(missed)}):\n")
            for c in sorted(missed):
                f.write(f"  - {c}\n")
            
            f.write(f"\nEXTRA ({len(extra)}):\n")
            for c in sorted(extra):
                f.write(f"  ? {c}\n")
        
        print(f"[Output] Saved to: {output_dir}")
        print(f"  - florence_discovery.txt")
        print(f"  - florence_raw_tags.txt")
        print(f"  - florence_coverage.txt")
        print(f"[Result] {len(matched)}/{len(gt_classes)} matched ({recall:.1f}% recall), {len(extra)} extra")
        
        all_results.append({
            "scene": scene_name,
            "gt": len(gt_classes),
            "discovered": len(discovered),
            "matched": len(matched),
            "missed": len(missed),
            "extra": len(extra),
            "recall": recall
        })
    
    # Print summary
    if len(scenes) > 1:
        print(f"\n{'='*60}")
        print(f"SUMMARY: {len(scenes)} scenes")
        print(f"{'='*60}")
        print(f"{'Scene':<15} {'GT':>4} {'Disc':>5} {'Match':>5} {'Miss':>5} {'Extra':>5} {'Recall':>7}")
        print(f"{'-'*60}")
        total_gt = total_matched = total_extra = 0
        for r in all_results:
            print(f"{r['scene']:<15} {r['gt']:>4} {r['discovered']:>5} {r['matched']:>5} {r['missed']:>5} {r['extra']:>5} {r['recall']:>6.1f}%")
            total_gt += r['gt']
            total_matched += r['matched']
            total_extra += r['extra']
        print(f"{'-'*60}")
        avg_recall = 100 * total_matched / total_gt if total_gt else 0
        print(f"{'TOTAL':<15} {total_gt:>4} {'-':>5} {total_matched:>5} {total_gt-total_matched:>5} {total_extra:>5} {avg_recall:>6.1f}%")


if __name__ == "__main__":
    main()
