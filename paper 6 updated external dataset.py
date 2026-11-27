import os

os.system("pip install -q transformers timm pytesseract scikit-learn matplotlib pandas openpyxl")
os.system("apt-get -qq install -y tesseract-ocr > /dev/null 2>&1")

import re
import copy
import json
import time
import random
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib.pyplot as plt
import pytesseract

from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    RobertaModel,
    CLIPProcessor,
    CLIPModel
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
    balanced_accuracy_score,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_fscore_support
)
from sklearn.preprocessing import StandardScaler, label_binarize

DATA_ROOT = "/kaggle/input/datasets/manancuiet/external-dataset/External Dataset"

DEFAULT_CLASS_NAMES = ["happy", "sad", "neutral", "surprise", "angry"]
CLASS_NAMES = list(DEFAULT_CLASS_NAMES)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
PANELS_PER_SEQUENCE = 3
SEQUENCES_PER_CLASS = 350

CLASS_ALIASES = {
    "happy": ["happy", "happiness", "happily", "joy", "joyful", "joyous"],
    "sad": ["sad", "sadness", "sadly", "sorrow"],
    "neutral": ["neutral", "neutrality"],
    "surprise": ["surprise", "surprised", "surprising", "surprises"],
    "angry": ["angry", "anger", "angrily"],
}

MANUAL_FOLDER_TO_CLASS = {}

LABEL_TOKEN_INDEX = None
LABEL_ID_TO_NAME = {}

SEQUENCE_MODE = "group"
PANEL_LAYOUT = "auto"

SWIN_NAME = "microsoft/swin-base-patch4-window7-224"
CLIP_NAME = "openai/clip-vit-large-patch14"
ROBERTA_NAME = "roberta-base"

EPOCH_CHECKPOINTS = [25, 50, 75, 100]
TOTAL_EPOCHS = max(EPOCH_CHECKPOINTS)
DETAIL_EPOCH = 75

SEEDS = [42, 43, 44, 45, 46]

BATCH_SIZE = 32
LR = 5e-4
WEIGHT_DECAY = 5e-2
GRU_HIDDEN = 128
PROJ_DIM = 256
DROPOUT = 0.30
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.10
FEATURE_NOISE_STD = 0.10
MODALITY_DROP_P = 0.10
USE_COSINE_SCHEDULE = True
MIN_LR = 1e-5
EMA_DECAY = 0.99

TRAIN_PCT = 70
VAL_PCT = 15
USE_GROUP_SPLIT = True
DUPLICATE_THRESHOLD = 0.10

MASK_EMOTION_WORDS = True

SEED = SEEDS[0]
RUN_ABLATION = False
RUN_SANITY_CHECKS = True
USE_FEATURE_CACHE = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "/kaggle/working/results_external"
os.makedirs(OUTPUT_DIR, exist_ok=True)
FEATURE_CACHE = os.path.join(OUTPUT_DIR, "sequence_features_external_large.pt")

INTERVENTION_CONDITIONS = [
    "Original",
    "Facial Intervention",
    "Textual Intervention",
    "Background Intervention",
    "Joint Contextual Intervention"
]

FUSION_NAMES_FULL = [
    "Facial",
    "Textual",
    "Background",
    "Facial-Textual Moderator",
    "Facial-Background Moderator"
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif", ".tif", ".tiff", ".gif")
TABLE_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".xls", ".json", ".txt")

CLASS_KEYWORDS = {
    "happy": r"happy|happiness|happily",
    "sad": r"sad|sadness|sadly",
    "neutral": r"neutral",
    "surprise": r"surprise|surprised|surprising",
    "angry": r"angry|anger|angrily",
}
OWN_KEYWORD_REGEX = {
    name: re.compile(rf"\b({pattern})\b", re.IGNORECASE) for name, pattern in CLASS_KEYWORDS.items()
}
ANY_KEYWORD_REGEX = re.compile(
    r"\b(" + "|".join(CLASS_KEYWORDS.values()) + r")\b", re.IGNORECASE
)

METRIC_NAMES = [
    "Accuracy", "Macro Precision", "Macro Recall", "Macro F1-score",
    "Weighted Precision", "Weighted Recall", "Weighted F1-score",
    "Balanced Accuracy", "MCC", "ROC-AUC Macro"
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)
print("Device:", DEVICE)


def natural_key(path):
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", path)]


def get_all_images(folder):
    image_paths = []
    for current_root, _, files in os.walk(folder):
        for file_name in files:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                image_paths.append(os.path.join(current_root, file_name))
    return sorted(image_paths, key=natural_key)


SPLIT_DIR_NAMES = {
    "train", "training", "test", "testing", "val", "valid", "validation",
    "images", "image", "imgs", "img", "data", "dataset", "all", "raw"
}


def print_tree(root, max_depth=4, max_lines=80):
    print("Directory tree under:", root)
    if not os.path.isdir(root):
        print("  (path does not exist)")
        return
    root_depth = root.rstrip("/").count("/")
    printed = 0
    for current_root, dirs, files in os.walk(root):
        depth = current_root.rstrip("/").count("/") - root_depth
        if depth > max_depth:
            dirs[:] = []
            continue
        dirs.sort()
        image_files = [f for f in files if f.lower().endswith(IMAGE_EXTENSIONS)]
        other_files = [f for f in files if not f.lower().endswith(IMAGE_EXTENSIONS)]
        line = "  " * depth + os.path.basename(current_root) + f"/  ({len(image_files)} images directly inside"
        if image_files:
            line += f", e.g. {image_files[0]}"
        if other_files:
            line += f", other files: {', '.join(other_files[:3])}"
        print(line + ")")
        printed += 1
        if printed >= max_lines:
            print("  ...")
            break


def match_classes(name):
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(name))
    tokens = re.findall(r"[a-z]+", text.lower())
    compact = "".join(tokens)
    hits = set()
    for class_name, aliases in CLASS_ALIASES.items():
        for alias in aliases:
            for token in tokens:
                if token == alias or (len(alias) >= 5 and token.startswith(alias)):
                    hits.add(class_name)
            if len(alias) >= 6 and alias in compact:
                hits.add(class_name)
            elif len(alias) >= 4 and (compact.startswith(alias) or compact.endswith(alias)):
                hits.add(class_name)
    return hits


def classify_path(relative_path):
    parts = relative_path.replace("\\", "/").split("/")
    stem = os.path.splitext(parts[-1])[0]
    ordered = list(reversed(parts[:-1])) + [stem]
    for part in ordered:
        hits = match_classes(part)
        if len(hits) == 1:
            return next(iter(hits))
    return None


def alias_group(images, base):
    found = {}
    for path in images:
        class_name = classify_path(os.path.relpath(path, base))
        if class_name is not None:
            found.setdefault(class_name, []).append(path)
    return {k: v for k, v in found.items() if len(v) >= 5}


def manual_group(images, base):
    if not MANUAL_FOLDER_TO_CLASS:
        return {}
    mapping = {str(k).lower().strip(): v for k, v in MANUAL_FOLDER_TO_CLASS.items()}
    groups = {}
    for path in images:
        parts = os.path.relpath(path, base).replace("\\", "/").split("/")[:-1]
        stem = os.path.splitext(os.path.basename(path))[0].lower()
        matched = False
        for part in reversed(parts):
            key = part.lower().strip()
            if key in mapping:
                groups.setdefault(mapping[key], []).append(path)
                matched = True
                break
        if not matched:
            for key, value in mapping.items():
                if stem.startswith(key) or stem.endswith(key):
                    groups.setdefault(value, []).append(path)
                    break
    return {k: v for k, v in groups.items() if len(v) >= 5}


def folder_group(images, base, level, from_end=False):
    groups = {}
    for path in images:
        parts = [
            p for p in os.path.relpath(path, base).replace("\\", "/").split("/")[:-1]
            if p.lower() not in SPLIT_DIR_NAMES
        ]
        if len(parts) > level:
            key = parts[-(level + 1)] if from_end else parts[level]
            groups.setdefault(key.lower().strip(), []).append(path)
    return {k: v for k, v in groups.items() if len(v) >= 5}


def prefix_group(images):
    groups = {}
    for path in images:
        stem = os.path.splitext(os.path.basename(path))[0]
        match = re.match(r"[A-Za-z]+", stem)
        if match:
            groups.setdefault(match.group(0).lower(), []).append(path)
    return {k: v for k, v in groups.items() if len(v) >= 5}


def suffix_group(images):
    groups = {}
    for path in images:
        stem = os.path.splitext(os.path.basename(path))[0]
        match = re.search(r"[A-Za-z]+$", stem)
        if match:
            groups.setdefault(match.group(0).lower(), []).append(path)
    return {k: v for k, v in groups.items() if len(v) >= 5}


def file_tokens(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return [t for t in re.split(r"[_\-\s.]+", stem) if t != ""]


def group_by_token_position(images, position):
    groups = {}
    for path in images:
        tokens = file_tokens(path)
        if len(tokens) > position:
            groups.setdefault(tokens[position].lower(), []).append(path)
    return {k: v for k, v in groups.items() if len(v) >= 5}


def token_position_group(images):
    if not images:
        return None, None
    lengths = {}
    for path in images:
        n = len(file_tokens(path))
        lengths[n] = lengths.get(n, 0) + 1
    common_length = max(lengths.items(), key=lambda kv: kv[1])[0]
    if common_length < 2:
        return None, None
    print("\nFile-name token analysis (most common token count =", common_length, ")")
    best_position, best_score, best_groups = None, None, None
    for position in range(common_length):
        groups = group_by_token_position(images, position)
        sizes = sorted(((k, len(v)) for k, v in groups.items()), key=lambda kv: natural_key(kv[0]))
        preview = ", ".join(f"{k}:{n}" for k, n in sizes[:12])
        print(f"  token {position}: {len(groups)} distinct values -> {preview}")
        if 3 <= len(groups) <= 20:
            score = abs(len(groups) - NUM_CLASSES)
            if best_score is None or score < best_score:
                best_position, best_score, best_groups = position, score, groups
    if best_groups is None:
        return None, None
    return best_groups, f"file-name token {best_position} used as class id"


def read_json_table(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        content = json.load(handle)
    if isinstance(content, dict):
        values = list(content.values())
        if values and all(isinstance(v, (str, int, float)) for v in values):
            return pd.DataFrame({"file": list(content.keys()), "label": values})
        for value in content.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return pd.json_normalize(value)
        return pd.json_normalize(content)
    if isinstance(content, list) and content and isinstance(content[0], dict):
        return pd.json_normalize(content)
    raise ValueError("Unsupported json layout")


def read_text_table(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = [p for p in re.split(r"[,\t;]|\s+", line) if p]
            if len(parts) >= 2:
                rows.append({"file": parts[0], "label": parts[-1]})
    return pd.DataFrame(rows)


def read_table(path):
    lowered = path.lower()
    if lowered.endswith(".csv"):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.read_csv(path, encoding="latin-1", engine="python", on_bad_lines="skip")
    if lowered.endswith(".tsv"):
        return pd.read_csv(path, sep="\t")
    if lowered.endswith(".json"):
        return read_json_table(path)
    if lowered.endswith(".txt"):
        return read_text_table(path)
    return pd.read_excel(path)


def csv_group(images, base):
    by_name = {}
    for path in images:
        file_name = os.path.basename(path).lower()
        by_name.setdefault(file_name, path)
        by_name.setdefault(os.path.splitext(file_name)[0], path)

    table_files = []
    for current_root, _, files in os.walk(base):
        for file_name in files:
            if file_name.lower().endswith(TABLE_EXTENSIONS):
                table_files.append(os.path.join(current_root, file_name))

    for table_path in table_files[:30]:
        try:
            table = read_table(table_path)
        except Exception:
            continue
        if len(table) < 20:
            continue
        for file_col in table.columns:
            try:
                names = table[file_col].astype(str).map(
                    lambda v: os.path.basename(v.replace("\\", "/")).lower()
                )
            except Exception:
                continue
            stems = names.map(lambda v: os.path.splitext(v)[0])
            hit = names.isin(by_name) | stems.isin(by_name)
            if hit.mean() < 0.5:
                continue

            onehot_cols = [c for c in table.columns if c != file_col and len(match_classes(c)) == 1]
            if len(onehot_cols) >= 3:
                groups = {}
                numeric = table[onehot_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
                best = numeric.values.argmax(axis=1)
                has_any = numeric.values.max(axis=1) > 0
                for name, stem, col_idx, valid in zip(names, stems, best, has_any):
                    if not valid:
                        continue
                    path = by_name.get(name) or by_name.get(stem)
                    if path is None:
                        continue
                    label = next(iter(match_classes(onehot_cols[col_idx])))
                    groups.setdefault(label, []).append(path)
                groups = {k: v for k, v in groups.items() if len(v) >= 5}
                if len(groups) >= 3:
                    return groups

            for label_col in table.columns:
                if label_col == file_col:
                    continue
                try:
                    unique_count = table[label_col].nunique()
                except Exception:
                    continue
                if not 3 <= unique_count <= 20:
                    continue
                groups = {}
                for name, stem, label_value in zip(names, stems, table[label_col].astype(str)):
                    path = by_name.get(name) or by_name.get(stem)
                    if path is None:
                        continue
                    hits = match_classes(label_value)
                    label = next(iter(hits)) if len(hits) == 1 else label_value.lower().strip()
                    groups.setdefault(label, []).append(path)
                groups = {k: v for k, v in groups.items() if len(v) >= 5}
                if len(groups) >= 3:
                    return groups
    return {}


def candidate_roots(root):
    candidates = []
    if os.path.isdir(root):
        candidates.append(root)
    base = "/kaggle/input"
    if os.path.isdir(base):
        base_depth = base.count("/")
        for current_root, dirs, _ in os.walk(base):
            depth = current_root.count("/") - base_depth
            if depth >= 6:
                dirs[:] = []
            if "external" in os.path.basename(current_root).lower() and current_root not in candidates:
                candidates.append(current_root)
        candidates.append(base)
    return candidates


def extract_archives():
    import zipfile
    extracted = []
    base = "/kaggle/input"
    target_base = "/kaggle/working/external_unzipped"
    if not os.path.isdir(base):
        return extracted
    for current_root, _, files in os.walk(base):
        for file_name in files:
            if file_name.lower().endswith(".zip"):
                target = os.path.join(target_base, os.path.splitext(file_name)[0])
                try:
                    with zipfile.ZipFile(os.path.join(current_root, file_name)) as archive:
                        archive.extractall(target)
                    extracted.append(target)
                except Exception as error:
                    print("Could not extract", file_name, ":", error)
    return extracted


def resolve_groups(base, images):
    if LABEL_TOKEN_INDEX is not None:
        groups = group_by_token_position(images, LABEL_TOKEN_INDEX)
        if len(groups) >= 2:
            return groups, f"file-name token {LABEL_TOKEN_INDEX} used as class id (manual)"
    groups = manual_group(images, base)
    if len(groups) >= 3:
        return groups, "MANUAL_FOLDER_TO_CLASS mapping"
    groups = alias_group(images, base)
    if len(groups) >= 3:
        return groups, "emotion words found in folder or file names"
    for level in range(8):
        groups = folder_group(images, base, level)
        if 3 <= len(groups) <= 20:
            return groups, f"one class per folder at folder depth {level + 1} (folder names used as class names)"
    for level in range(3):
        groups = folder_group(images, base, level, from_end=True)
        if 3 <= len(groups) <= 20:
            return groups, f"one class per folder at {level + 1} level(s) above the image files (folder names used as class names)"
    groups = csv_group(images, base)
    if 3 <= len(groups) <= 20:
        return groups, "labels read from a table or annotation file (csv/tsv/xlsx/json/txt)"
    groups = prefix_group(images)
    if 3 <= len(groups) <= 20:
        return groups, "alphabetic file-name prefix used as class name"
    groups = suffix_group(images)
    if 3 <= len(groups) <= 20:
        return groups, "alphabetic file-name suffix used as class name"
    groups, method = token_position_group(images)
    if groups is not None:
        return groups, method
    return None, None


def report_environment(root):
    print("\n===== Environment diagnostics =====")
    base = "/kaggle/input"
    if not os.path.isdir(base):
        print(base, "does not exist")
        return
    print("Top-level contents of", base, ":", sorted(os.listdir(base)))
    counts = {}
    table_paths = []
    folder_counts = {}
    for current_root, _, files in os.walk(base):
        for file_name in files:
            extension = os.path.splitext(file_name)[1].lower() or "(none)"
            counts[extension] = counts.get(extension, 0) + 1
            if file_name.lower().endswith(TABLE_EXTENSIONS):
                table_paths.append(os.path.join(current_root, file_name))
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                folder_counts[current_root] = folder_counts.get(current_root, 0) + 1
    ranked = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:15])
    print("File counts by extension under", base, ":", ranked)
    print("DATA_ROOT exists:", os.path.isdir(root))
    print("Number of folders directly containing images:", len(folder_counts))
    for folder, count in sorted(folder_counts.items())[:25]:
        print("  ", folder, ":", count)
    print_tree(base, max_depth=6, max_lines=60)

    sample_images = get_all_images(root if os.path.isdir(root) else base)
    print("\nSample image paths (relative):")
    for path in sample_images[:: max(1, len(sample_images) // 12)][:12]:
        print("  ", os.path.relpath(path, root if os.path.isdir(root) else base))

    print("\nTable / annotation files found:", len(table_paths))
    for table_path in table_paths[:5]:
        print("  ", table_path)
        try:
            table = read_table(table_path)
            print("     columns:", list(table.columns)[:10], "| rows:", len(table))
            print(table.head(3).to_string()[:600])
        except Exception as error:
            print("     could not read:", error)


def discover_class_images(root):
    max_seen = 0
    for stage in range(2):
        candidates = candidate_roots(root) if stage == 0 else extract_archives()
        for candidate in candidates:
            images = get_all_images(candidate)
            max_seen = max(max_seen, len(images))
            if not images:
                continue
            groups, method = resolve_groups(candidate, images)
            if groups is not None:
                assigned = sum(len(v) for v in groups.values())
                return candidate, groups, len(images) - assigned, method

    report_environment(root)
    if max_seen == 0:
        raise ValueError(
            "No image files were found. Either the external dataset is not attached to this notebook "
            "(use Add Data), DATA_ROOT is wrong, or the dataset is not stored as image files."
        )
    raise ValueError(
        f"{max_seen} image files were found but class labels could not be inferred. "
        "Copy the diagnostics printed above (folders containing images, sample paths, table heads)."
    )


FOUND_ROOT, raw_groups, UNCLASSIFIED_COUNT, DISCOVERY_METHOD = discover_class_images(DATA_ROOT)

found_groups = {}
for raw_name, raw_paths in raw_groups.items():
    mapped_name = LABEL_ID_TO_NAME.get(raw_name, raw_name)
    found_groups.setdefault(mapped_name, []).extend(raw_paths)

CLASS_NAMES = (
    [c for c in DEFAULT_CLASS_NAMES if c in found_groups]
    + sorted((c for c in found_groups if c not in DEFAULT_CLASS_NAMES), key=natural_key)
)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
class_images = {c: sorted(set(found_groups[c]), key=natural_key) for c in CLASS_NAMES}

print("Using data root:", FOUND_ROOT)
print("Labelling method:", DISCOVERY_METHOD)
print("Images not assigned to any class:", UNCLASSIFIED_COUNT)
print("Classes used:", CLASS_NAMES)
missing_classes = [c for c in DEFAULT_CLASS_NAMES if c not in CLASS_NAMES]
if missing_classes:
    print("WARNING: these expected classes were not found in the external dataset:", missing_classes)
for class_name in CLASS_NAMES:
    print(
        f"  {class_name:12s} -> {len(class_images[class_name])} image files "
        f"(e.g. {os.path.relpath(class_images[class_name][0], FOUND_ROOT)})"
    )


def decide_sequence_mode(images_by_class):
    if SEQUENCE_MODE in ("strip", "group"):
        return SEQUENCE_MODE
    needed = SEQUENCES_PER_CLASS * PANELS_PER_SEQUENCE
    if min(len(v) for v in images_by_class.values()) >= needed:
        return "group"
    return "strip"


def decide_panel_layout(images_by_class):
    if PANEL_LAYOUT in ("horizontal", "vertical"):
        return PANEL_LAYOUT, None
    ratios = []
    for class_name in CLASS_NAMES:
        for path in images_by_class[class_name][:30]:
            with Image.open(path) as opened:
                ratios.append(opened.size[0] / opened.size[1])
    median_ratio = float(np.median(ratios))
    if median_ratio >= 1.3:
        return "horizontal", median_ratio
    if median_ratio <= 0.77:
        return "vertical", median_ratio
    print(
        f"WARNING: median width/height ratio is {median_ratio:.2f}; the layout is ambiguous. "
        "Check panel_split_preview.png and set PANEL_LAYOUT manually if the crops look wrong."
    )
    return "horizontal", median_ratio


def split_into_panels(image, n_panels, layout):
    width, height = image.size
    panels = []
    for i in range(n_panels):
        if layout == "horizontal":
            box = (round(i * width / n_panels), 0, round((i + 1) * width / n_panels), height)
        else:
            box = (0, round(i * height / n_panels), width, round((i + 1) * height / n_panels))
        panels.append(image.crop(box))
    return panels


SEQ_MODE = decide_sequence_mode(class_images)
PANEL_LAYOUT_USED, median_aspect = (None, None)
if SEQ_MODE == "strip":
    PANEL_LAYOUT_USED, median_aspect = decide_panel_layout(class_images)

print(f"\nSequence mode: {SEQ_MODE}")
if SEQ_MODE == "strip":
    ratio_text = "" if median_aspect is None else f" (median width/height = {median_aspect:.2f})"
    print(f"  Each image file = 1 sequence, cut into {PANELS_PER_SEQUENCE} {PANEL_LAYOUT_USED} panels{ratio_text}")
else:
    print(f"  Every {PANELS_PER_SEQUENCE} related image files from the same folder = 1 sequence")


def load_panels(paths):
    if SEQ_MODE == "group":
        panels = []
        for path in paths:
            with Image.open(path) as opened:
                panels.append(opened.convert("RGB"))
        return panels
    with Image.open(paths[0]) as opened:
        image = opened.convert("RGB")
    return split_into_panels(image, PANELS_PER_SEQUENCE, PANEL_LAYOUT_USED)


def group_candidates(images):
    by_key = {}
    for path in images:
        tokens = file_tokens(path)
        if len(tokens) >= 2:
            key = (os.path.dirname(path), "_".join(tokens[:-1]))
            by_key.setdefault(key, []).append(path)
    complete = [
        sorted(v, key=natural_key) for v in by_key.values() if len(v) == PANELS_PER_SEQUENCE
    ]
    chunk_total = len(images) // PANELS_PER_SEQUENCE
    if chunk_total > 0 and len(complete) >= 0.5 * chunk_total:
        return sorted(complete, key=lambda p: natural_key(p[0]))

    folders = {}
    for path in images:
        folders.setdefault(os.path.dirname(path), []).append(path)
    candidates = []
    for folder in sorted(folders, key=natural_key):
        files = sorted(folders[folder], key=natural_key)
        for start in range(0, len(files) - PANELS_PER_SEQUENCE + 1, PANELS_PER_SEQUENCE):
            candidates.append(files[start:start + PANELS_PER_SEQUENCE])
    return candidates


def build_sequence_dataset(images_by_class):
    samples = []
    rows = []
    sampler = random.Random(SEED)

    for class_name in CLASS_NAMES:
        images = images_by_class[class_name]
        label = CLASS_TO_INDEX[class_name]

        if SEQ_MODE == "strip":
            candidates = [[path] for path in images]
        else:
            candidates = group_candidates(images)

        if len(candidates) < SEQUENCES_PER_CLASS:
            print(
                "WARNING:", class_name, "has only", len(candidates),
                "sequences available, expected", SEQUENCES_PER_CLASS, "."
            )
            chosen = candidates
        elif len(candidates) > SEQUENCES_PER_CLASS:
            print(
                "NOTE:", class_name, "has", len(candidates), "candidate sequences; randomly sampling",
                SEQUENCES_PER_CLASS, "with seed", SEED, "."
            )
            positions = sorted(sampler.sample(range(len(candidates)), SEQUENCES_PER_CLASS))
            chosen = [candidates[p] for p in positions]
        else:
            chosen = candidates

        for paths in chosen:
            samples.append((paths, label))

        rows.append({
            "Class": class_name,
            "Image Files": len(images),
            "Sequences": len(chosen),
            "Panels": len(chosen) * PANELS_PER_SEQUENCE
        })

    return samples, pd.DataFrame(rows)


samples, distribution_df = build_sequence_dataset(class_images)

if len(samples) == 0:
    raise ValueError("No comic panel sequences found.")

print(distribution_df.to_string(index=False))
print("Total sequences:", len(samples), "| Total panels:", len(samples) * PANELS_PER_SEQUENCE)

distribution_df.to_excel(os.path.join(OUTPUT_DIR, "dataset_distribution.xlsx"), index=False)

plt.figure(figsize=(8, 5))
bars = plt.bar(distribution_df["Class"], distribution_df["Sequences"])
for bar_item, value in zip(bars, distribution_df["Sequences"]):
    plt.text(
        bar_item.get_x() + bar_item.get_width() / 2,
        bar_item.get_height(),
        str(value),
        ha="center",
        va="bottom"
    )
plt.xlabel("Emotion Class")
plt.ylabel("Number of Comic Panel Sequences")
plt.title("Dataset Distribution")
plt.ylim(0, max(distribution_df["Sequences"]) * 1.12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dataset_distribution_bar.png"), dpi=300)
plt.show()


def save_panel_preview(sample_list):
    fig, axes = plt.subplots(
        NUM_CLASSES, PANELS_PER_SEQUENCE, figsize=(3.2 * PANELS_PER_SEQUENCE, 2.6 * NUM_CLASSES)
    )
    for row, class_name in enumerate(CLASS_NAMES):
        label = CLASS_TO_INDEX[class_name]
        paths = next(p for p, l in sample_list if l == label)
        panels = load_panels(paths)
        for col, panel in enumerate(panels):
            axis = axes[row][col]
            axis.imshow(panel)
            axis.axis("off")
            if col == 0:
                axis.set_title(class_name, loc="left", fontsize=11)
    plt.suptitle("First sequence of each class as seen by the model")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "panel_split_preview.png"), dpi=150)
    plt.show()


save_panel_preview(samples)

print("\nLoading pretrained models...")

swin_processor = AutoImageProcessor.from_pretrained(SWIN_NAME)
swin_model = AutoModel.from_pretrained(SWIN_NAME).to(DEVICE).eval()

roberta_tokenizer = AutoTokenizer.from_pretrained(ROBERTA_NAME)
roberta_model = RobertaModel.from_pretrained(ROBERTA_NAME).to(DEVICE).eval()

clip_processor = CLIPProcessor.from_pretrained(CLIP_NAME)
clip_model = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()

print("Tesseract version:", pytesseract.get_tesseract_version())


def clean_ocr_text(text):
    return " ".join(text.split())


def extract_text_from_image(image):
    return clean_ocr_text(pytesseract.image_to_string(image))


def dhash_bits(image, size=16):
    gray = image.convert("L").resize((size + 1, size), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten().astype(np.uint8)


@torch.no_grad()
def extract_visual_features(panels):
    swin_inputs = swin_processor(images=panels, return_tensors="pt").to(DEVICE)
    facial = swin_model(**swin_inputs).last_hidden_state.mean(dim=1).cpu()

    clip_inputs = clip_processor(images=panels, return_tensors="pt")
    pixel_values = clip_inputs["pixel_values"].to(DEVICE)
    vision_outputs = clip_model.vision_model(pixel_values=pixel_values)
    background = clip_model.visual_projection(vision_outputs.pooler_output).cpu()
    return facial, background


@torch.no_grad()
def extract_textual_features(texts_per_sequence, batch_size=64):
    flat = [(t if t != "" else "no text") for seq in texts_per_sequence for t in seq]
    outputs = []
    for start in range(0, len(flat), batch_size):
        encoded = roberta_tokenizer(
            flat[start:start + batch_size],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        ).to(DEVICE)
        cls = roberta_model(**encoded).last_hidden_state[:, 0, :].cpu()
        outputs.append(cls)
    stacked = torch.cat(outputs, dim=0)
    return stacked.view(len(texts_per_sequence), PANELS_PER_SEQUENCE, -1)


def extract_visual_and_ocr(sample_list):
    facial_all, background_all, texts_all, hashes_all, labels_all = [], [], [], [], []

    for image_paths, label in tqdm(sample_list):
        panels = load_panels(image_paths)

        facial, background = extract_visual_features(panels)
        texts = [extract_text_from_image(panel) for panel in panels]
        hashes = np.stack([dhash_bits(panel) for panel in panels])

        facial_all.append(facial)
        background_all.append(background)
        texts_all.append(texts)
        hashes_all.append(torch.from_numpy(hashes))
        labels_all.append(label)

    return {
        "facial": torch.stack(facial_all),
        "background": torch.stack(background_all),
        "texts": texts_all,
        "hashes": torch.stack(hashes_all),
        "labels": torch.tensor(labels_all, dtype=torch.long)
    }


def compute_signature(sample_list):
    digest = hashlib.md5()
    digest.update(f"{SEQ_MODE}|{PANEL_LAYOUT_USED}|{PANELS_PER_SEQUENCE}|{SWIN_NAME}|{CLIP_NAME}".encode())
    for paths, label in sample_list:
        digest.update(("|".join(paths) + f"#{label}").encode())
    return digest.hexdigest()


SIGNATURE = compute_signature(samples)

cache = None
if USE_FEATURE_CACHE and os.path.exists(FEATURE_CACHE):
    try:
        cache = torch.load(FEATURE_CACHE, weights_only=False)
    except Exception as error:
        print("Could not read feature cache:", error)
        cache = None
    if cache is not None and cache.get("signature") != SIGNATURE:
        print("Feature cache was built for a different sequence set; recomputing.")
        cache = None

if cache is None:
    print("\nExtracting panel-level features (Swin, CLIP, OCR) for", len(samples), "sequences...")
    cache = extract_visual_and_ocr(samples)
    cache["signature"] = SIGNATURE
    torch.save(cache, FEATURE_CACHE)


def mask_emotion_words(text):
    return ANY_KEYWORD_REGEX.sub("<mask>", text)


if MASK_EMOTION_WORDS:
    texts_for_model = [[mask_emotion_words(t) for t in seq] for seq in cache["texts"]]
else:
    texts_for_model = cache["texts"]

print("\nEncoding OCR text with RoBERTa...")
features = {
    "facial": cache["facial"],
    "textual": extract_textual_features(texts_for_model),
    "background": cache["background"],
    "labels": cache["labels"],
    "texts": cache["texts"],
    "hashes": cache["hashes"]
}

print("Facial feature tensor:", tuple(features["facial"].shape))
print("Textual feature tensor:", tuple(features["textual"].shape))
print("Background feature tensor:", tuple(features["background"].shape))

empty_text_panels = sum(1 for seq in features["texts"] for t in seq if t == "")
total_panels = features["labels"].shape[0] * PANELS_PER_SEQUENCE
print(
    "Panels with empty OCR text:", empty_text_panels,
    "of", total_panels, f"({100.0 * empty_text_panels / total_panels:.1f}%)"
)

all_labels = features["labels"].numpy()
print("Sequences per class used:", dict(zip(CLASS_NAMES, np.bincount(all_labels, minlength=NUM_CLASSES).tolist())))


def find_duplicate_groups(hash_bits, labels, threshold):
    n = hash_bits.shape[0]
    flat = hash_bits.reshape(n, -1).astype(np.float32)
    inverse = 1.0 - flat
    distance = (flat @ inverse.T + inverse @ flat.T) / flat.shape[1]
    np.fill_diagonal(distance, 1.0)

    near = np.triu(distance <= threshold, k=1)
    rows, cols = np.where(near)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    within_pairs = 0
    cross_pairs = 0
    for i, j in zip(rows, cols):
        if labels[i] == labels[j]:
            within_pairs += 1
            root_i, root_j = find(i), find(j)
            if root_i != root_j:
                parent[root_j] = root_i
        else:
            cross_pairs += 1

    group_ids = np.array([find(i) for i in range(n)])
    return group_ids, within_pairs, cross_pairs


hash_array = features["hashes"].numpy()
duplicate_groups, within_dup_pairs, cross_dup_pairs = find_duplicate_groups(
    hash_array, all_labels, DUPLICATE_THRESHOLD
)
group_sizes = np.bincount(np.unique(duplicate_groups, return_inverse=True)[1])
sequences_in_dup_groups = int(group_sizes[group_sizes > 1].sum())

print("\n===== Near-duplicate check (perceptual hash) =====")
print("Near-duplicate pairs inside the same class :", within_dup_pairs)
print("Sequences belonging to a duplicate group    :", sequences_in_dup_groups, "of", len(all_labels))
print("Largest duplicate group size                :", int(group_sizes.max()))
print("Near-duplicate pairs ACROSS different classes:", cross_dup_pairs)
if group_sizes.max() > 0.1 * SEQUENCES_PER_CLASS:
    print("WARNING: a very large group suggests DUPLICATE_THRESHOLD is too loose for this dataset.")

print("\n===== OCR keyword check =====")
keyword_rows = []
for class_name in CLASS_NAMES:
    class_id = CLASS_TO_INDEX[class_name]
    indices = np.where(all_labels == class_id)[0]
    own_regex = OWN_KEYWORD_REGEX.get(class_name)
    own_hits = 0 if own_regex is None else sum(
        1 for i in indices if any(own_regex.search(t) for t in features["texts"][i])
    )
    any_hits = sum(
        1 for i in indices if any(ANY_KEYWORD_REGEX.search(t) for t in features["texts"][i])
    )
    empty_all = sum(1 for i in indices if all(t == "" for t in features["texts"][i]))
    keyword_rows.append({
        "Class": class_name,
        "Sequences": len(indices),
        "Text contains own-class word": own_hits,
        "Text contains any emotion word": any_hits,
        "All 3 panels have empty OCR": empty_all
    })
keyword_df = pd.DataFrame(keyword_rows)
print(keyword_df.to_string(index=False))
keyword_df.to_excel(os.path.join(OUTPUT_DIR, "ocr_keyword_check.xlsx"), index=False)

GROUP_IDS = duplicate_groups if USE_GROUP_SPLIT else np.arange(len(all_labels))


def stratified_group_split(labels, groups, seed):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    train_idx, val_idx, test_idx = [], [], []

    for class_id in sorted(np.unique(labels)):
        indices = np.where(labels == class_id)[0]
        n = len(indices)
        n_train = n * TRAIN_PCT // 100
        n_val = n * VAL_PCT // 100
        n_test = n - n_train - n_val
        capacities = np.array([n_train, n_val, n_test], dtype=float)
        buckets = [[], [], []]
        remaining = capacities.copy()

        members = {}
        for index in indices:
            members.setdefault(groups[index], []).append(index)
        group_list = list(members.values())

        order = rng.permutation(len(group_list))
        order = sorted(order, key=lambda k: (-len(group_list[k]), rng.rand()))

        for k in order:
            group = group_list[k]
            fraction_left = remaining / np.maximum(capacities, 1.0) + rng.rand(3) * 1e-9
            target = int(np.argmax(fraction_left))
            buckets[target].extend(group)
            remaining[target] -= len(group)

        train_idx.extend(buckets[0])
        val_idx.extend(buckets[1])
        test_idx.extend(buckets[2])

    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def make_loader(indices, shuffle, seed, labels=None):
    label_tensor = features["labels"] if labels is None else labels
    dataset = TensorDataset(
        features["facial"][indices].float(),
        features["textual"][indices].float(),
        features["background"][indices].float(),
        label_tensor[indices]
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=False,
        generator=generator if shuffle else None
    )


primary_train, primary_val, primary_test = stratified_group_split(all_labels, GROUP_IDS, SEED)

split_rows = []
for split_name, split_indices in [
    ("Training", primary_train),
    ("Validation", primary_val),
    ("Testing", primary_test)
]:
    class_counts = np.bincount(all_labels[split_indices], minlength=NUM_CLASSES)
    row = {
        "Split": split_name,
        "Sequences": len(split_indices),
        "Panels": len(split_indices) * PANELS_PER_SEQUENCE,
        "Percentage": round(100.0 * len(split_indices) / len(all_labels), 2)
    }
    for class_id, class_name in enumerate(CLASS_NAMES):
        row[class_name] = int(class_counts[class_id])
    split_rows.append(row)

split_df = pd.DataFrame(split_rows)
print("\nClass-wise stratified split (seed", SEED, ")")
print(split_df.to_string(index=False))
split_df.to_excel(os.path.join(OUTPUT_DIR, "dataset_split.xlsx"), index=False)

plt.figure(figsize=(7, 7))
plt.pie(
    split_df["Sequences"],
    labels=[
        f"{name}\n{count} sequences ({pct:.1f}%)"
        for name, count, pct in zip(split_df["Split"], split_df["Sequences"], split_df["Percentage"])
    ],
    startangle=90,
    wedgeprops={"edgecolor": "white"}
)
plt.title("Dataset Split (applied separately within each emotion class)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dataset_split_pie.png"), dpi=300)
plt.show()


def single_modality_baselines(train_idx, test_idx):
    sets = {
        "Facial only (Swin)": ["facial"],
        "Textual only (OCR + RoBERTa)": ["textual"],
        "Background only (CLIP)": ["background"],
        "All three concatenated": ["facial", "textual", "background"]
    }
    rows = []
    for name, keys in sets.items():
        matrix = np.concatenate(
            [features[key].float().mean(dim=1).numpy() for key in keys], axis=1
        )
        scaler = StandardScaler().fit(matrix[train_idx])
        classifier = LogisticRegression(max_iter=3000, C=0.1)
        classifier.fit(scaler.transform(matrix[train_idx]), all_labels[train_idx])
        predictions = classifier.predict(scaler.transform(matrix[test_idx]))
        rows.append({
            "Input": name,
            "Test Accuracy": accuracy_score(all_labels[test_idx], predictions),
            "Test Macro F1": f1_score(all_labels[test_idx], predictions, average="macro")
        })
    return pd.DataFrame(rows)


baseline_df = None
if RUN_SANITY_CHECKS:
    baseline_df = single_modality_baselines(primary_train, primary_test)
    print(f"\n===== Single-modality logistic-regression baselines (chance = {1.0 / NUM_CLASSES:.2f}) =====")
    print(baseline_df.round(4).to_string(index=False))
    if baseline_df["Test Accuracy"].max() >= 0.97:
        print(
            "NOTE: a simple linear model on frozen features already scores >= 97 %. "
            "The data is very easy to separate with simple features."
        )
    if baseline_df["Test Accuracy"].max() < 1.0 / NUM_CLASSES + 0.10:
        print(
            "WARNING: every linear probe is close to chance. The class labels do not correspond to "
            "anything the image, OCR or CLIP features can see, so no model can reach high accuracy. "
            "Check the file-name token analysis above and set LABEL_TOKEN_INDEX and LABEL_ID_TO_NAME."
        )


def modality_classwise_recall(train_idx, test_idx):
    sets = {
        "Facial (Swin)": ["facial"],
        "Textual (OCR + RoBERTa)": ["textual"],
        "Background (CLIP)": ["background"],
        "All three concatenated": ["facial", "textual", "background"]
    }
    table = {}
    for name, keys in sets.items():
        matrix = np.concatenate(
            [features[key].float().mean(dim=1).numpy() for key in keys], axis=1
        )
        scaler = StandardScaler().fit(matrix[train_idx])
        classifier = LogisticRegression(max_iter=3000, C=0.1)
        classifier.fit(scaler.transform(matrix[train_idx]), all_labels[train_idx])
        predictions = classifier.predict(scaler.transform(matrix[test_idx]))
        table[name] = recall_score(
            all_labels[test_idx], predictions, labels=list(range(NUM_CLASSES)),
            average=None, zero_division=0
        )
    return pd.DataFrame(table, index=CLASS_NAMES)


if RUN_SANITY_CHECKS:
    modality_recall_df = modality_classwise_recall(primary_train, primary_test)
    print("\n===== Class-wise test recall of linear probes per modality =====")
    print(modality_recall_df.round(4).to_string())
    modality_recall_df.to_excel(os.path.join(OUTPUT_DIR, "modality_classwise_recall.xlsx"))


class AdditiveAttention(nn.Module):
    def __init__(self, dim, attention_dim):
        super().__init__()
        self.projection = nn.Linear(dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, h):
        energy = self.score(torch.tanh(self.projection(h))).squeeze(-1)
        alpha = torch.softmax(energy, dim=1)
        aggregated = torch.sum(alpha.unsqueeze(-1) * h, dim=1)
        return aggregated, alpha


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim, proj_dim, gru_hidden, dropout, noise_std):
        super().__init__()
        self.noise_std = noise_std
        self.norm = nn.LayerNorm(input_dim)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.bigru = nn.GRU(
            input_size=proj_dim,
            hidden_size=gru_hidden,
            batch_first=True,
            bidirectional=True
        )
        self.attention = AdditiveAttention(2 * gru_hidden, gru_hidden)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        x = self.projection(x)
        h, _ = self.bigru(x)
        aggregated, alpha = self.attention(h)
        return self.output_dropout(aggregated), alpha


class ModeratorBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.interaction = nn.Linear(4 * dim, dim)
        self.gate = nn.Linear(4 * dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, facial, context):
        u = torch.cat(
            [facial, context, facial * context, torch.abs(facial - context)],
            dim=-1
        )
        h = torch.tanh(self.interaction(u))
        g = torch.sigmoid(self.gate(u))
        return self.norm(facial + g * h)


class ModeratorEmotionModel(nn.Module):
    def __init__(self, facial_dim, text_dim, background_dim, proj_dim, gru_hidden,
                 num_classes, dropout, noise_std, modality_drop_p, use_moderator=True):
        super().__init__()
        self.use_moderator = use_moderator
        self.modality_drop_p = modality_drop_p
        feature_dim = 2 * gru_hidden

        self.facial_encoder = ModalityEncoder(facial_dim, proj_dim, gru_hidden, dropout, noise_std)
        self.text_encoder = ModalityEncoder(text_dim, proj_dim, gru_hidden, dropout, noise_std)
        self.background_encoder = ModalityEncoder(background_dim, proj_dim, gru_hidden, dropout, noise_std)

        if use_moderator:
            self.moderator_ft = ModeratorBlock(feature_dim)
            self.moderator_fb = ModeratorBlock(feature_dim)

        self.fusion_weights = nn.Parameter(torch.ones(5 if use_moderator else 3))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes)
        )

    def encode(self, facial_seq, text_seq, background_seq):
        r_f, _ = self.facial_encoder(facial_seq)
        r_t, _ = self.text_encoder(text_seq)
        r_b, _ = self.background_encoder(background_seq)
        return r_f, r_t, r_b

    def drop_modality(self, representation):
        if not self.training or self.modality_drop_p <= 0:
            return representation
        keep = (torch.rand(representation.size(0), 1, device=representation.device)
                >= self.modality_drop_p).float()
        return representation * keep

    def head(self, r_f, r_t, r_b):
        weights = torch.softmax(self.fusion_weights, dim=0)
        fused = weights[0] * r_f + weights[1] * r_t + weights[2] * r_b

        if self.use_moderator:
            m_ft = self.moderator_ft(r_f, r_t)
            m_fb = self.moderator_fb(r_f, r_b)
            fused = fused + weights[3] * m_ft + weights[4] * m_fb

        return self.classifier(fused), weights

    def forward(self, facial_seq, text_seq, background_seq):
        r_f, r_t, r_b = self.encode(facial_seq, text_seq, background_seq)
        r_f = self.drop_modality(r_f)
        r_t = self.drop_modality(r_t)
        r_b = self.drop_modality(r_b)
        return self.head(r_f, r_t, r_b)


@torch.no_grad()
def update_ema(ema_model, model, decay):
    ema_state = ema_model.state_dict()
    for name, value in model.state_dict().items():
        if ema_state[name].dtype.is_floating_point:
            ema_state[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
        else:
            ema_state[name].copy_(value)


def train_one_epoch(model, loader, optimizer, criterion, ema_model=None):
    model.train()
    total_loss = 0.0
    total_count = 0
    correct = 0

    for facial_seq, text_seq, background_seq, labels_batch in loader:
        facial_seq = facial_seq.to(DEVICE)
        text_seq = text_seq.to(DEVICE)
        background_seq = background_seq.to(DEVICE)
        labels_batch = labels_batch.to(DEVICE)

        optimizer.zero_grad()
        logits, _ = model(facial_seq, text_seq, background_seq)
        loss = criterion(logits, labels_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        if ema_model is not None:
            update_ema(ema_model, model, EMA_DECAY)

        total_loss += loss.item() * labels_batch.size(0)
        total_count += labels_batch.size(0)
        correct += (logits.argmax(dim=1) == labels_batch).sum().item()

    return total_loss / total_count, correct / total_count


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_count = 0
    y_true, y_pred, y_prob = [], [], []

    for facial_seq, text_seq, background_seq, labels_batch in loader:
        facial_seq = facial_seq.to(DEVICE)
        text_seq = text_seq.to(DEVICE)
        background_seq = background_seq.to(DEVICE)
        labels_batch = labels_batch.to(DEVICE)

        logits, _ = model(facial_seq, text_seq, background_seq)
        loss = criterion(logits, labels_batch)
        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * labels_batch.size(0)
        total_count += labels_batch.size(0)
        y_true.append(labels_batch.cpu().numpy())
        y_pred.append(probs.argmax(dim=1).cpu().numpy())
        y_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)

    return total_loss / total_count, accuracy_score(y_true, y_pred), y_true, y_pred, y_prob


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1-score": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Weighted Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "Weighted F1-score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC Macro": roc_auc_score(
            y_true, y_prob, multi_class="ovr", average="macro", labels=list(range(NUM_CLASSES))
        )
    }


@torch.no_grad()
def collect_reference_representations(model, loader):
    model.eval()
    facial_reps, text_reps, background_reps = [], [], []

    for facial_seq, text_seq, background_seq, _ in loader:
        r_f, r_t, r_b = model.encode(
            facial_seq.to(DEVICE), text_seq.to(DEVICE), background_seq.to(DEVICE)
        )
        facial_reps.append(r_f)
        text_reps.append(r_t)
        background_reps.append(r_b)

    return (
        torch.cat(facial_reps).mean(dim=0, keepdim=True),
        torch.cat(text_reps).mean(dim=0, keepdim=True),
        torch.cat(background_reps).mean(dim=0, keepdim=True)
    )


@torch.no_grad()
def intervention_analysis(model, loader, references):
    model.eval()
    ref_f, ref_t, ref_b = references
    store = {name: {"prob": [], "pred": []} for name in INTERVENTION_CONDITIONS}
    label_store = []

    for facial_seq, text_seq, background_seq, labels_batch in loader:
        labels_batch = labels_batch.to(DEVICE)
        r_f, r_t, r_b = model.encode(
            facial_seq.to(DEVICE), text_seq.to(DEVICE), background_seq.to(DEVICE)
        )

        batch_ref_f = ref_f.expand_as(r_f)
        batch_ref_t = ref_t.expand_as(r_t)
        batch_ref_b = ref_b.expand_as(r_b)

        variants = {
            "Original": (r_f, r_t, r_b),
            "Facial Intervention": (batch_ref_f, r_t, r_b),
            "Textual Intervention": (r_f, batch_ref_t, r_b),
            "Background Intervention": (r_f, r_t, batch_ref_b),
            "Joint Contextual Intervention": (r_f, batch_ref_t, batch_ref_b)
        }

        for name, (var_f, var_t, var_b) in variants.items():
            logits, _ = model.head(var_f, var_t, var_b)
            probs = torch.softmax(logits, dim=1)
            truth_prob = probs.gather(1, labels_batch.unsqueeze(1)).squeeze(1)
            store[name]["prob"].append(truth_prob.cpu())
            store[name]["pred"].append(probs.argmax(dim=1).cpu())

        label_store.append(labels_batch.cpu())

    labels_all = torch.cat(label_store)
    original_prob = torch.cat(store["Original"]["prob"])
    original_acc = (torch.cat(store["Original"]["pred"]) == labels_all).float().mean().item()

    rows = []
    for name in INTERVENTION_CONDITIONS:
        prob = torch.cat(store[name]["prob"])
        pred = torch.cat(store[name]["pred"])
        delta = prob - original_prob
        accuracy_value = (pred == labels_all).float().mean().item()
        delta_std = delta.std(unbiased=True).item() if len(delta) > 1 else 0.0
        half_width = 1.96 * delta_std / np.sqrt(len(delta))
        rows.append({
            "Condition": name,
            "Mean Ground-Truth Probability": prob.mean().item(),
            "Mean Change vs Original": delta.mean().item(),
            "Change CI Lower": delta.mean().item() - half_width,
            "Change CI Upper": delta.mean().item() + half_width,
            "Accuracy": accuracy_value,
            "Accuracy Change vs Original": accuracy_value - original_acc
        })

    return pd.DataFrame(rows)


def run_single_experiment(seed, use_moderator, shuffle_train_labels=False, verbose=True):
    set_seed(seed)

    train_idx, val_idx, test_idx = stratified_group_split(all_labels, GROUP_IDS, seed)

    train_labels = None
    if shuffle_train_labels:
        permuted = features["labels"].clone()
        shuffler = np.random.RandomState(seed + 1)
        permuted[train_idx] = torch.from_numpy(
            shuffler.permutation(all_labels[train_idx])
        ).long()
        train_labels = permuted

    train_loader = make_loader(train_idx, shuffle=True, seed=seed, labels=train_labels)
    train_eval_loader = make_loader(train_idx, shuffle=False, seed=seed)
    val_loader = make_loader(val_idx, shuffle=False, seed=seed)
    test_loader = make_loader(test_idx, shuffle=False, seed=seed)

    model = ModeratorEmotionModel(
        facial_dim=features["facial"].shape[-1],
        text_dim=features["textual"].shape[-1],
        background_dim=features["background"].shape[-1],
        proj_dim=PROJ_DIM,
        gru_hidden=GRU_HIDDEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        noise_std=FEATURE_NOISE_STD,
        modality_drop_p=MODALITY_DROP_P,
        use_moderator=use_moderator
    ).to(DEVICE)

    ema_model = copy.deepcopy(model).to(DEVICE)
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=MIN_LR)
        if USE_COSINE_SCHEDULE else None
    )

    history = {
        "Epoch": [],
        "Train Loss": [],
        "Train Accuracy": [],
        "Validation Loss": [],
        "Validation Accuracy": []
    }

    checkpoints = {}
    detail_state = None

    for epoch in range(1, TOTAL_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, train_criterion, ema_model=ema_model
        )
        val_loss, val_acc, _, _, _ = evaluate(ema_model, val_loader, eval_criterion)
        if scheduler is not None:
            scheduler.step()

        history["Epoch"].append(epoch)
        history["Train Loss"].append(train_loss)
        history["Train Accuracy"].append(train_acc)
        history["Validation Loss"].append(val_loss)
        history["Validation Accuracy"].append(val_acc)

        if verbose:
            print(
                f"Seed {seed} | {'Moderator' if use_moderator else 'No-Moderator'} | "
                f"Epoch [{epoch}/{TOTAL_EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

        if epoch in EPOCH_CHECKPOINTS:
            _, _, y_true, y_pred, y_prob = evaluate(ema_model, test_loader, eval_criterion)
            _, _, tr_true, tr_pred, tr_prob = evaluate(ema_model, train_eval_loader, eval_criterion)
            _, _, va_true, va_pred, va_prob = evaluate(ema_model, val_loader, eval_criterion)
            intervention_df = None
            if use_moderator and not shuffle_train_labels and epoch == DETAIL_EPOCH:
                references = collect_reference_representations(ema_model, train_eval_loader)
                intervention_df = intervention_analysis(ema_model, test_loader, references)
            checkpoints[epoch] = {
                "metrics": compute_metrics(y_true, y_pred, y_prob),
                "train_metrics": compute_metrics(tr_true, tr_pred, tr_prob),
                "val_metrics": compute_metrics(va_true, va_pred, va_prob),
                "train_eval_accuracy": accuracy_score(tr_true, tr_pred),
                "val_eval_accuracy": accuracy_score(va_true, va_pred),
                "train_true": tr_true,
                "train_pred": tr_pred,
                "val_true": va_true,
                "val_pred": va_pred,
                "y_true": y_true,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "fusion": torch.softmax(ema_model.fusion_weights.detach().cpu(), dim=0).numpy(),
                "intervention": intervention_df,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "train_accuracy": train_acc
            }
            if epoch == DETAIL_EPOCH:
                detail_state = copy.deepcopy(ema_model.state_dict())

    return {
        "seed": seed,
        "use_moderator": use_moderator,
        "history": pd.DataFrame(history),
        "checkpoints": checkpoints,
        "state_dict": detail_state,
        "test_size": len(test_idx),
        "test_idx": test_idx
    }


variants = [True]
if RUN_ABLATION:
    variants.append(False)

all_results = {}
start_time = time.time()

for use_moderator in variants:
    key = "moderator" if use_moderator else "no_moderator"
    all_results[key] = run_single_experiment(SEED, use_moderator)

print(f"\nExperiment finished in {(time.time() - start_time) / 60:.1f} minutes.")


def build_metric_table(result, epoch):
    point = result["checkpoints"][epoch]
    row = {
        "Seed": result["seed"],
        "Epochs": epoch,
        "Train Accuracy": point["train_accuracy"],
        "Validation Accuracy": point["val_accuracy"],
        "Test Sequences": result["test_size"]
    }
    row.update(point["metrics"])
    return pd.DataFrame([row])


metric_tables = {}

for key, result in all_results.items():
    metric_tables[key] = {}
    for epoch in EPOCH_CHECKPOINTS:
        metric_tables[key][epoch] = build_metric_table(result, epoch)
        print(f"\n===== {key.upper()} | {epoch} epochs : test metrics (seed {SEED}) =====")
        print(metric_tables[key][epoch].round(4).T.to_string(header=False))
        metric_tables[key][epoch].to_excel(
            os.path.join(OUTPUT_DIR, f"{key}_epoch{epoch}_metrics.xlsx"), index=False
        )

primary = all_results["moderator"]

split_metric_rows = []
for epoch in EPOCH_CHECKPOINTS:
    point = primary["checkpoints"][epoch]
    for split_name, metric_dict in [
        ("Train (eval mode)", point["train_metrics"]),
        ("Validation", point["val_metrics"]),
        ("Test", point["metrics"])
    ]:
        row = {"Epochs": epoch, "Split": split_name}
        row.update(metric_dict)
        split_metric_rows.append(row)
split_metrics_df = pd.DataFrame(split_metric_rows)
print(f"\n===== Metrics on train, validation and test sets (seed {SEED}) =====")
print(split_metrics_df.round(4).to_string(index=False))
split_metrics_df.to_excel(os.path.join(OUTPUT_DIR, "metrics_by_split.xlsx"), index=False)

accuracy_summary_rows = []
for epoch in EPOCH_CHECKPOINTS:
    point = primary["checkpoints"][epoch]
    accuracy_summary_rows.append({
        "Epochs": epoch,
        "Train Accuracy (training mode)": point["train_accuracy"],
        "Train Accuracy (eval mode)": point["train_eval_accuracy"],
        "Validation Accuracy": point["val_eval_accuracy"],
        "Test Accuracy": point["metrics"]["Accuracy"]
    })
accuracy_summary_df = pd.DataFrame(accuracy_summary_rows)
print(f"\n===== Training, validation and test accuracy at each checkpoint (seed {SEED}) =====")
print(accuracy_summary_df.round(4).to_string(index=False))
accuracy_summary_df.to_excel(os.path.join(OUTPUT_DIR, "accuracy_summary.xlsx"), index=False)

plt.figure(figsize=(8, 5))
for column in accuracy_summary_df.columns[1:]:
    plt.plot(accuracy_summary_df["Epochs"], accuracy_summary_df[column], marker="o", label=column)
plt.xticks(EPOCH_CHECKPOINTS)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Train, Validation and Test Accuracy at Checkpoints (seed {SEED})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_summary.png"), dpi=300)
plt.show()

epoch_rows = []
for epoch in EPOCH_CHECKPOINTS:
    table = metric_tables["moderator"][epoch]
    epoch_rows.append({
        "Epochs": epoch,
        "Train Accuracy": table["Train Accuracy"].iloc[0],
        "Validation Accuracy": table["Validation Accuracy"].iloc[0],
        "Test Accuracy": table["Accuracy"].iloc[0],
        "Test Macro F1": table["Macro F1-score"].iloc[0]
    })
epoch_study_df = pd.DataFrame(epoch_rows)
print(f"\n===== Performance versus number of training epochs (seed {SEED}) =====")
print(epoch_study_df.round(4).to_string(index=False))
epoch_study_df.to_excel(os.path.join(OUTPUT_DIR, "epoch_study.xlsx"), index=False)

primary_history = primary["history"]
epoch_axis = np.arange(1, TOTAL_EPOCHS + 1)

plt.figure(figsize=(8, 5))
plt.plot(epoch_axis, primary_history["Train Accuracy"].values, label="Training Accuracy")
plt.plot(epoch_axis, primary_history["Validation Accuracy"].values, label="Validation Accuracy")
plt.scatter(
    epoch_study_df["Epochs"], epoch_study_df["Test Accuracy"],
    marker="s", color="black", zorder=5, label="Test Accuracy at checkpoint"
)
for epoch in EPOCH_CHECKPOINTS:
    plt.axvline(epoch, linestyle=":", color="gray")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Accuracy versus Epochs (seed {SEED})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_vs_epochs.png"), dpi=300)
plt.show()

detail_metrics = primary["checkpoints"][DETAIL_EPOCH]["metrics"]
plt.figure(figsize=(11, 5))
plt.bar(list(detail_metrics.keys()), list(detail_metrics.values()))
plt.xticks(rotation=45, ha="right")
plt.ylabel("Score")
plt.title(f"Test Performance at {DETAIL_EPOCH} epochs (seed {SEED})")
plt.ylim(0, 1.08)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "metrics_bar.png"), dpi=300)
plt.show()

primary_history.to_excel(os.path.join(OUTPUT_DIR, "training_history.xlsx"), index=False)

plt.figure(figsize=(8, 5))
plt.plot(primary_history["Epoch"], primary_history["Train Accuracy"], marker="o", label="Training Accuracy")
plt.plot(primary_history["Epoch"], primary_history["Validation Accuracy"], marker="o", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Training and Validation Accuracy (seed {SEED})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(primary_history["Epoch"], primary_history["Train Loss"], marker="o", label="Training Loss")
plt.plot(primary_history["Epoch"], primary_history["Validation Loss"], marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Training and Validation Loss (seed {SEED})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300)
plt.show()

primary_point = primary["checkpoints"][DETAIL_EPOCH]
y_true = primary_point["y_true"]
y_pred = primary_point["y_pred"]
y_prob = primary_point["y_prob"]

cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
print(f"\nConfusion matrix (seed {SEED}, {DETAIL_EPOCH} epochs)")
print(cm_df.to_string())
cm_df.to_excel(os.path.join(OUTPUT_DIR, "confusion_matrix.xlsx"))

cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)


def plot_confusion(matrix, title, file_name, fmt):
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()
    plt.xticks(np.arange(NUM_CLASSES), CLASS_NAMES, rotation=45)
    plt.yticks(np.arange(NUM_CLASSES), CLASS_NAMES)
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    threshold = matrix.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            plt.text(
                j, i, format(matrix[i, j], fmt),
                ha="center", va="center",
                color="white" if matrix[i, j] > threshold else "black"
            )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=300)
    plt.show()


plot_confusion(cm, f"Confusion Matrix (seed {SEED}, {DETAIL_EPOCH} epochs)", "confusion_matrix.png", "d")
plot_confusion(
    cm_norm, f"Normalized Confusion Matrix (seed {SEED}, {DETAIL_EPOCH} epochs)",
    "normalized_confusion_matrix.png", ".2f"
)

y_true_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
roc_rows = []

plt.figure(figsize=(8, 6))
for class_id, class_name in enumerate(CLASS_NAMES):
    fpr, tpr, _ = roc_curve(y_true_bin[:, class_id], y_prob[:, class_id])
    class_auc = auc(fpr, tpr)
    roc_rows.append({"Class": class_name, "ROC-AUC": class_auc})
    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {class_auc:.4f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curves (seed {SEED}, {DETAIL_EPOCH} epochs)")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=300)
plt.show()

roc_df = pd.DataFrame(roc_rows)
print("\nClass-wise ROC-AUC")
print(roc_df.round(4).to_string(index=False))
roc_df.to_excel(os.path.join(OUTPUT_DIR, "roc_auc_classwise.xlsx"), index=False)

precision, recall, f1, support = precision_recall_fscore_support(
    y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
)
classwise_df = pd.DataFrame({
    "Class": CLASS_NAMES,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "Support": support
})
print("\nClass-wise metrics")
print(classwise_df.round(4).to_string(index=False))
classwise_df.to_excel(os.path.join(OUTPUT_DIR, "classwise_metrics.xlsx"), index=False)

split_arrays = {
    "train": (primary_point["train_true"], primary_point["train_pred"]),
    "validation": (primary_point["val_true"], primary_point["val_pred"]),
    "test": (y_true, y_pred)
}
classwise_split_rows = []
for split_key, (split_true, split_pred) in split_arrays.items():
    split_precision, split_recall, split_f1, split_support = precision_recall_fscore_support(
        split_true, split_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    for class_id, class_name in enumerate(CLASS_NAMES):
        classwise_split_rows.append({
            "Split": split_key,
            "Class": class_name,
            "Precision": split_precision[class_id],
            "Recall": split_recall[class_id],
            "F1-score": split_f1[class_id],
            "Support": int(split_support[class_id])
        })
    split_cm = confusion_matrix(split_true, split_pred, labels=list(range(NUM_CLASSES)))
    split_cm_df = pd.DataFrame(split_cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    print(f"\nConfusion matrix on {split_key} set (seed {SEED}, {DETAIL_EPOCH} epochs)")
    print(split_cm_df.to_string())
    split_cm_df.to_excel(os.path.join(OUTPUT_DIR, f"confusion_matrix_{split_key}.xlsx"))

classwise_split_df = pd.DataFrame(classwise_split_rows)
print("\nClass-wise metrics on train, validation and test sets")
print(classwise_split_df.round(4).to_string(index=False))
classwise_split_df.to_excel(os.path.join(OUTPUT_DIR, "classwise_metrics_by_split.xlsx"), index=False)

confusion_pair_rows = []
for true_id, true_name in enumerate(CLASS_NAMES):
    row_total = cm[true_id].sum()
    for pred_id, pred_name in enumerate(CLASS_NAMES):
        if true_id != pred_id and cm[true_id, pred_id] > 0:
            confusion_pair_rows.append({
                "True Class": true_name,
                "Predicted Class": pred_name,
                "Count": int(cm[true_id, pred_id]),
                "Share of True Class": cm[true_id, pred_id] / row_total
            })
confusion_pairs_df = pd.DataFrame(
    confusion_pair_rows,
    columns=["True Class", "Predicted Class", "Count", "Share of True Class"]
).sort_values("Count", ascending=False)
print("\nMost frequent test-set confusions")
print(confusion_pairs_df.round(4).to_string(index=False))
confusion_pairs_df.to_excel(os.path.join(OUTPUT_DIR, "confusion_pairs_test.xlsx"), index=False)

if "surprise" in CLASS_NAMES:
    surprise_id = CLASS_TO_INDEX["surprise"]
    test_indices = primary["test_idx"]
    error_positions = np.where((y_true == surprise_id) & (y_pred != surprise_id))[0]
    error_rows = []
    for position in error_positions:
        sequence_index = test_indices[position]
        error_rows.append({
            "Sequence Index": int(sequence_index),
            "Image Files": " | ".join(samples[sequence_index][0]),
            "Predicted Class": CLASS_NAMES[y_pred[position]],
            "Probability of Surprise": float(y_prob[position, surprise_id]),
            "Probability of Predicted Class": float(y_prob[position, y_pred[position]]),
            "OCR Text": " | ".join(features["texts"][sequence_index])
        })
    surprise_errors_df = pd.DataFrame(error_rows)
    print("\nTest sequences of class surprise that were misclassified:", len(surprise_errors_df))
    surprise_errors_df.to_excel(os.path.join(OUTPUT_DIR, "surprise_misclassified_test.xlsx"), index=False)

report_df = pd.DataFrame(
    classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
).transpose()
report_df.to_excel(os.path.join(OUTPUT_DIR, "classification_report.xlsx"))

fusion_df = pd.DataFrame({
    "Fusion Component": FUSION_NAMES_FULL,
    "Weight": primary_point["fusion"]
})
print("\nLearned fusion weights")
print(fusion_df.round(4).to_string(index=False))
fusion_df.to_excel(os.path.join(OUTPUT_DIR, "learned_fusion_weights.xlsx"), index=False)

plt.figure(figsize=(10, 5.5))
plt.bar(fusion_df["Fusion Component"], fusion_df["Weight"])
plt.xticks(rotation=25, ha="right")
plt.ylabel("Learned Fusion Weight (softmax-normalised)")
plt.title(f"Learned Fusion Weights (seed {SEED})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "learned_fusion_weights.png"), dpi=300)
plt.show()

intervention_df = primary_point["intervention"]
print(f"\nRepresentation-level intervention analysis (seed {SEED})")
print(intervention_df.round(4).to_string(index=False))
intervention_df.to_excel(os.path.join(OUTPUT_DIR, "intervention_analysis.xlsx"), index=False)

plt.figure(figsize=(10, 5.5))
plt.bar(intervention_df["Condition"], intervention_df["Mean Ground-Truth Probability"])
plt.xticks(rotation=25, ha="right")
plt.ylabel("Mean Probability of Ground-Truth Emotion")
plt.title(f"Representation-Level Interventions (seed {SEED})")
plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "intervention_probability_bar.png"), dpi=300)
plt.show()

if "no_moderator" in all_results:
    for epoch in EPOCH_CHECKPOINTS:
        comparison_rows = []
        for metric in METRIC_NAMES:
            with_value = metric_tables["moderator"][epoch][metric].iloc[0]
            without_value = metric_tables["no_moderator"][epoch][metric].iloc[0]
            comparison_rows.append({
                "Metric": metric,
                "With Moderator": with_value,
                "Without Moderator": without_value,
                "Difference": with_value - without_value
            })
        ablation_df = pd.DataFrame(comparison_rows)
        print(f"\nAblation at {epoch} epochs: with vs without moderator")
        print(ablation_df.round(4).to_string(index=False))
        ablation_df.to_excel(os.path.join(OUTPUT_DIR, f"ablation_comparison_epoch{epoch}.xlsx"), index=False)

torch.save(primary["state_dict"], os.path.join(OUTPUT_DIR, "moderator_emotion_model_primary_seed.pth"))

print("\n===== Multi-seed evaluation =====")
seed_results = {SEED: primary}
for s in SEEDS:
    if s not in seed_results:
        print("Running seed", s)
        seed_results[s] = run_single_experiment(s, use_moderator=True, verbose=False)

seed_rows = []
for s in SEEDS:
    res = seed_results[s]
    for epoch in EPOCH_CHECKPOINTS:
        row = {
            "Seed": s,
            "Epochs": epoch,
            "Validation Accuracy": res["checkpoints"][epoch]["val_eval_accuracy"]
        }
        row.update(res["checkpoints"][epoch]["metrics"])
        seed_rows.append(row)
seed_df = pd.DataFrame(seed_rows)
seed_df.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_all_runs.xlsx"), index=False)

for epoch in EPOCH_CHECKPOINTS:
    print(f"\n----- Test metrics per seed at {epoch} epochs -----")
    print(seed_df[seed_df["Epochs"] == epoch].drop(columns=["Epochs"]).round(4).to_string(index=False))

mean_df = seed_df.groupby("Epochs")[METRIC_NAMES].mean()
std_df = seed_df.groupby("Epochs")[METRIC_NAMES].std()
summary_text_df = mean_df.round(4).astype(str) + " +/- " + std_df.round(4).astype(str)
print(f"\n===== Mean +/- std over {len(SEEDS)} seeds (test set) =====")
print(summary_text_df.T.to_string())
mean_df.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_mean.xlsx"))
std_df.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_std.xlsx"))
summary_text_df.T.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_mean_std_text.xlsx"))

final_rows = seed_df[seed_df["Epochs"] == TOTAL_EPOCHS]
selected_seed = int(final_rows.loc[final_rows["Validation Accuracy"].idxmax(), "Seed"])
selected_df = seed_df[seed_df["Seed"] == selected_seed].drop(columns=["Seed"])
print(f"\n===== Seed selected by VALIDATION accuracy at {TOTAL_EPOCHS} epochs: {selected_seed} =====")
print("Report this together with the mean +/- std above and state that it was selected on validation data.")
print(selected_df.round(4).to_string(index=False))
selected_df.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_validation_selected_seed.xlsx"), index=False)

plt.figure(figsize=(10, 6))
for metric in METRIC_NAMES:
    plt.errorbar(
        mean_df.index, mean_df[metric], yerr=std_df[metric].fillna(0),
        marker="o", capsize=3, label=metric
    )
plt.xticks(EPOCH_CHECKPOINTS)
plt.xlabel("Epoch")
plt.ylabel("Test Score (mean +/- std over seeds)")
plt.title(f"Test Metrics across Checkpoints ({len(SEEDS)} seeds)")
plt.legend(fontsize=8)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "multi_seed_metrics.png"), dpi=300)
plt.show()

if RUN_SANITY_CHECKS:
    print("\n===== Shuffled-label control (training labels randomly permuted) =====")
    control = run_single_experiment(SEED, use_moderator=True, shuffle_train_labels=True, verbose=False)
    control_rows = []
    for epoch in EPOCH_CHECKPOINTS:
        control_rows.append({
            "Input": f"Full model, shuffled training labels, {epoch} epochs",
            "Test Accuracy": control["checkpoints"][epoch]["metrics"]["Accuracy"],
            "Test Macro F1": control["checkpoints"][epoch]["metrics"]["Macro F1-score"]
        })
    true_rows = []
    for epoch in EPOCH_CHECKPOINTS:
        true_rows.append({
            "Input": f"Full model, true labels, {epoch} epochs (seed {SEED})",
            "Test Accuracy": primary["checkpoints"][epoch]["metrics"]["Accuracy"],
            "Test Macro F1": primary["checkpoints"][epoch]["metrics"]["Macro F1-score"]
        })
    sanity_rows = pd.concat(
        [baseline_df, pd.DataFrame(control_rows), pd.DataFrame(true_rows)], ignore_index=True
    )
    sanity_rows.to_excel(os.path.join(OUTPUT_DIR, "sanity_checks.xlsx"), index=False)
    print(sanity_rows.round(4).to_string(index=False))
    if max(row["Test Accuracy"] for row in control_rows) > 1.0 / NUM_CLASSES + 0.10:
        print("WARNING: well above chance with random labels, information is leaking into the test set.")
    else:
        print(f"Shuffled-label control is near chance ({1.0 / NUM_CLASSES:.2f}), so the train/test pipeline itself is not leaking labels.")

print("\nAll results saved in:", OUTPUT_DIR)
print("Code completed successfully.")