import os

os.system("pip install -q transformers timm pytesseract scikit-learn matplotlib pandas openpyxl")
os.system("apt-get -qq install -y tesseract-ocr > /dev/null 2>&1")

import re
import copy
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

DATA_ROOT = "/kaggle/input/datasets/manancuiet/dataset-paper-6"

CLASS_NAMES = ["happy", "sad", "neutral", "surprise", "angry"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
PANELS_PER_SEQUENCE = 3
SEQUENCES_PER_CLASS = 350

SEQUENCE_MODE = "auto"
PANEL_LAYOUT = "auto"

EPOCH_CHECKPOINTS = [25, 50, 75, 100]
TOTAL_EPOCHS = max(EPOCH_CHECKPOINTS)
DETAIL_EPOCH = 75

BATCH_SIZE = 32
LR = 3e-5
WEIGHT_DECAY = 5e-2
GRU_HIDDEN = 64
PROJ_DIM = 128
DROPOUT = 0.50
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.1
FEATURE_NOISE_STD = 0.3
MODALITY_DROP_P = 0.2
USE_COSINE_SCHEDULE = True
MIN_LR = 1e-6

TRAIN_PCT = 70
VAL_PCT = 15
USE_GROUP_SPLIT = True
DUPLICATE_THRESHOLD = 0.10

MASK_EMOTION_WORDS = True

SEED = 42
RUN_ABLATION = False
RUN_SANITY_CHECKS = True
USE_FEATURE_CACHE = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "/kaggle/working/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
FEATURE_CACHE = os.path.join(OUTPUT_DIR, "sequence_features_v2.pt")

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

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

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


def print_tree(root, max_depth=3):
    print("Directory tree under:", root)
    if not os.path.isdir(root):
        print("  (path does not exist)")
        return
    root_depth = root.rstrip("/").count("/")
    for current_root, dirs, files in os.walk(root):
        depth = current_root.rstrip("/").count("/") - root_depth
        if depth > max_depth:
            dirs[:] = []
            continue
        n_images = sum(1 for f in files if f.lower().endswith(IMAGE_EXTENSIONS))
        print("  " * depth + os.path.basename(current_root) + f"/  ({n_images} images directly inside)")


def discover_class_folders(root):
    search_roots = []
    if os.path.isdir(root):
        search_roots.append(root)
    search_roots.append("/kaggle/input")

    for search_root in search_roots:
        found = {}
        for current_root, dirs, _ in os.walk(search_root):
            for directory in dirs:
                lowered = directory.lower()
                matches = [c for c in CLASS_NAMES if re.search(rf"(?<![a-z]){c}", lowered)]
                if len(matches) != 1:
                    continue
                class_name = matches[0]
                path = os.path.join(current_root, directory)
                n_images = len(get_all_images(path))
                if n_images > 0 and (class_name not in found or n_images > found[class_name][1]):
                    found[class_name] = (path, n_images)

        if len(found) == NUM_CLASSES:
            return {c: found[c][0] for c in CLASS_NAMES}

    print_tree(root if os.path.isdir(root) else "/kaggle/input")
    raise ValueError(
        "Could not find one image folder per class (happy, sad, neutral, surprise, angry). "
        "Check the directory tree printed above and the DATA_ROOT path."
    )


CLASS_PATHS = discover_class_folders(DATA_ROOT)
print("Using DATA_ROOT:", DATA_ROOT)
class_images = {}
for class_name in CLASS_NAMES:
    class_images[class_name] = get_all_images(CLASS_PATHS[class_name])
    print(f"  {class_name:9s} -> {CLASS_PATHS[class_name]}  ({len(class_images[class_name])} image files)")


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
    print(f"  Every {PANELS_PER_SEQUENCE} consecutive image files = 1 sequence")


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


def build_sequence_dataset(images_by_class):
    samples = []
    rows = []

    for class_name in CLASS_NAMES:
        images = images_by_class[class_name]
        label = CLASS_TO_INDEX[class_name]

        if SEQ_MODE == "strip":
            candidates = [[path] for path in images]
        else:
            candidates = [
                images[start:start + PANELS_PER_SEQUENCE]
                for start in range(0, len(images) - PANELS_PER_SEQUENCE + 1, PANELS_PER_SEQUENCE)
            ]

        if len(candidates) < SEQUENCES_PER_CLASS:
            print(
                "WARNING:", class_name, "has only", len(candidates),
                "sequences available, expected", SEQUENCES_PER_CLASS, "."
            )
        elif len(candidates) > SEQUENCES_PER_CLASS:
            print(
                "NOTE:", class_name, "has", len(candidates), "candidate sequences; using the first",
                SEQUENCES_PER_CLASS, "in natural file order."
            )

        chosen = candidates[:SEQUENCES_PER_CLASS]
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

swin_processor = AutoImageProcessor.from_pretrained("microsoft/swin-tiny-patch4-window7-224")
swin_model = AutoModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224").to(DEVICE).eval()

roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
roberta_model = RobertaModel.from_pretrained("roberta-base").to(DEVICE).eval()

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()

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
    digest.update(f"{SEQ_MODE}|{PANEL_LAYOUT_USED}|{PANELS_PER_SEQUENCE}".encode())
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
    own_hits = sum(
        1 for i in indices if any(OWN_KEYWORD_REGEX[class_name].search(t) for t in features["texts"][i])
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
    print("\n===== Single-modality logistic-regression baselines (chance = 0.20) =====")
    print(baseline_df.round(4).to_string(index=False))
    if baseline_df["Test Accuracy"].max() >= 0.97:
        print(
            "NOTE: a simple linear model on frozen features already scores >= 97 %. "
            "The data is very easy to separate with simple features."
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


def train_one_epoch(model, loader, optimizer, criterion):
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
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, train_criterion)
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, eval_criterion)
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
            _, _, y_true, y_pred, y_prob = evaluate(model, test_loader, eval_criterion)
            _, _, tr_true, tr_pred, tr_prob = evaluate(model, train_eval_loader, eval_criterion)
            _, _, va_true, va_pred, va_prob = evaluate(model, val_loader, eval_criterion)
            intervention_df = None
            if use_moderator and not shuffle_train_labels and epoch == DETAIL_EPOCH:
                references = collect_reference_representations(model, train_eval_loader)
                intervention_df = intervention_analysis(model, test_loader, references)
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
                "fusion": torch.softmax(model.fusion_weights.detach().cpu(), dim=0).numpy(),
                "intervention": intervention_df,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "train_accuracy": train_acc
            }
            if epoch == DETAIL_EPOCH:
                detail_state = copy.deepcopy(model.state_dict())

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
confusion_pairs_df = pd.DataFrame(confusion_pair_rows).sort_values("Count", ascending=False)
print("\nMost frequent test-set confusions")
print(confusion_pairs_df.round(4).to_string(index=False))
confusion_pairs_df.to_excel(os.path.join(OUTPUT_DIR, "confusion_pairs_test.xlsx"), index=False)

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
    if max(row["Test Accuracy"] for row in control_rows) > 0.30:
        print("WARNING: well above chance with random labels, information is leaking into the test set.")
    else:
        print("Shuffled-label control is near chance (0.20), so the train/test pipeline itself is not leaking labels.")

print("\nAll results saved in:", OUTPUT_DIR)
print("Code completed successfully.")