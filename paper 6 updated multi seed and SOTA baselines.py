import os

os.system("pip install -q transformers timm pytesseract scikit-learn matplotlib pandas openpyxl")
os.system("apt-get -qq install -y tesseract-ocr > /dev/null 2>&1")

import re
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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    balanced_accuracy_score,
    roc_auc_score
)

DATA_ROOT = "/kaggle/input/datasets/manancuiet/dataset-paper-6"

CLASS_NAMES = ["happy", "sad", "neutral", "surprise", "angry"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
PANELS_PER_SEQUENCE = 3
SEQUENCES_PER_CLASS = 350

SEQUENCE_MODE = "auto"
PANEL_LAYOUT = "auto"

SEEDS = [42, 2024, 7, 99]
SCHEDULE_EPOCHS = 100
EVAL_EPOCH = 75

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
MIN_LR = 1e-6

TRAIN_PCT = 70
VAL_PCT = 15
USE_GROUP_SPLIT = True
DUPLICATE_THRESHOLD = 0.10

MASK_EMOTION_WORDS = True

USE_FEATURE_CACHE = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "/kaggle/working/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
FEATURE_CACHE = os.path.join(OUTPUT_DIR, "sequence_features_v4.pt")

SPLIT_NAMES = ["Validation"]
PROPOSED_NAME = "Proposed Moderator Model"

BASELINE_MODALITIES = {
    "Facial Only": ("facial",),
    "Background Only": ("background",),
    "Facial + Textual": ("facial", "textual"),
    "Facial + Background": ("facial", "background"),
    "Textual + Background": ("textual", "background"),
    "BiGRU-Attention Encoder Only": ("facial", "textual", "background")
}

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


set_seed(SEEDS[0])
print("Device:", DEVICE)
print("Seeds:", SEEDS)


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
        "Set PANEL_LAYOUT manually if the crops look wrong."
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
def swin_features(panels):
    swin_inputs = swin_processor(images=panels, return_tensors="pt").to(DEVICE)
    return swin_model(**swin_inputs).last_hidden_state.mean(dim=1).cpu()


@torch.no_grad()
def clip_features(panels):
    clip_inputs = clip_processor(images=panels, return_tensors="pt")
    pixel_values = clip_inputs["pixel_values"].to(DEVICE)
    vision_outputs = clip_model.vision_model(pixel_values=pixel_values)
    return clip_model.visual_projection(vision_outputs.pooler_output).cpu()


@torch.no_grad()
def extract_textual_features(texts_per_sequence, pooling, batch_size=64):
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
        hidden = roberta_model(**encoded).last_hidden_state
        if pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            attention_mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1.0)
        outputs.append(pooled.cpu())
    stacked = torch.cat(outputs, dim=0)
    return stacked.view(len(texts_per_sequence), PANELS_PER_SEQUENCE, -1)


def extract_visual_and_ocr(sample_list):
    facial_all, background_all = [], []
    texts_all, hashes_all, labels_all = [], [], []

    for image_paths, label in tqdm(sample_list):
        panels = load_panels(image_paths)

        facial_all.append(swin_features(panels))
        background_all.append(clip_features(panels))

        texts_all.append([extract_text_from_image(panel) for panel in panels])
        hashes_all.append(torch.from_numpy(np.stack([dhash_bits(panel) for panel in panels])))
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
        print("Feature cache was built for a different configuration; recomputing.")
        cache = None

if cache is None:
    print("\nExtracting panel-level features (Swin, CLIP, OCR) for", len(samples), "sequences...")
    cache = extract_visual_and_ocr(samples)
    cache["signature"] = SIGNATURE
    torch.save(cache, FEATURE_CACHE)


def mask_emotion_words(text):
    return ANY_KEYWORD_REGEX.sub("<mask>", text)


def encode_texts(texts_per_sequence, pooling):
    if MASK_EMOTION_WORDS:
        texts_per_sequence = [[mask_emotion_words(t) for t in seq] for seq in texts_per_sequence]
    return extract_textual_features(texts_per_sequence, pooling)


print("\nEncoding OCR text with RoBERTa...")
facial_clean = cache["facial"]
background_clean = cache["background"]
textual_clean = encode_texts(cache["texts"], "cls")

CLEAN_TENSORS = (facial_clean, textual_clean, background_clean)

ALL_LABELS_T = cache["labels"]
all_labels = ALL_LABELS_T.numpy()
all_texts = cache["texts"]

print("Facial feature tensor:", tuple(facial_clean.shape))
print("Textual feature tensor:", tuple(textual_clean.shape))
print("Background feature tensor:", tuple(background_clean.shape))

empty_text_panels = sum(1 for seq in all_texts for t in seq if t == "")
total_panels = len(all_labels) * PANELS_PER_SEQUENCE
print(
    "Panels with empty OCR text:", empty_text_panels,
    "of", total_panels, f"({100.0 * empty_text_panels / total_panels:.1f}%)"
)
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


duplicate_groups, within_dup_pairs, cross_dup_pairs = find_duplicate_groups(
    cache["hashes"].numpy(), all_labels, DUPLICATE_THRESHOLD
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

keyword_rows = []
for class_name in CLASS_NAMES:
    class_id = CLASS_TO_INDEX[class_name]
    indices = np.where(all_labels == class_id)[0]
    own_hits = sum(
        1 for i in indices if any(OWN_KEYWORD_REGEX[class_name].search(t) for t in all_texts[i])
    )
    any_hits = sum(
        1 for i in indices if any(ANY_KEYWORD_REGEX.search(t) for t in all_texts[i])
    )
    empty_all = sum(1 for i in indices if all(t == "" for t in all_texts[i]))
    keyword_rows.append({
        "Class": class_name,
        "Sequences": len(indices),
        "Text contains own-class word": own_hits,
        "Text contains any emotion word": any_hits,
        "All 3 panels have empty OCR": empty_all
    })
keyword_df = pd.DataFrame(keyword_rows)
print("\n===== OCR keyword check =====")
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


def make_loader(indices, tensors, shuffle, seed):
    facial_tensor, textual_tensor, background_tensor = tensors
    dataset = TensorDataset(
        facial_tensor[indices].float(),
        textual_tensor[indices].float(),
        background_tensor[indices].float(),
        ALL_LABELS_T[indices]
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


def drop_representation(representation, training, drop_p):
    if not training or drop_p <= 0:
        return representation
    keep = (torch.rand(representation.size(0), 1, device=representation.device) >= drop_p).float()
    return representation * keep


class ModeratorEmotionModel(nn.Module):
    def __init__(self, facial_dim, text_dim, background_dim, proj_dim, gru_hidden,
                 num_classes, dropout, noise_std, modality_drop_p):
        super().__init__()
        self.modality_drop_p = modality_drop_p
        feature_dim = 2 * gru_hidden

        self.facial_encoder = ModalityEncoder(facial_dim, proj_dim, gru_hidden, dropout, noise_std)
        self.text_encoder = ModalityEncoder(text_dim, proj_dim, gru_hidden, dropout, noise_std)
        self.background_encoder = ModalityEncoder(background_dim, proj_dim, gru_hidden, dropout, noise_std)

        self.moderator_ft = ModeratorBlock(feature_dim)
        self.moderator_fb = ModeratorBlock(feature_dim)

        self.fusion_weights = nn.Parameter(torch.ones(5))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, facial_seq, text_seq, background_seq):
        r_f, _ = self.facial_encoder(facial_seq)
        r_t, _ = self.text_encoder(text_seq)
        r_b, _ = self.background_encoder(background_seq)
        r_f = drop_representation(r_f, self.training, self.modality_drop_p)
        r_t = drop_representation(r_t, self.training, self.modality_drop_p)
        r_b = drop_representation(r_b, self.training, self.modality_drop_p)

        weights = torch.softmax(self.fusion_weights, dim=0)
        fused = weights[0] * r_f + weights[1] * r_t + weights[2] * r_b
        fused = fused + weights[3] * self.moderator_ft(r_f, r_t) + weights[4] * self.moderator_fb(r_f, r_b)
        return self.classifier(fused), weights


class BaselineEncoderModel(nn.Module):
    def __init__(self, dims, modalities, proj_dim, gru_hidden, num_classes,
                 dropout, noise_std, modality_drop_p):
        super().__init__()
        self.modalities = list(modalities)
        self.modality_drop_p = modality_drop_p if len(self.modalities) > 1 else 0.0
        feature_dim = 2 * gru_hidden

        self.encoders = nn.ModuleDict({
            name: ModalityEncoder(dims[name], proj_dim, gru_hidden, dropout, noise_std)
            for name in self.modalities
        })
        self.fusion_weights = nn.Parameter(torch.ones(len(self.modalities)))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, facial_seq, text_seq, background_seq):
        inputs = {"facial": facial_seq, "textual": text_seq, "background": background_seq}
        weights = torch.softmax(self.fusion_weights, dim=0)
        fused = 0.0
        for position, name in enumerate(self.modalities):
            representation, _ = self.encoders[name](inputs[name])
            representation = drop_representation(representation, self.training, self.modality_drop_p)
            fused = fused + weights[position] * representation
        return self.classifier(fused), weights


FEATURE_DIMS = {
    "facial": facial_clean.shape[-1],
    "textual": textual_clean.shape[-1],
    "background": background_clean.shape[-1]
}


def build_proposed():
    return ModeratorEmotionModel(
        facial_dim=FEATURE_DIMS["facial"],
        text_dim=FEATURE_DIMS["textual"],
        background_dim=FEATURE_DIMS["background"],
        proj_dim=PROJ_DIM,
        gru_hidden=GRU_HIDDEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        noise_std=FEATURE_NOISE_STD,
        modality_drop_p=MODALITY_DROP_P
    ).to(DEVICE)


def build_baseline(modalities):
    return BaselineEncoderModel(
        dims=FEATURE_DIMS,
        modalities=modalities,
        proj_dim=PROJ_DIM,
        gru_hidden=GRU_HIDDEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        noise_std=FEATURE_NOISE_STD,
        modality_drop_p=MODALITY_DROP_P
    ).to(DEVICE)


MODEL_BUILDERS = {PROPOSED_NAME: build_proposed}
for baseline_name, baseline_modalities in BASELINE_MODALITIES.items():
    MODEL_BUILDERS[baseline_name] = (lambda m=baseline_modalities: build_baseline(m))


TRAIN_CRITERION = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
EVAL_CRITERION = nn.CrossEntropyLoss()


def train_one_epoch(model, loader, optimizer):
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
        loss = TRAIN_CRITERION(logits, labels_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * labels_batch.size(0)
        total_count += labels_batch.size(0)
        correct += (logits.argmax(dim=1) == labels_batch).sum().item()

    return total_loss / total_count, correct / total_count


@torch.no_grad()
def evaluate(model, loader):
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
        loss = EVAL_CRITERION(logits, labels_batch)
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
    y_prob = y_prob.astype(np.float64)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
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


def evaluate_validation(model, loader):
    _, _, y_true, y_pred, y_prob = evaluate(model, loader)
    return compute_metrics(y_true, y_pred, y_prob), y_true, y_pred


def train_model(model, train_loader, val_loader, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=SCHEDULE_EPOCHS, eta_min=MIN_LR
    )
    history = []
    for epoch in range(1, EVAL_EPOCH + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader)
        scheduler.step()
        history.append({
            "Epoch": epoch,
            "Train Loss": train_loss,
            "Train Accuracy": train_acc,
            "Validation Loss": val_loss,
            "Validation Accuracy": val_acc
        })
    return pd.DataFrame(history)


def make_row(key_name, key_value, seed, metrics):
    row = {key_name: key_value, "Seed": seed, "Split": "Validation"}
    row.update(metrics)
    return row


ANALYSIS_SEED = random.SystemRandom().choice(SEEDS)
print("\nSeed randomly selected for SOTA baselines:", ANALYSIS_SEED)

multi_seed_rows = []
baseline_rows = []
history_frames = []
split_rows = []
confusion_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

start_time = time.time()

for seed in SEEDS:
    train_idx, val_idx, test_idx = stratified_group_split(all_labels, GROUP_IDS, seed)

    for split_name, split_indices in [("Train", train_idx), ("Validation", val_idx), ("Test", test_idx)]:
        class_counts = np.bincount(all_labels[split_indices], minlength=NUM_CLASSES)
        row = {"Seed": seed, "Split": split_name, "Sequences": len(split_indices)}
        for class_id, class_name in enumerate(CLASS_NAMES):
            row[class_name] = int(class_counts[class_id])
        split_rows.append(row)

    model_names = [PROPOSED_NAME]
    if seed == ANALYSIS_SEED:
        model_names += list(BASELINE_MODALITIES.keys())

    for model_name in model_names:
        set_seed(seed)
        model = MODEL_BUILDERS[model_name]()
        train_loader = make_loader(train_idx, CLEAN_TENSORS, True, seed)
        val_loader = make_loader(val_idx, CLEAN_TENSORS, False, seed)

        history = train_model(model, train_loader, val_loader, LR)
        history.insert(0, "Seed", seed)
        history.insert(0, "Model", model_name)
        history_frames.append(history)

        metrics, val_true, val_pred = evaluate_validation(model, val_loader)

        print(f"Seed {seed} | {model_name:30s} | Val Acc: {metrics['Accuracy']:.4f}")

        if model_name == PROPOSED_NAME:
            multi_seed_rows.append(make_row("Model", model_name, seed, metrics))
            confusion_total += confusion_matrix(val_true, val_pred, labels=list(range(NUM_CLASSES)))
        else:
            baseline_rows.append(make_row("Model", model_name, seed, metrics))

print(f"\nAll experiments finished in {(time.time() - start_time) / 60:.1f} minutes.")

split_table = pd.DataFrame(split_rows)
print("\nData splits per seed")
print(split_table.to_string(index=False))
split_table.to_excel(os.path.join(OUTPUT_DIR, "dataset_split_per_seed.xlsx"), index=False)

multi_seed_df = pd.DataFrame(multi_seed_rows)
baseline_df = pd.DataFrame(baseline_rows)
history_df = pd.concat(history_frames, ignore_index=True)
history_df.to_excel(os.path.join(OUTPUT_DIR, "training_history_all_models.xlsx"), index=False)


def print_heading(title):
    print("\n" + "=" * 90)
    print(title.upper())
    print("=" * 90)


print_heading(f"Multi Seed Experiment ({len(SEEDS)} seeds: {SEEDS}, {EVAL_EPOCH} epochs) - Validation")

per_seed_table = multi_seed_df.set_index("Seed")[METRIC_NAMES]
print("\nValidation metrics for every seed")
print(per_seed_table.round(4).to_string())

mean_series = per_seed_table.mean()
std_series = per_seed_table.std(ddof=1)
summary_table = pd.DataFrame({
    "Mean": mean_series,
    "Std": std_series,
    "Mean ± Std": mean_series.round(4).astype(str) + " ± " + std_series.round(4).astype(str)
})
print(f"\nMean ± std over {len(SEEDS)} seeds")
print(summary_table.to_string())

multi_seed_df.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_validation_all_seeds.xlsx"), index=False)
summary_table.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_validation_summary.xlsx"))

seed_labels = [str(s) for s in per_seed_table.index]
plt.figure(figsize=(8, 5))
bars = plt.bar(seed_labels + ["Mean"], list(per_seed_table["Accuracy"].values) + [mean_series["Accuracy"]],
               yerr=[0] * len(seed_labels) + [std_series["Accuracy"]], capsize=4)
for bar_item in bars:
    plt.text(
        bar_item.get_x() + bar_item.get_width() / 2,
        bar_item.get_height() + 0.005,
        f"{bar_item.get_height():.4f}",
        ha="center",
        va="bottom",
        fontsize=9
    )
plt.xlabel("Seed")
plt.ylabel("Validation Accuracy")
plt.ylim(0, 1.08)
plt.title(f"Validation Accuracy per Seed ({EVAL_EPOCH} epochs)")
plt.grid(True, axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "multi_seed_validation_accuracy.png"), dpi=300)
plt.show()

curve = history_df[history_df["Model"] == PROPOSED_NAME].groupby("Epoch")[
    ["Validation Accuracy"]
].agg(["mean", "std"])
plt.figure(figsize=(8, 5))
mean_curve = curve[("Validation Accuracy", "mean")].values
std_curve = curve[("Validation Accuracy", "std")].fillna(0).values
plt.plot(curve.index, mean_curve, label="Validation Accuracy")
plt.fill_between(curve.index, mean_curve - std_curve, mean_curve + std_curve, alpha=0.2)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Validation Accuracy Curve (mean ± std over {len(SEEDS)} seeds)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "multi_seed_accuracy_curve.png"), dpi=300)
plt.show()

confusion_df = pd.DataFrame(confusion_total, index=CLASS_NAMES, columns=CLASS_NAMES)
print(f"\nValidation confusion matrix summed over {len(SEEDS)} seeds")
print(confusion_df.to_string())
confusion_df.to_excel(os.path.join(OUTPUT_DIR, "multi_seed_confusion_matrix_summed.xlsx"))

print_heading(f"SOTA Baselines (single randomly selected seed: {ANALYSIS_SEED}) - Validation")
baseline_table = baseline_df.set_index("Model")[METRIC_NAMES]
print(f"\nSeed {ANALYSIS_SEED}, all validation metrics")
print(baseline_table.round(4).to_string())
baseline_df.to_excel(os.path.join(OUTPUT_DIR, f"sota_baselines_validation_seed{ANALYSIS_SEED}.xlsx"), index=False)

proposed_reference = multi_seed_df[multi_seed_df["Seed"] == ANALYSIS_SEED].set_index("Model")[METRIC_NAMES]
comparison_table = pd.concat([proposed_reference, baseline_table])
print("\nProposed model vs baselines, validation metrics")
print(comparison_table.round(4).to_string())
comparison_table.to_excel(os.path.join(OUTPUT_DIR, f"sota_comparison_validation_seed{ANALYSIS_SEED}.xlsx"))

names = list(comparison_table.index)
plt.figure(figsize=(max(7, 1.9 * len(names)), 5.8))
bars = plt.bar(names, comparison_table["Accuracy"].values)
for bar_item in bars:
    plt.text(
        bar_item.get_x() + bar_item.get_width() / 2,
        bar_item.get_height() + 0.005,
        f"{bar_item.get_height():.4f}",
        ha="center",
        va="bottom",
        fontsize=9
    )
plt.xticks(rotation=20, ha="right")
plt.ylabel("Validation Accuracy")
plt.ylim(0, 1.08)
plt.title(f"Proposed Model vs SOTA Baselines (seed {ANALYSIS_SEED}, {EVAL_EPOCH} epochs)")
plt.grid(True, axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sota_baselines_accuracy.png"), dpi=300)
plt.show()

print("\nAll results saved in:", OUTPUT_DIR)
print("Code completed successfully.")