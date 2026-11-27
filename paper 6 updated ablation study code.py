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
    matthews_corrcoef,
    balanced_accuracy_score,
    roc_auc_score
)

DATA_ROOT = "/kaggle/input/datasets/manancuiet/external-dataset"

CLASS_NAMES = ["happy", "sad", "neutral", "surprise", "angry"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
PANELS_PER_SEQUENCE = 3
SEQUENCES_PER_CLASS = 350

SEQUENCE_MODE = "auto"
PANEL_LAYOUT = "auto"

EPOCH_CHECKPOINTS = [75]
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
USE_FEATURE_CACHE = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "/kaggle/working/results"
ABLATION_DIR = os.path.join(OUTPUT_DIR, "ablation")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ABLATION_DIR, exist_ok=True)
FEATURE_CACHE = os.path.join(OUTPUT_DIR, "sequence_features_v2.pt")

ALL_MODALITIES = ("facial", "textual", "background")

ABLATION_CONFIGS = [
    {"name": "Without Facial", "modalities": ("textual", "background"), "use_ft": False, "use_fb": False, "use_bigru": True},
    {"name": "Without Textual", "modalities": ("facial", "background"), "use_ft": False, "use_fb": True, "use_bigru": True},
    {"name": "Without Background", "modalities": ("facial", "textual"), "use_ft": True, "use_fb": False, "use_bigru": True},
    {"name": "Without Facial + Textual", "modalities": ("background",), "use_ft": False, "use_fb": False, "use_bigru": True},
    {"name": "Without Facial + Background", "modalities": ("textual",), "use_ft": False, "use_fb": False, "use_bigru": True},
    {"name": "Without Textual + Background", "modalities": ("facial",), "use_ft": False, "use_fb": False, "use_bigru": True},
    {"name": "Without BiGRU-Attention Encoder", "modalities": ALL_MODALITIES, "use_ft": True, "use_fb": True, "use_bigru": False},
    {"name": "Without Facial-Textual Moderator", "modalities": ALL_MODALITIES, "use_ft": False, "use_fb": True, "use_bigru": True},
    {"name": "Without Facial-Background Moderator", "modalities": ALL_MODALITIES, "use_ft": True, "use_fb": False, "use_bigru": True},
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

CLASS_KEYWORDS = {
    "happy": r"happy|happiness|happily",
    "sad": r"sad|sadness|sadly",
    "neutral": r"neutral",
    "surprise": r"surprise|surprised|surprising",
    "angry": r"angry|anger|angrily",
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
    print(f"WARNING: median width/height ratio is {median_ratio:.2f}; the layout is ambiguous.")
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
            print("WARNING:", class_name, "has only", len(candidates), "sequences available, expected", SEQUENCES_PER_CLASS, ".")

        for paths in candidates[:SEQUENCES_PER_CLASS]:
            samples.append((paths, label))
    return samples


samples = build_sequence_dataset(class_images)

if len(samples) == 0:
    raise ValueError("No comic panel sequences found.")

print("Total sequences:", len(samples), "| Total panels:", len(samples) * PANELS_PER_SEQUENCE)

print("\nLoading pretrained models...")

swin_processor = AutoImageProcessor.from_pretrained("microsoft/swin-tiny-patch4-window7-224")
swin_model = AutoModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224").to(DEVICE).eval()

roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
roberta_model = RobertaModel.from_pretrained("roberta-base").to(DEVICE).eval()

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()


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
    "hashes": cache["hashes"]
}

all_labels = features["labels"].numpy()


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

    for i, j in zip(rows, cols):
        if labels[i] == labels[j]:
            root_i, root_j = find(i), find(j)
            if root_i != root_j:
                parent[root_j] = root_i

    return np.array([find(i) for i in range(n)])


duplicate_groups = find_duplicate_groups(features["hashes"].numpy(), all_labels, DUPLICATE_THRESHOLD)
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


def make_loader(indices, shuffle, seed):
    dataset = TensorDataset(
        features["facial"][indices].float(),
        features["textual"][indices].float(),
        features["background"][indices].float(),
        features["labels"][indices]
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
    def __init__(self, input_dim, proj_dim, gru_hidden, dropout, noise_std, use_bigru=True):
        super().__init__()
        self.noise_std = noise_std
        self.use_bigru = use_bigru
        self.norm = nn.LayerNorm(input_dim)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        feature_dim = 2 * gru_hidden
        if use_bigru:
            self.bigru = nn.GRU(
                input_size=proj_dim,
                hidden_size=gru_hidden,
                batch_first=True,
                bidirectional=True
            )
            self.attention = AdditiveAttention(feature_dim, gru_hidden)
        else:
            self.pool_projection = nn.Identity() if proj_dim == feature_dim else nn.Linear(proj_dim, feature_dim)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        x = self.projection(x)
        if self.use_bigru:
            h, _ = self.bigru(x)
            aggregated, _ = self.attention(h)
        else:
            aggregated = self.pool_projection(x.mean(dim=1))
        return self.output_dropout(aggregated)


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


class AblationEmotionModel(nn.Module):
    def __init__(self, input_dims, modalities, use_ft, use_fb, use_bigru,
                 proj_dim, gru_hidden, num_classes, dropout, noise_std, modality_drop_p):
        super().__init__()
        if use_ft and not ("facial" in modalities and "textual" in modalities):
            raise ValueError("Facial-Textual moderator needs facial and textual modalities.")
        if use_fb and not ("facial" in modalities and "background" in modalities):
            raise ValueError("Facial-Background moderator needs facial and background modalities.")

        self.modalities = tuple(modalities)
        self.use_ft = use_ft
        self.use_fb = use_fb
        self.modality_drop_p = modality_drop_p
        feature_dim = 2 * gru_hidden

        self.encoders = nn.ModuleDict({
            name: ModalityEncoder(input_dims[name], proj_dim, gru_hidden, dropout, noise_std, use_bigru)
            for name in self.modalities
        })

        if use_ft:
            self.moderator_ft = ModeratorBlock(feature_dim)
        if use_fb:
            self.moderator_fb = ModeratorBlock(feature_dim)

        self.fusion_weights = nn.Parameter(torch.ones(len(self.modalities) + int(use_ft) + int(use_fb)))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes)
        )

    def drop_modality(self, representation):
        if not self.training or self.modality_drop_p <= 0 or len(self.modalities) < 2:
            return representation
        keep = (torch.rand(representation.size(0), 1, device=representation.device)
                >= self.modality_drop_p).float()
        return representation * keep

    def forward(self, facial_seq, text_seq, background_seq):
        inputs = {"facial": facial_seq, "textual": text_seq, "background": background_seq}
        reps = {name: self.drop_modality(self.encoders[name](inputs[name])) for name in self.modalities}

        weights = torch.softmax(self.fusion_weights, dim=0)
        fused = 0
        position = 0
        for name in self.modalities:
            fused = fused + weights[position] * reps[name]
            position += 1

        if self.use_ft:
            fused = fused + weights[position] * self.moderator_ft(reps["facial"], reps["textual"])
            position += 1
        if self.use_fb:
            fused = fused + weights[position] * self.moderator_fb(reps["facial"], reps["background"])
            position += 1

        return self.classifier(fused)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    for facial_seq, text_seq, background_seq, labels_batch in loader:
        facial_seq = facial_seq.to(DEVICE)
        text_seq = text_seq.to(DEVICE)
        background_seq = background_seq.to(DEVICE)
        labels_batch = labels_batch.to(DEVICE)

        optimizer.zero_grad()
        logits = model(facial_seq, text_seq, background_seq)
        loss = criterion(logits, labels_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()


@torch.no_grad()
def predict(model, loader):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for facial_seq, text_seq, background_seq, labels_batch in loader:
        logits = model(facial_seq.to(DEVICE), text_seq.to(DEVICE), background_seq.to(DEVICE))
        probs = torch.softmax(logits, dim=1)
        y_true.append(labels_batch.numpy())
        y_pred.append(probs.argmax(dim=1).cpu().numpy())
        y_prob.append(probs.cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob)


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


def run_ablation_experiment(config, seed):
    set_seed(seed)

    train_idx, val_idx, test_idx = stratified_group_split(all_labels, GROUP_IDS, seed)

    train_loader = make_loader(train_idx, shuffle=True, seed=seed)
    train_eval_loader = make_loader(train_idx, shuffle=False, seed=seed)
    val_loader = make_loader(val_idx, shuffle=False, seed=seed)
    test_loader = make_loader(test_idx, shuffle=False, seed=seed)

    model = AblationEmotionModel(
        input_dims={
            "facial": features["facial"].shape[-1],
            "textual": features["textual"].shape[-1],
            "background": features["background"].shape[-1]
        },
        modalities=config["modalities"],
        use_ft=config["use_ft"],
        use_fb=config["use_fb"],
        use_bigru=config["use_bigru"],
        proj_dim=PROJ_DIM,
        gru_hidden=GRU_HIDDEN,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        noise_std=FEATURE_NOISE_STD,
        modality_drop_p=MODALITY_DROP_P
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=MIN_LR)
        if USE_COSINE_SCHEDULE else None
    )

    checkpoints = {}
    for epoch in range(1, TOTAL_EPOCHS + 1):
        train_one_epoch(model, train_loader, optimizer, criterion)
        if scheduler is not None:
            scheduler.step()

        if epoch in EPOCH_CHECKPOINTS:
            checkpoints[epoch] = {
                "Train": compute_metrics(*predict(model, train_eval_loader)),
                "Validation": compute_metrics(*predict(model, val_loader)),
                "Test": compute_metrics(*predict(model, test_loader))
            }

    return checkpoints


ablation_results = {}
start_time = time.time()

for config in ABLATION_CONFIGS:
    print(f"\nRunning ablation: {config['name']}")
    ablation_results[config["name"]] = run_ablation_experiment(config, SEED)

print(f"\nAblation finished in {(time.time() - start_time) / 60:.1f} minutes.")

long_rows = []
for config_name, checkpoints in ablation_results.items():
    for epoch, split_metrics in checkpoints.items():
        for split_name, metric_dict in split_metrics.items():
            row = {"Configuration": config_name, "Epochs": epoch, "Split": split_name}
            row.update(metric_dict)
            long_rows.append(row)

long_df = pd.DataFrame(long_rows)
long_df.to_excel(os.path.join(ABLATION_DIR, "ablation_all_metrics.xlsx"), index=False)

for epoch in EPOCH_CHECKPOINTS:
    epoch_df = long_df[long_df["Epochs"] == epoch]

    accuracy_table = epoch_df.pivot(index="Configuration", columns="Split", values="Accuracy")
    accuracy_table = accuracy_table.loc[[c["name"] for c in ABLATION_CONFIGS], ["Train", "Validation", "Test"]]
    accuracy_table.columns = ["Train Accuracy", "Validation Accuracy", "Test Accuracy"]
    print(f"\n===== Ablation: train / validation / test accuracy at {epoch} epochs (seed {SEED}) =====")
    print(accuracy_table.round(4).to_string())
    accuracy_table.to_excel(os.path.join(ABLATION_DIR, f"ablation_accuracy_epoch{epoch}.xlsx"))

    for split_name in ["Train", "Validation", "Test"]:
        split_df = epoch_df[epoch_df["Split"] == split_name].set_index("Configuration")[METRIC_NAMES]
        split_df = split_df.loc[[c["name"] for c in ABLATION_CONFIGS]]
        print(f"\n----- {split_name} metrics at {epoch} epochs -----")
        print(split_df.round(4).to_string())
        split_df.to_excel(os.path.join(ABLATION_DIR, f"ablation_{split_name.lower()}_metrics_epoch{epoch}.xlsx"))

detail_df = long_df[long_df["Epochs"] == DETAIL_EPOCH]
accuracy_detail = detail_df.pivot(index="Configuration", columns="Split", values="Accuracy")
accuracy_detail = accuracy_detail.loc[[c["name"] for c in ABLATION_CONFIGS], ["Train", "Validation", "Test"]]

positions = np.arange(len(accuracy_detail))
bar_width = 0.26
plt.figure(figsize=(13, 6))
for offset, split_name in zip([-bar_width, 0, bar_width], ["Train", "Validation", "Test"]):
    plt.bar(positions + offset, accuracy_detail[split_name].values, width=bar_width, label=split_name)
plt.xticks(positions, accuracy_detail.index, rotation=35, ha="right")
plt.ylabel("Accuracy")
plt.title(f"Ablation Study at {DETAIL_EPOCH} epochs (seed {SEED})")
plt.ylim(0, 1.08)
plt.legend()
plt.grid(True, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(ABLATION_DIR, "ablation_accuracy_bar.png"), dpi=300)
plt.show()

test_macro_f1 = long_df[long_df["Split"] == "Test"].pivot(
    index="Configuration", columns="Epochs", values="Macro F1-score"
).loc[[c["name"] for c in ABLATION_CONFIGS]]
test_accuracy_by_epoch = long_df[long_df["Split"] == "Test"].pivot(
    index="Configuration", columns="Epochs", values="Accuracy"
).loc[[c["name"] for c in ABLATION_CONFIGS]]
print("\n===== Test accuracy across checkpoints =====")
print(test_accuracy_by_epoch.round(4).to_string())
print("\n===== Test macro F1 across checkpoints =====")
print(test_macro_f1.round(4).to_string())
test_accuracy_by_epoch.to_excel(os.path.join(ABLATION_DIR, "ablation_test_accuracy_by_epoch.xlsx"))
test_macro_f1.to_excel(os.path.join(ABLATION_DIR, "ablation_test_macro_f1_by_epoch.xlsx"))

print("\nAll ablation results saved in:", ABLATION_DIR)
print("Code completed successfully.")