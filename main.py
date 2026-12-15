# %% [markdown]
# # Лабораторная работа №2. Вариант 7
# **Датасет:** HowTo100M | Sports  
# **Задача:** Классификация подкатегорий внутри `Sports`  
# **Пайплайн:** Видео/аудио $\rightarrow$ Транскрибация с таймкодами (`Whisper`) $\rightarrow$ Предобученные эмбеддинги реплик (`all-MiniLM-L6-v2`, frozen) $\rightarrow$ `Transformer` с нуля (PyTorch) + `AttentionPooling` $\rightarrow$ Метрики, графики и анализ ошибок.

# %%
import os
import math
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

try:
    from IPython.display import display
except ImportError:
    display = print

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import whisper
from transformers import AutoTokenizer, AutoModel

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# ================= КОНФИГУРАЦИЯ =================
CONFIG = {
    "data_dir": "./data/HowTo100M_Sports",
    "transcripts_cache": "./cache/sports_transcripts.csv",
    "checkpoint_path": "./checkpoints/best_transformer.pt",
    "outputs_dir": "./outputs",

    # Whisper
    "whisper_model": "base" if torch.cuda.is_available() else "tiny",
    "min_words": 10,

    # Предобученная модель текстовых эмбеддингов (frozen, для сегментов речи Whisper)
    "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "max_segments": 64,   # максимум реплик на один ролик (равномерно по всей длине видео)
    "seg_max_tokens": 96, # максимум токенов внутри одной реплики Whisper

    # Компактный Transformer с нуля
    "d_model": 96,
    "n_heads": 4,
    "num_layers": 2,
    "d_ff": 192,
    "dropout": 0.25,

    # Обучение
    "batch_size": 16,
    "epochs": 50,
    "lr": 5e-4,
    "weight_decay": 1e-2,
    "test_size": 0.20,
    "val_size": 0.15,
    "min_samples_per_class": 20,  # отсеиваем недонабранные классы (например, Personal Fitness с ~15 видео)
}

os.makedirs("./cache", exist_ok=True)
os.makedirs("./checkpoints", exist_ok=True)
os.makedirs(CONFIG["outputs_dir"], exist_ok=True)

# %% [markdown]
# ## 1. Загрузка локальных файлов HowTo100M | Sports

# %%
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".wav", ".mp3", ".m4a"}


def collect_local_videos(data_dir: str) -> pd.DataFrame:
    root = Path(data_dir)
    records = []
    if not root.exists():
        return pd.DataFrame(columns=["video_id", "video_path", "subcategory"])

    for subcat_dir in sorted(root.iterdir()):
        if not subcat_dir.is_dir():
            continue
        subcat = subcat_dir.name
        for file_path in sorted(subcat_dir.rglob("*")):
            if file_path.suffix.lower() in VIDEO_EXTENSIONS:
                records.append({
                    "video_id": file_path.stem,
                    "video_path": str(file_path),
                    "subcategory": subcat,
                })
    return pd.DataFrame(records)


df_videos = collect_local_videos(CONFIG["data_dir"])
assert len(df_videos) > 0, (
    f"Файлы не найдены в {CONFIG['data_dir']}. "
    "Распакуйте HowTo100M_Sports.zip в ./data/."
)

print(f"Всего найдено файлов: {len(df_videos)}")
display(df_videos["subcategory"].value_counts().to_frame("Количество файлов"))

# %% [markdown]
# ## 2. Транскрибация видео через Whisper (кэш + сегменты с таймкодами) и EDA

# %%
def transcribe_videos_with_whisper(
    df_videos: pd.DataFrame,
    cache_csv: str,
    model_name: str = "base",
) -> pd.DataFrame:
    if Path(cache_csv).exists():
        df_cached = pd.read_csv(cache_csv)
        done_paths = set(df_cached["video_path"].tolist())
    else:
        df_cached = pd.DataFrame(
            columns=["video_id", "video_path", "subcategory", "text", "language", "segments_json"]
        )
        done_paths = set()

    todo = df_videos[~df_videos["video_path"].isin(done_paths)]
    if len(todo) == 0:
        print("Все транскрипты загружены из кэша:", cache_csv)
        return df_cached

    print(f"Транскрибируем {len(todo)} новых файлов моделью Whisper ({model_name})...")
    w_model = whisper.load_model(model_name, device=str(DEVICE))
    use_fp16 = DEVICE.type == "cuda"

    new_rows = []
    for _, row in tqdm(todo.iterrows(), total=len(todo), desc="Whisper transcription"):
        try:
            result = w_model.transcribe(row["video_path"], fp16=use_fp16, verbose=False)
            text = (result.get("text") or "").strip()
            lang = result.get("language", "unknown")
            segments = [
                {
                    "start": round(s["start"], 2),
                    "end": round(s["end"], 2),
                    "text": s["text"].strip(),
                }
                for s in result.get("segments", [])
                if s.get("text", "").strip()
            ]
        except Exception as exc:
            print(f"[WARN] Ошибка на {row['video_path']}: {exc}")
            text, lang, segments = "", "error", []

        new_rows.append({
            "video_id": row["video_id"],
            "video_path": row["video_path"],
            "subcategory": row["subcategory"],
            "text": text if text else "[no speech]",
            "language": lang,
            "segments_json": json.dumps(segments, ensure_ascii=False),
        })

    df_out = pd.concat([df_cached, pd.DataFrame(new_rows)], ignore_index=True)
    df_out.to_csv(cache_csv, index=False)
    print("Кэш транскриптов обновлён:", cache_csv)
    return df_out


df_data = transcribe_videos_with_whisper(
    df_videos,
    cache_csv=CONFIG["transcripts_cache"],
    model_name=CONFIG["whisper_model"],
)

df_data = df_data[df_data["video_path"].isin(set(df_videos["video_path"]))].copy()
df_data["text"] = df_data["text"].fillna("[no speech]").astype(str).str.strip()
df_data.loc[df_data["text"] == "", "text"] = "[no speech]"
df_data["word_count"] = df_data["text"].apply(lambda s: len(s.split()))

before_len = len(df_data)
df_data = df_data[
    (df_data["text"] != "[no speech]") & (df_data["word_count"] >= CONFIG["min_words"])
].reset_index(drop=True)
print(f"Отфильтровано роликов без речи (< {CONFIG['min_words']} слов): {before_len - len(df_data)}")

counts = df_data["subcategory"].value_counts()
valid_subcats = counts[counts >= CONFIG["min_samples_per_class"]].index
if len(valid_subcats) < len(counts):
    dropped = set(counts.index) - set(valid_subcats)
    print(f"[INFO] Исключены классы с < {CONFIG['min_samples_per_class']} примерами: {dropped}")
    df_data = df_data[df_data["subcategory"].isin(valid_subcats)].reset_index(drop=True)


def parse_segments(row, max_segments: int) -> list:
    segs = []
    raw = row.get("segments_json", "[]")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            segs = [s for s in parsed if isinstance(s, dict) and str(s.get("text", "")).strip()]
        except Exception:
            segs = []
    if not segs:
        words = str(row["text"]).split()
        segs = [
            {"start": 0.0, "end": 0.0, "text": " ".join(words[i:i + 20])}
            for i in range(0, len(words), 20)
        ]
    if len(segs) > max_segments:
        idx = np.linspace(0, len(segs) - 1, max_segments, dtype=int)
        segs = [segs[i] for i in idx]
    return segs


df_data["parsed_segments"] = df_data.apply(
    lambda r: parse_segments(r, CONFIG["max_segments"]), axis=1
)
df_data["num_segments"] = df_data["parsed_segments"].apply(len)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
order = df_data["subcategory"].value_counts().index

sns.countplot(data=df_data, y="subcategory", order=order, ax=axes[0], hue="subcategory", legend=False)
axes[0].set_title("Распределение видео по подкатегориям Sports")
axes[0].set_xlabel("Количество роликов")
axes[0].set_ylabel("Подкатегория")
for container in axes[0].containers:
    axes[0].bar_label(container, padding=3)

sns.boxplot(data=df_data, x="word_count", y="subcategory", order=order, ax=axes[1], hue="subcategory", legend=False)
axes[1].set_title("Длина Whisper-транскриптов по классам (в словах)")
axes[1].set_xlabel("Количество слов")
axes[1].set_ylabel("")

plt.tight_layout()
plt.savefig(Path(CONFIG["outputs_dir"]) / "eda_distribution.png", dpi=160)
plt.show()

display(
    df_data.groupby("subcategory")[["word_count", "num_segments"]]
    .agg(["count", "mean", "median"])
    .round(1)
)

# %% [markdown]
# ## 3. Извлечение предобученных эмбеддингов реплик (frozen) и разбиение данных

# %%
classes = sorted(df_data["subcategory"].unique())
label2id = {c: i for i, c in enumerate(classes)}
id2label = {i: c for c, i in label2id.items()}
df_data["label"] = df_data["subcategory"].map(label2id)
NUM_CLASSES = len(classes)

assert NUM_CLASSES >= 2, "Нужно минимум 2 подкатегории."

print(f"Извлекаем предобученные эмбеддинги сегментов ({CONFIG['embedding_model_name']})...")
emb_tokenizer = AutoTokenizer.from_pretrained(CONFIG["embedding_model_name"])
emb_model = AutoModel.from_pretrained(CONFIG["embedding_model_name"]).to(DEVICE)
emb_model.eval()
for p in emb_model.parameters():
    p.requires_grad = False


@torch.no_grad()
def encode_segment_texts(texts: list, batch_size: int = 64) -> torch.Tensor:
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch_t = texts[i:i + batch_size]
        enc = emb_tokenizer(
            batch_t,
            padding=True,
            truncation=True,
            max_length=CONFIG["seg_max_tokens"],
            return_tensors="pt",
        ).to(DEVICE)
        out = emb_model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = F.normalize(pooled, p=2, dim=-1)
        all_vecs.append(pooled.cpu())
    return torch.cat(all_vecs, dim=0)


# Кодируем все сегменты всех видео за один проход
flat_texts = []
lengths = []
for segs in df_data["parsed_segments"]:
    lengths.append(len(segs))
    flat_texts.extend([s["text"] for s in segs])

flat_embeddings = encode_segment_texts(flat_texts, batch_size=64)
EMB_DIM = flat_embeddings.size(-1)
del emb_model  # модель-энкодер больше не нужна, обучаем только наш Transformer с нуля

video_embeddings = []
cursor = 0
for ln in lengths:
    video_embeddings.append(flat_embeddings[cursor:cursor + ln])
    cursor += ln

df_data["seg_embeddings"] = video_embeddings
print(f"Готово! Эмбеддинги извлечены: {len(df_data)} видео, размерность сегмента = {EMB_DIM}")

# Стратифицированное разбиение на Train / Val / Test
df_train_val, df_test = train_test_split(
    df_data,
    test_size=CONFIG["test_size"],
    stratify=df_data["label"],
    random_state=42,
)
val_rel = CONFIG["val_size"] / (1.0 - CONFIG["test_size"])
df_train, df_val = train_test_split(
    df_train_val,
    test_size=val_rel,
    stratify=df_train_val["label"],
    random_state=42,
)

split_summary = pd.DataFrame({
    "Train": df_train["subcategory"].value_counts(),
    "Val": df_val["subcategory"].value_counts(),
    "Test": df_test["subcategory"].value_counts(),
    "Total": df_data["subcategory"].value_counts(),
}).fillna(0).astype(int)
display(split_summary)


class SegmentEmbeddingDataset(Dataset):
    def __init__(self, df: pd.DataFrame, max_segments: int, emb_dim: int):
        self.embs = df["seg_embeddings"].tolist()
        self.labels = df["label"].tolist()
        self.segments_meta = df["parsed_segments"].tolist()
        self.max_segments = max_segments
        self.emb_dim = emb_dim

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        seq = self.embs[idx]
        n = min(seq.size(0), self.max_segments)

        padded = torch.zeros(self.max_segments, self.emb_dim, dtype=torch.float32)
        mask = torch.zeros(self.max_segments, dtype=torch.long)
        padded[:n] = seq[:n]
        mask[:n] = 1

        return {
            "embeddings": padded,
            "attention_mask": mask,
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


train_ds = SegmentEmbeddingDataset(df_train, CONFIG["max_segments"], EMB_DIM)
val_ds = SegmentEmbeddingDataset(df_val, CONFIG["max_segments"], EMB_DIM)
test_ds = SegmentEmbeddingDataset(df_test, CONFIG["max_segments"], EMB_DIM)

train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False)
test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False)

# %% [markdown]
# ## 4. Архитектура Transformer с нуля (PyTorch) поверх последовательности реплик

# %%
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1, scale: float = 0.3):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.scale = scale
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.scale * self.pe[:, :x.size(1), :])


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None):
        B, L, _ = x.shape
        Q = self.w_q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

        attn_weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.proj_dropout(self.w_o(context)), attn_weights


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None):
        attn_out, attn_weights = self.self_attn(self.norm1(x), attention_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class AttentionPooling(nn.Module):
    """Обучаемое взвешивание сегментов речи: определяет наиболее информативные фрагменты видео."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor):
        scores = self.attn(x).squeeze(-1)  # (B, S)
        scores = scores.masked_fill(attention_mask == 0, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)  # (B, S)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, d_model)
        return pooled, weights


class CustomSegmentTransformerClassifier(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        d_model: int = 96,
        n_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 192,
        max_segments: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_proj = nn.Linear(emb_dim, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.pos_encoding = PositionalEncoding(
            d_model, max_len=max_segments, dropout=dropout, scale=0.3
        )

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.pooling = AttentionPooling(d_model)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, embeddings: torch.Tensor, attention_mask: torch.Tensor, return_weights: bool = False):
        x = self.emb_norm(self.input_proj(embeddings))
        x = self.pos_encoding(x)

        for layer in self.layers:
            x, _ = layer(x, attention_mask)

        x = self.final_norm(x)
        pooled, pool_weights = self.pooling(x, attention_mask)
        logits = self.classifier(pooled)
        return (logits, pool_weights) if return_weights else logits


model = CustomSegmentTransformerClassifier(
    emb_dim=EMB_DIM,
    num_classes=NUM_CLASSES,
    d_model=CONFIG["d_model"],
    n_heads=CONFIG["n_heads"],
    num_layers=CONFIG["num_layers"],
    d_ff=CONFIG["d_ff"],
    max_segments=CONFIG["max_segments"],
    dropout=CONFIG["dropout"],
).to(DEVICE)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Обучаемых с нуля параметров Transformer: {trainable_params:,}")

# %% [markdown]
# ## 5. Обучение и валидация модели

# %%
train_counts = df_train["label"].value_counts().sort_index().values
class_weights = torch.tensor(
    len(df_train) / (NUM_CLASSES * train_counts), dtype=torch.float, device=DEVICE
)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CONFIG["lr"],
    weight_decay=CONFIG["weight_decay"],
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=CONFIG["epochs"], eta_min=1e-5
)


def run_epoch(model, loader, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            embs = batch["embeddings"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            logits = model(embs, attention_mask)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            probs = torch.softmax(logits, dim=-1)
            all_preds.extend(probs.argmax(dim=-1).cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())

    avg_loss = total_loss / max(1, len(loader.dataset))
    acc = accuracy_score(all_targets, all_preds)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    return avg_loss, acc, f1_macro, np.array(all_targets), np.array(all_preds), np.array(all_probs)


history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": [], "lr": []}
best_val_f1 = -1.0
best_val_loss = float("inf")

for epoch in range(1, CONFIG["epochs"] + 1):
    tr_loss, tr_acc, _, _, _, _ = run_epoch(model, train_loader, optimizer)
    va_loss, va_acc, va_f1, _, _, _ = run_epoch(model, val_loader, optimizer=None)
    cur_lr = optimizer.param_groups[0]["lr"]
    scheduler.step()

    history["epoch"].append(epoch)
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)
    history["val_f1"].append(va_f1)
    history["lr"].append(cur_lr)

    if (va_f1 > best_val_f1) or (math.isclose(va_f1, best_val_f1) and va_loss < best_val_loss):
        best_val_f1 = va_f1
        best_val_loss = va_loss
        torch.save(model.state_dict(), CONFIG["checkpoint_path"])

    if epoch == 1 or epoch % 5 == 0 or epoch == CONFIG["epochs"]:
        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f}"
        )

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].plot(history["epoch"], history["train_loss"], label="Train Loss", linewidth=2)
axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss", linewidth=2)
axes[0].set_title("Функция потерь (Cross-Entropy)")
axes[0].set_xlabel("Эпоха")
axes[0].legend()

axes[1].plot(history["epoch"], history["train_acc"], label="Train Accuracy", linewidth=2)
axes[1].plot(history["epoch"], history["val_acc"], label="Val Accuracy", linewidth=2)
axes[1].plot(history["epoch"], history["val_f1"], label="Val F1-macro", linestyle="--", linewidth=2)
axes[1].set_title("Динамика Accuracy и F1-macro")
axes[1].set_xlabel("Эпоха")
axes[1].set_ylim(0, 1.05)
axes[1].legend()

axes[2].plot(history["epoch"], history["lr"], color="tab:purple", linewidth=2)
axes[2].set_title("Learning Rate (CosineAnnealing)")
axes[2].set_xlabel("Эпоха")

plt.tight_layout()
plt.savefig(Path(CONFIG["outputs_dir"]) / "training_curves.png", dpi=160)
plt.show()

# %% [markdown]
# ## 6. Итоговые метрики, таблицы и матрицы ошибок (Test Set)

# %%
def compute_top_k_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    top_k_preds = np.argsort(-y_prob, axis=1)[:, :k]
    return float(np.any(top_k_preds == y_true[:, None], axis=1).mean())


model.load_state_dict(torch.load(CONFIG["checkpoint_path"], map_location=DEVICE))
_, test_acc, _, y_true, y_pred, y_prob = run_epoch(model, test_loader, optimizer=None)

prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

summary_rows = [
    {"Метрика": "Accuracy", "Значение": test_acc},
    {"Метрика": "Precision (macro)", "Значение": prec_m},
    {"Метрика": "Recall (macro)", "Значение": rec_m},
    {"Метрика": "F1-score (macro)", "Значение": f1_m},
    {"Метрика": "F1-score (weighted)", "Значение": f1_w},
]
if NUM_CLASSES >= 3:
    summary_rows.append({"Метрика": "Top-2 Accuracy", "Значение": compute_top_k_accuracy(y_true, y_prob, 2)})
if NUM_CLASSES >= 4:
    summary_rows.append({"Метрика": "Top-3 Accuracy", "Значение": compute_top_k_accuracy(y_true, y_prob, 3)})

df_summary = pd.DataFrame(summary_rows)
df_summary["Значение"] = df_summary["Значение"].round(4)
df_summary.to_csv(Path(CONFIG["outputs_dir"]) / "summary_metrics.csv", index=False)
print("========== ИТОГОВЫЕ МЕТРИКИ (TEST) ==========")
display(df_summary)

prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
    y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
)
df_per_class = pd.DataFrame({
    "Класс": classes,
    "Precision": np.round(prec_c, 4),
    "Recall": np.round(rec_c, 4),
    "F1-score": np.round(f1_c, 4),
    "Support (Test)": sup_c,
})
df_per_class.to_csv(Path(CONFIG["outputs_dir"]) / "per_class_metrics.csv", index=False)
print("\nМетрики по классам:")
display(df_per_class)

df_melted = df_per_class.melt(
    id_vars=["Класс", "Support (Test)"],
    value_vars=["Precision", "Recall", "F1-score"],
    var_name="Метрика",
    value_name="Значение",
)
plt.figure(figsize=(10, 5))
ax = sns.barplot(data=df_melted, x="Класс", y="Значение", hue="Метрика")
ax.set_title("Качество классификации по подкатегориям Sports (Test)")
ax.set_ylim(0, 1.12)
plt.xticks(rotation=15, ha="right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=9, padding=2)
plt.tight_layout()
plt.savefig(Path(CONFIG["outputs_dir"]) / "per_class_metrics.png", dpi=160)
plt.show()

cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[0])
axes[0].set_title("Confusion Matrix (абсолютные числа)")
axes[0].set_xlabel("Предсказанный класс")
axes[0].set_ylabel("Истинный класс")
axes[0].tick_params(axis="x", rotation=20)

sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1,
            xticklabels=classes, yticklabels=classes, ax=axes[1])
axes[1].set_title("Confusion Matrix (нормированная по строкам)")
axes[1].set_xlabel("Предсказанный класс")
axes[1].set_ylabel("")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(Path(CONFIG["outputs_dir"]) / "confusion_matrix.png", dpi=160)
plt.show()

# %% [markdown]
# ## 7. Анализ ошибок и интерпретация внимания по сегментам видео

# %%
df_eval = df_test.reset_index(drop=True).copy()
df_eval["pred_label"] = y_pred
df_eval["pred_class"] = df_eval["pred_label"].map(id2label)
df_eval["confidence"] = y_prob.max(axis=1)
df_eval["is_correct"] = df_eval["label"] == df_eval["pred_label"]

errors = df_eval[~df_eval["is_correct"]].sort_values("confidence", ascending=False)
errors[["video_id", "subcategory", "pred_class", "confidence", "word_count", "text"]].to_csv(
    Path(CONFIG["outputs_dir"]) / "error_examples.csv", index=False
)

print(f"Всего ошибок: {len(errors)} из {len(df_eval)} ({len(errors)/max(1, len(df_eval))*100:.1f}%)")
if len(errors) > 0:
    display(errors[["video_id", "subcategory", "pred_class", "confidence", "word_count", "text"]].head(8))


def plot_attention_segments(sample_idx: int, top_n: int = 8) -> None:
    item = test_ds[sample_idx]
    embs = item["embeddings"].unsqueeze(0).to(DEVICE)
    mask = item["attention_mask"].unsqueeze(0).to(DEVICE)
    segs = test_ds.segments_meta[sample_idx]

    model.eval()
    with torch.no_grad():
        logits, pool_weights = model(embs, mask, return_weights=True)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    n_valid = min(len(segs), int(mask.sum().item()))
    weights = pool_weights.squeeze(0)[:n_valid].cpu().numpy()

    ranked = sorted(
        [
            (
                f"[{segs[i]['start']:.0f}s-{segs[i]['end']:.0f}s] {segs[i]['text'][:55]}...",
                float(weights[i]),
            )
            for i in range(n_valid)
        ],
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]

    if not ranked:
        return

    labels_txt, scores = zip(*ranked[::-1])
    true_cls = id2label[int(item["label"].item())]
    pred_cls = id2label[int(probs.argmax().item())]

    plt.figure(figsize=(11, 5))
    plt.barh(labels_txt, scores, color="steelblue")
    plt.title(
        f"Топ-{len(ranked)} фрагментов речи по весам AttentionPooling\n"
        f"True: {true_cls} | Pred: {pred_cls} (conf={probs.max().item():.2f})"
    )
    plt.xlabel("Вес внимания сегмента")
    plt.tight_layout()
    plt.savefig(Path(CONFIG["outputs_dir"]) / "attention_top_segments.png", dpi=160)
    plt.show()


correct_indices = df_eval.index[df_eval["is_correct"]].tolist()
sample_to_plot = correct_indices[0] if correct_indices else (0 if len(test_ds) > 0 else None)
if sample_to_plot is not None:
    plot_attention_segments(sample_to_plot)