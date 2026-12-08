"""Build self-contained Colab Pro (L4 GPU, ~20-30 min) notebook:
`notebooks/01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb`

Compares on the exact same IU X-Ray dual-view split (1,945 Train / 417 Val / 418 Test, seed=42):
  1. PromptMRG Baseline (Jin et al., AAAI 2024):
       ResNet-101 (ImageNet, mean dual-view) + Cross-Modal CLIP Retrieval Memory
       + 14-Condition 4-State Diagnosis Classifier (logit-adjusted)
       + Diagnosis-Driven Prompt -> BERT-base Cross-Attention Decoder (standard CE + 4*L_cls)
  2. PromptMRG++ (Improved):
       (i)   TorchXRayVision DenseNet-121 (all) + 18 calibrated disease probabilities
       (ii)  Pathology-Guided Dual-View Gate (adaptive Frontal vs Lateral fusion)
       (iii) Polarity-Aware Entity-Assertion Loss (w_pos=3.0, w_neg=2.0, w_anat=1.5) + Val-Calib decoding

Evaluates BOTH on Unified Strict NLP + RadGraph-XL + BERTScore + RaTEScore + CheXbert-14/5 + Bootstrap 95% CI,
and auto-saves directly to `/content/drive/MyDrive/IUXray_PromptMRG/`.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks" / "01_PromptMRG_Baseline_vs_PromptMRGPlus_ColabL4.ipynb"


def make_cell(cell_type: str, source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def build():
    md_intro = """# Đồ án Môn học: Cải tiến **PromptMRG (AAAI 2024)** trên Tập IU X-Ray (`PromptMRG` vs `PromptMRG++`)

- **Bài báo gốc có mã nguồn chính chủ:** Jin et al., *"PromptMRG: Diagnosis-Driven Prompts for Medical Report Generation"*, **AAAI 2024** ([github.com/jhb86253817/PromptMRG](https://github.com/jhb86253817/PromptMRG)).
- **GPU khuyến nghị:** Google Colab Pro **L4 GPU** *(chạy trọn gói cả 2 nhánh + đầy đủ đánh giá ReXrank trong ~20–30 phút)*.
- **Lưu kết quả tự động vào Google Drive:** `/content/drive/MyDrive/IUXray_PromptMRG/`

### Hai nhánh đối chứng công bằng trên cùng 418 ca Test IU X-Ray (`seed=42`, 0% Data Leakage):
1. **`PromptMRG_Baseline` (AAAI 2024):** `ResNet-101` (ImageNet, gộp trung bình Frontal/Lateral) + Cross-Modal Retrieval Memory + `cls_head` 14 bệnh × 4 trạng thái (`[BLA]/[POS]/[NEG]/[UNC]` + logit adjustment) → **Diagnosis-Driven Prompt** → `BERT-base` Cross-Attention Decoder (`L_CE + 4·L_cls`).
2. **`PromptMRG_Plus` (Cải tiến đề xuất):**
   - **Cải tiến 1:** Thay `ResNet-101` ImageNet bằng **`TorchXRayVision DenseNet-121 (all)`** chuyên sâu X-quang ngực + nối trực tiếp **18 xác suất bệnh lý** vào nhánh phân loại.
   - **Cải tiến 2:** Thay gộp trung bình 2 góc chụp bằng **`Pathology-Guided Dual-View Gate`** ($\\alpha = \\sigma(W_g[p_f; p_l; |p_f - p_l|])$).
   - **Cải tiến 3:** Thay Cross-Entropy đồng đều bằng **`Polarity-Aware Entity-Assertion Loss`** (`w_pos=3.0`, `w_neg=2.0`, `w_anat=1.5`) + hiệu chuẩn độ dài trên tập Val.
"""

    c0_drive = r'''
# ================= Cell 0: Mount Google Drive =================
from pathlib import Path
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_BASE = Path("/content/drive/MyDrive/IUXray_PromptMRG")
    OUT_DIR = DRIVE_BASE / "results"
    ZIP_PATH = DRIVE_BASE / "iuxray_promptmrg_results.zip"
    print("Google Drive mounted! Results will auto-save to:", OUT_DIR, flush=True)
except Exception as e:
    OUT_DIR = Path("/content/iuxray_promptmrg_results")
    ZIP_PATH = Path("/content/iuxray_promptmrg_results.zip")
    print(f"Drive mount skipped ({e}); saving locally to:", OUT_DIR, flush=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
'''

    c1_setup = r'''
# ================= Cell 1: Install Dependencies & Download IU X-Ray =================
import os, sys, gc, re, csv, json, math, time, random, shutil, zipfile, subprocess
from collections import Counter, defaultdict
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
PIP_PKGS = [
    "transformers==4.46.3", "torchxrayvision", "nltk", "rouge-score", "radgraph",
    "huggingface-hub<1.0", "bert-score", "RaTEScore", "medspacy", "f1chexbert", "kagglehub"
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + PIP_PKGS, check=False)

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models
import torchvision.transforms as T
import nltk
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from transformers import (
    BertTokenizer, BertConfig, BertLMHeadModel,
    CLIPModel, CLIPProcessor,
)

for res in ["wordnet", "omw-1.4", "punkt"]:
    try: nltk.download(res, quiet=True)
    except Exception: pass

DEVICE = "cuda"
assert torch.cuda.is_available(), "Please select GPU runtime (L4/T4/A100) in Colab!"
USE_BF16 = torch.cuda.get_device_capability()[0] >= 8
print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB | bf16={USE_BF16}", flush=True)

SEED = 42
def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

seed_all(SEED)

import kagglehub
DATA_ROOT = Path(kagglehub.dataset_download("raddar/chest-xrays-indiana-university"))
print("IU X-Ray root:", DATA_ROOT, flush=True)
'''

    c2_cohort_labels = r'''
# ================= Cell 2: Build IU X-Ray Split + CheXbert 14-Condition Labels + CLIP Memory =================
CONDITIONS = [
    "enlarged cardiomediastinum", "cardiomegaly", "lung opacity", "lung lesion",
    "edema", "consolidation", "pneumonia", "atelectasis", "pneumothorax",
    "pleural effusion", "pleural other", "fracture", "support devices", "no finding",
]
STATE_TOKENS = ["[BLA]", "[POS]", "[NEG]", "[UNC]"]

def find_iu_xray_paths(root: Path):
    rep_csv = list(root.rglob("indiana_reports.csv"))[0]
    proj_csv = list(root.rglob("indiana_projections.csv"))[0]
    base_dir = rep_csv.parent
    img_dirs = [p for p in base_dir.rglob("images_normalized") if p.is_dir()]
    img_dir = img_dirs[0] if img_dirs else base_dir
    return rep_csv, proj_csv, img_dir

def clean_text(text):
    return " ".join(str(text).lower().split())

rep_csv, proj_csv, img_dir = find_iu_xray_paths(DATA_ROOT)
img_index = {p.stem: str(p) for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
with open(rep_csv, "rt", encoding="utf-8-sig", newline="") as f:
    reports = list(csv.DictReader(f))
uid_set = {r["uid"].strip() for r in reports}
by_uid = defaultdict(list)
with open(proj_csv, "rt", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        uid = row["uid"].strip()
        if uid in uid_set:
            by_uid[uid].append((Path(row["filename"].strip()).stem, row["projection"].strip().lower()))

RECORDS = []
for uid, row in sorted((r["uid"].strip(), r) for r in reports):
    if not (row.get("findings") or "").strip():
        continue
    pair = by_uid[uid]
    if len(pair) != 2:
        continue
    slots = {v: im for im, v in pair}
    if set(slots) != {"frontal", "lateral"}:
        continue
    if slots["frontal"] not in img_index or slots["lateral"] not in img_index:
        continue
    RECORDS.append({
        "id": uid, "subject_id": uid,
        "report": clean_text((row.get("findings") or "").strip() + " " + (row.get("impression") or "").strip()),
        "frontal_path": img_index[slots["frontal"]],
        "lateral_path": img_index[slots["lateral"]],
    })

groups = sorted({r["subject_id"] for r in RECORDS})
random.Random(SEED).shuffle(groups)
n_tr, n_va = int(0.7 * len(groups)), int(0.15 * len(groups))
smap = {g: ("train" if i < n_tr else "validate" if i < n_tr + n_va else "test") for i, g in enumerate(groups)}
for r in RECORDS:
    r["split"] = smap[r["subject_id"]]

TR_IDX = [i for i, r in enumerate(RECORDS) if r["split"] == "train"]
VA_IDX = [i for i, r in enumerate(RECORDS) if r["split"] == "validate"]
TE_IDX = [i for i, r in enumerate(RECORDS) if r["split"] == "test"]
print("IU X-Ray Cohort:", dict(Counter(r["split"] for r in RECORDS)), flush=True)

# 1. Extract 14-condition 4-state labels (0=BLA, 1=POS, 2=NEG, 3=UNC) for training PromptMRG's diagnosis head
#    Using Stanford CheXbert directly in batched GPU mode (exact labeler used in PromptMRG AAAI 2024)
from huggingface_hub import hf_hub_download
from transformers import BertModel
cache_path = Path("/root/.cache/chexbert/chexbert.pth")
if not cache_path.exists():
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hf_hub_download(repo_id="StanfordAIMI/RRG_scorers", filename="chexbert.pth"), cache_path)

class _CheXbertLabeler(nn.Module):
    def __init__(self, ckpt_path, device):
        super().__init__()
        self.device = device
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        cfg = BertConfig.from_pretrained("bert-base-uncased")
        self.bert = BertModel(cfg)
        h = self.bert.pooler.dense.in_features
        self.linear_heads = nn.ModuleList([nn.Linear(h, 4) for _ in range(13)] + [nn.Linear(h, 2)])
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        new_sd = {
            k.replace("module.bert.", "bert.").replace("module.linear_heads.", "linear_heads."): v
            for k, v in sd.items() if k != "module.bert.embeddings.position_ids" and k != "bert.embeddings.position_ids"
        }
        missing, _ = self.load_state_dict(new_sd, strict=False)
        assert not any("linear_heads" in k for k in missing), f"CheXbert weights failed to load: {missing[:5]}"
        self.to(device).eval()

    @torch.inference_mode()
    def predict_batch(self, texts, batch_size=64):
        preds = []
        for s in range(0, len(texts), batch_size):
            bt = [re.sub(r"\s+", " ", t.replace("\n", " ")).strip() for t in texts[s:s+batch_size]]
            enc = self.tokenizer(bt, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            cls = self.bert(**enc).last_hidden_state[:, 0, :]
            out = torch.stack([head(cls).argmax(dim=1) for head in self.linear_heads], dim=1)
            preds.append(out.cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.int64)

cb_labeler = _CheXbertLabeler(str(cache_path), DEVICE)
all_reports = [r["report"] for r in RECORDS]
CLS_LABELS = cb_labeler.predict_batch(all_reports, batch_size=64)
del cb_labeler; gc.collect(); torch.cuda.empty_cache()

# Base positive probabilities strictly on TR_IDX (for PromptMRG logit adjustment, zero leakage!)
tr_pos_rate = (CLS_LABELS[TR_IDX] == 1).mean(axis=0).astype(np.float32)
BASE_PROBS = np.clip(tr_pos_rate, 0.02, 0.98)
print("Train positive rates (14 conditions):", np.round(BASE_PROBS, 3), flush=True)

# 2. Extract Cross-Modal CLIP Retrieval Memory (top-K=16 nearest TRAIN report text embeddings per study)
@torch.inference_mode()
def build_clip_retrieval_memory(top_k=16):
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    # Encode all unique images
    up = sorted({r["frontal_path"] for r in RECORDS} | {r["lateral_path"] for r in RECORDS})
    im_emb = {}
    for s in range(0, len(up), 64):
        bp = up[s:s+64]
        inp = clip_p(images=[Image.open(p).convert("RGB") for p in bp], return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if USE_BF16 else torch.float16):
            e = F.normalize(clip_m.get_image_features(**inp).float(), dim=-1).cpu().numpy()
        for p, v in zip(bp, e): im_emb[p] = v
    study_im = np.stack([0.5 * (im_emb[r["frontal_path"]] + im_emb[r["lateral_path"]]) for r in RECORDS]).astype(np.float32)
    study_im = study_im / (np.linalg.norm(study_im, axis=-1, keepdims=True) + 1e-6)

    # Encode ONLY TRAIN reports as retrieval database (zero Val/Test leakage!)
    tr_txts = [RECORDS[i]["report"] for i in TR_IDX]
    tr_txt_embs = []
    for s in range(0, len(tr_txts), 64):
        inp = clip_p(text=tr_txts[s:s+64], padding=True, truncation=True, max_length=77, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if USE_BF16 else torch.float16):
            e = F.normalize(clip_m.get_text_features(**inp).float(), dim=-1).cpu().numpy()
        tr_txt_embs.append(e)
    tr_db = np.concatenate(tr_txt_embs, axis=0).astype(np.float32)  # [N_tr, 512]
    del clip_m; gc.collect(); torch.cuda.empty_cache()

    sims = study_im @ tr_db.T  # [N, N_tr]
    # Mask self-match for train items so training doesn't cheat with its own report!
    tr_pos_map = {idx: pos for pos, idx in enumerate(TR_IDX)}
    mem = np.zeros((len(RECORDS), top_k, 512), dtype=np.float32)
    for i in range(len(RECORDS)):
        row_s = sims[i].copy()
        if i in tr_pos_map:
            row_s[tr_pos_map[i]] = -1e9
        topk_idx = np.argpartition(-row_s, top_k)[:top_k]
        topk_idx = topk_idx[np.argsort(-row_s[topk_idx])]
        mem[i] = tr_db[topk_idx]
    print(f"CLIP Cross-Modal Retrieval Memory ready: {mem.shape}", flush=True)
    return mem

CLIP_MEM = build_clip_retrieval_memory(top_k=16)
'''

    c3_features = r'''
# ================= Cell 3: Extract Dual-View Visual Features (ResNet-101 vs TXRV DenseNet-121) =================
@torch.inference_mode()
def extract_resnet101_spatial():
    """Official PromptMRG visual backbone: ImageNet ResNet-101 -> [N, 2, 49, 2048] & avg [N, 2, 2048]."""
    m = tv_models.resnet101(weights=tv_models.ResNet101_Weights.IMAGENET1K_V1)
    backbone = nn.Sequential(*list(m.children())[:-2]).to(DEVICE).eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    up = sorted({r["frontal_path"] for r in RECORDS} | {r["lateral_path"] for r in RECORDS})
    p_sp, p_avg = {}, {}
    for s in range(0, len(up), 64):
        bp = up[s:s+64]
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in bp]).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if USE_BF16 else torch.float16):
            fm = backbone(x).float()                           # [B, 2048, 7, 7]
            sp = fm.flatten(2).transpose(1, 2)                 # [B, 49, 2048]
            avg = fm.mean(dim=(2, 3))                          # [B, 2048]
        for p, v1, v2 in zip(bp, sp.half().cpu().numpy(), avg.cpu().numpy()):
            p_sp[p] = v1; p_avg[p] = v2
    del backbone, m; gc.collect(); torch.cuda.empty_cache()
    # PromptMRG averages frontal & lateral embeddings
    sp_mean = np.stack([0.5 * (p_sp[r["frontal_path"]].astype(np.float32) + p_sp[r["lateral_path"]].astype(np.float32)) for r in RECORDS]).astype(np.float16)
    avg_mean = np.stack([0.5 * (p_avg[r["frontal_path"]] + p_avg[r["lateral_path"]]) for r in RECORDS]).astype(np.float32)
    print(f"ResNet-101 extracted: sp={sp_mean.shape}, avg={avg_mean.shape}", flush=True)
    return sp_mean, avg_mean

@torch.inference_mode()
def extract_txrv_dualview():
    """PromptMRG++ visual backbone: Frozen TorchXRayVision DenseNet-121 -> dual-view spatial [N, 2, 49, 1024] + 18 probs [N, 2, 18]."""
    import torchxrayvision as xrv
    m = xrv.models.DenseNet(weights="densenet121-res224-all").to(DEVICE).eval()
    up = sorted({r["frontal_path"] for r in RECORDS} | {r["lateral_path"] for r in RECORDS})
    p_sp, p_avg, p_pr = {}, {}, {}
    def load_xrv(path):
        im = Image.open(path).convert("L").resize((224, 224), Image.BILINEAR)
        arr = xrv.datasets.normalize(np.asarray(im, dtype=np.float32), 255.0)
        return torch.from_numpy(arr[None, :, :])
    for s in range(0, len(up), 64):
        bp = up[s:s+64]
        x = torch.stack([load_xrv(p) for p in bp]).to(DEVICE)
        fm = F.relu(m.features(x), inplace=False)              # [B, 1024, 7, 7]
        sp = fm.flatten(2).transpose(1, 2)                     # [B, 49, 1024]
        avg = F.adaptive_avg_pool2d(fm, (1, 1)).flatten(1)     # [B, 1024]
        pr = torch.sigmoid(m.classifier(avg))                  # [B, 18]
        for p, v1, v2, v3 in zip(bp, sp.half().cpu().numpy(), avg.cpu().numpy(), pr.cpu().numpy()):
            p_sp[p] = v1; p_avg[p] = v2; p_pr[p] = v3
    del m; gc.collect(); torch.cuda.empty_cache()
    sp_dv = np.stack([np.stack([p_sp[r["frontal_path"]], p_sp[r["lateral_path"]]], 0) for r in RECORDS])  # [N, 2, 49, 1024] fp16
    avg_dv = np.stack([np.stack([p_avg[r["frontal_path"]], p_avg[r["lateral_path"]]], 0) for r in RECORDS]).astype(np.float32)
    pr_dv = np.stack([np.stack([p_pr[r["frontal_path"]], p_pr[r["lateral_path"]]], 0) for r in RECORDS]).astype(np.float32)
    print(f"TXRV DenseNet-121 extracted: sp={sp_dv.shape}, avg={avg_dv.shape}, probs={pr_dv.shape}", flush=True)
    return sp_dv, avg_dv, pr_dv

RN_SP, RN_AVG = extract_resnet101_spatial()
TX_SP, TX_AVG, TX_PR = extract_txrv_dualview()
'''

    c4_models = r'''
# ================= Cell 4: PromptMRG (AAAI 2024) Baseline vs PromptMRG++ (Improved) =================
TOK = BertTokenizer.from_pretrained("bert-base-uncased")
TOK.add_special_tokens({"bos_token": "[DEC]"})
TOK.add_tokens(STATE_TOKENS)

CLINICAL_PATTERNS = {
    "pneumothorax": r"\bpneumothorax(?:es)?\b",
    "pleural_effusion": r"\b(?:pleural\s+)?effusion(?:s)?\b",
    "cardiomegaly": r"\b(?:cardiomegaly|enlarged\s+heart|heart\s+size\s+(?:is\s+)?(?:mildly|moderately|markedly)?\s*enlarged|cardiomediastinal\s+silhouette\s+is\s+enlarged)\b",
    "edema": r"\b(?:pulmonary\s+)?edema\b",
    "consolidation": r"\bconsolidation(?:s)?\b",
    "atelectasis": r"\batelectasis\b",
    "infiltrate": r"\binfiltrate(?:s)?\b",
    "opacity": r"\bopacit(?:y|ies)\b",
    "pneumonia": r"\bpneumonia\b",
    "nodule": r"\bnodule(?:s)?\b",
    "mass": r"\bmass(?:es)?\b",
    "emphysema": r"\b(?:emphysema|hyperinflation|hyperinflated|copd)\b",
    "fracture": r"\bfracture(?:s)?\b",
}
NEG_CUE_RE = re.compile(r"\b(?:no|without|absent|free\s+of|negative\s+for|ruled\s+out|resolved|no\s+evidence\s+of)\b")
EXTRA_CLIN_STEMS = {
    "effusion", "atelectasis", "pleural", "pneumothorax", "edema", "cardiomegaly", "consolidation",
    "opacity", "infiltrate", "pneumonia", "heart", "lung", "lungs", "lobe", "basilar", "bilateral",
    "left", "right", "mediastinal", "hilar", "pulmonary", "nodule", "mass", "fracture", "enlarged",
}
NEG_WORDS = {"no", "without", "absent", "negative", "free", "resolved", "unremarkable", "normal", "clear"}

def build_prompt_string(state_ids_14):
    """Exact PromptMRG diagnosis-driven prompt string: 14 condition state tokens."""
    return " ".join(STATE_TOKENS[int(s)] for s in state_ids_14) + " "

def build_polarity_weights_for_bert(prompt_str, report_str, tok, max_len=140, w_pos=3.0, w_neg=2.0, w_anat=1.5):
    full = prompt_str + report_str
    enc = tok(full, truncation=True, max_length=max_len, add_special_tokens=True)
    ids = enc["input_ids"]
    ids[0] = tok.bos_token_id
    p_len = len(tok(prompt_str, add_special_tokens=True)["input_ids"]) - 1
    weights = [1.0] * len(ids)

    pos_spans = set()
    for cl in re.split(r"([.;\n]+)", report_str.lower()):
        for pat in CLINICAL_PATTERNS.values():
            for m in re.finditer(pat, cl):
                if not NEG_CUE_RE.search(cl[max(0, m.start() - 45):m.start()]):
                    for w in re.findall(r"[a-z]+", m.group(0)):
                        if len(w) >= 3: pos_spans.add(w)

    for idx in range(p_len, len(ids)):
        piece = re.sub(r"[^a-z]+", "", tok.decode([ids[idx]], skip_special_tokens=True).strip().lower())
        if not piece: continue
        if piece in pos_spans or any(p in piece for p in pos_spans if len(p) >= 5):
            weights[idx] = float(w_pos)
        elif piece in NEG_WORDS:
            weights[idx] = float(w_neg)
        elif piece in EXTRA_CLIN_STEMS:
            weights[idx] = float(w_anat)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(weights, dtype=torch.float32), p_len

class CrossAttnBertLMHeadModel(BertLMHeadModel):
    """BertLMHeadModel subclass that forwards and beam-expands encoder_hidden_states during .generate()."""
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, use_cache=True, **model_kwargs):
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, attention_mask=attention_mask, use_cache=use_cache, **model_kwargs
        )
        enc_h = model_kwargs.get("encoder_hidden_states")
        enc_m = model_kwargs.get("encoder_attention_mask")
        if enc_h is not None:
            if enc_h.size(0) != inputs["input_ids"].size(0):
                rep = inputs["input_ids"].size(0) // enc_h.size(0)
                enc_h = enc_h.repeat_interleave(rep, dim=0)
                if enc_m is not None:
                    enc_m = enc_m.repeat_interleave(rep, dim=0)
            inputs["encoder_hidden_states"] = enc_h
            if enc_m is not None:
                inputs["encoder_attention_mask"] = enc_m
        return inputs

class PromptMRGModel(nn.Module):
    """Unified implementation of:
      - mode='baseline': Official PromptMRG (ResNet-101 avg + Cross-Modal Memory + 14x4 cls_head + BERT-base)
      - mode='plus':     PromptMRG++ (TXRV DenseNet-121 + Pathology-Guided Dual-View Gate + 18-Prob cls_head + Polarity Loss)
    """
    def __init__(self, tok, mode="baseline", vis_dim=2048):
        super().__init__()
        self.tok = tok
        self.mode = mode
        self.vis_dim = vis_dim

        # Cross-Modal Retrieval Memory Transformer (PromptMRG AAAI 2024)
        enc_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=1024, dropout=0.1, batch_first=True)
        self.mem_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.mem_attn = nn.MultiheadAttention(512, num_heads=8, dropout=0.1, batch_first=True)
        self.vis_proj = nn.Linear(vis_dim, 512)

        if mode == "plus":
            # Improvement 2: Pathology-Guided Dual-View Gate alpha = sigmoid(W_g([p_f; p_l; |p_f - p_l|]))
            self.dv_gate = nn.Sequential(
                nn.LayerNorm(18 * 3), nn.Linear(18 * 3, 128), nn.GELU(),
                nn.Linear(128, vis_dim), nn.Sigmoid(),
            )
            cls_in = vis_dim + 512 + 36  # append frontal+lateral 18 TXRV probs directly
        else:
            cls_in = vis_dim + 512

        self.cls_head = nn.Linear(cls_in, 14 * 4)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.constant_(self.cls_head.bias, 0.0)

        cfg = BertConfig.from_pretrained("bert-base-uncased")
        cfg.is_decoder = True
        cfg.add_cross_attention = True
        self.enc_proj = nn.Linear(vis_dim, cfg.hidden_size)
        self.decoder = CrossAttnBertLMHeadModel.from_pretrained("bert-base-uncased", config=cfg)
        self.decoder.resize_token_embeddings(len(tok))
        self.register_buffer("base_probs_log", torch.log(torch.tensor(BASE_PROBS, dtype=torch.float32)))

    def encode_visual(self, sp_in, avg_in, probs_in=None):
        if self.mode == "plus":
            pf, pl = probs_in[:, 0, :], probs_in[:, 1, :]
            alpha = self.dv_gate(torch.cat([pf, pl, torch.abs(pf - pl)], dim=-1))  # [B, D]
            sp_fused = alpha.unsqueeze(1) * sp_in[:, 0] + (1.0 - alpha).unsqueeze(1) * sp_in[:, 1]
            avg_fused = alpha * avg_in[:, 0] + (1.0 - alpha) * avg_in[:, 1]
            return sp_fused, avg_fused, torch.cat([pf, pl], dim=-1)
        return sp_in, avg_in, None

    def predict_diagnosis(self, avg_fused, clip_mem, extra_probs=None, apply_logit_adj=True):
        mem_h = self.mem_enc(clip_mem)                                  # [B, K, 512]
        q = self.vis_proj(avg_fused).unsqueeze(1)                       # [B, 1, 512]
        hs, _ = self.mem_attn(q, mem_h, mem_h)                          # [B, 1, 512]
        feats = [avg_fused, hs.squeeze(1)]
        if extra_probs is not None:
            feats.append(extra_probs)
        logits = self.cls_head(torch.cat(feats, dim=-1)).view(-1, 4, 14)  # [B, 4, 14]
        # Exact PromptMRG (AAAI 2024): apply logit adjustment ONLY during training, NOT at inference!
        if apply_logit_adj:
            logits = logits.clone()
            logits[:, 1, :] = logits[:, 1, :] + self.base_probs_log.view(1, -1)
        return logits

    def forward(self, sp_in, avg_in, clip_mem, input_ids, attn_mask, labels, cls_labels, pos_weights=None, probs_in=None):
        sp_f, avg_f, extra_p = self.encode_visual(sp_in, avg_in, probs_in)
        cls_logits = self.predict_diagnosis(avg_f, clip_mem, extra_p, apply_logit_adj=True)
        loss_cls = F.cross_entropy(cls_logits, cls_labels)

        enc_h = self.enc_proj(sp_f)
        enc_att = torch.ones(enc_h.size()[:-1], device=enc_h.device, dtype=torch.long)
        out = self.decoder(
            input_ids=input_ids, attention_mask=attn_mask,
            encoder_hidden_states=enc_h, encoder_attention_mask=enc_att,
            return_dict=True,
        )
        # Shift logits & labels for causal LM
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        if pos_weights is not None and self.mode == "plus":
            raw = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100, reduction="none")
            sw = pos_weights[:, 1:].contiguous().view(-1) * (shift_labels.view(-1) != -100).float()
            loss_lm = (raw * sw).sum() / sw.sum().clamp(min=1e-6)
        else:
            loss_lm = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return loss_lm, loss_cls

    @torch.inference_mode()
    def generate_reports(self, sp_in, avg_in, clip_mem, probs_in=None, num_beams=3, max_new_tokens=110, min_new_tokens=0, lp=1.0, nrep=0):
        sp_f, avg_f, extra_p = self.encode_visual(sp_in, avg_in, probs_in)
        cls_logits = self.predict_diagnosis(avg_f, clip_mem, extra_p, apply_logit_adj=False)
        pred_states = cls_logits.argmax(dim=1).cpu().numpy()  # [B, 14]
        prompts = [build_prompt_string(st) for st in pred_states]
        enc = self.tok(prompts, padding=True, return_tensors="pt").to(sp_f.device)
        enc.input_ids[:, 0] = self.tok.bos_token_id
        # Strip trailing [SEP] from prompt
        prompt_ids = enc.input_ids[:, :-1]
        prompt_att = enc.attention_mask[:, :-1]
        enc_h = self.enc_proj(sp_f)
        enc_att = torch.ones(enc_h.size()[:-1], device=enc_h.device, dtype=torch.long)
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out_ids = self.decoder.generate(
                input_ids=prompt_ids, attention_mask=prompt_att,
                encoder_hidden_states=enc_h, encoder_attention_mask=enc_att,
                num_beams=num_beams, do_sample=False, max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens, length_penalty=lp, no_repeat_ngram_size=nrep,
                eos_token_id=self.tok.sep_token_id, pad_token_id=self.tok.pad_token_id,
            )
        gen_only = out_ids[:, prompt_ids.size(1):]
        return [" ".join(t.lower().split()) for t in self.tok.batch_decode(gen_only, skip_special_tokens=True)]
'''

    c5_train_eval = r'''
# ================= Cell 5: Train & Compare PromptMRG (AAAI 2024) vs PromptMRG++ (Improved) =================
STRICT_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
def strict_words(t): return STRICT_WORD_RE.findall(" ".join(str(t).lower().split()))

def score_strict(refs, hyps):
    from rouge_score import rouge_scorer
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    ref_toks = [[strict_words(r)] for r in refs]; hyp_toks = [strict_words(h) for h in hyps]
    rlen = sum(len(r[0]) for r in ref_toks); hlen = sum(len(h) for h in hyp_toks)
    bp = 1.0 if hlen >= rlen else math.exp(1.0 - rlen / max(1, hlen))
    return {
        "BLEU-1": float(corpus_bleu(ref_toks, hyp_toks, weights=(1, 0, 0, 0))),
        "BLEU-2": float(corpus_bleu(ref_toks, hyp_toks, weights=(0.5, 0.5, 0, 0))),
        "BLEU-3": float(corpus_bleu(ref_toks, hyp_toks, weights=(1/3, 1/3, 1/3, 0))),
        "BLEU-4": float(corpus_bleu(ref_toks, hyp_toks, weights=(0.25, 0.25, 0.25, 0.25))),
        "ROUGE-L": float(np.mean([rs.score(r, h)["rougeL"].fmeasure if h.strip() else 0.0 for r, h in zip(refs, hyps)])),
        "METEOR": float(np.mean([meteor_score(r, h) if h else 0.0 for r, h in zip(ref_toks, hyp_toks)])),
        "Unique": len(set(hyps)), "AvgWords": float(np.mean([len(h) for h in hyp_toks])), "BP": float(bp),
    }

def score_radgraph(refs, hyps):
    from radgraph import F1RadGraph
    safe_hyps = [h if h.strip() else "." for h in hyps]
    sc = F1RadGraph(reward_level="all", model_type="radgraph-xl")
    _, per_r, _, _ = sc(hyps=safe_hyps, refs=refs)
    res = {
        "RG_E": float(np.mean(per_r[0])), "RG_ER": float(np.mean(per_r[1])), "RG_ER_bar": float(np.mean(per_r[2])),
        "per_sample_RG_E": [float(x) for x in per_r[0]],
        "per_sample_RG_ER": [float(x) for x in per_r[1]],
        "per_sample_RG_ER_bar": [float(x) for x in per_r[2]],
    }
    del sc; gc.collect(); torch.cuda.empty_cache()
    return res

def paired_bootstrap_ci(a, b, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    p = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return {"delta": round(float(diff.mean()), 4), "ci95_low": round(float(np.percentile(means, 2.5)), 4),
            "ci95_high": round(float(np.percentile(means, 97.5)), 4), "p_value": round(min(p, 1.0), 4)}

class PMRGDataset(Dataset):
    def __init__(self, idxs, sp_arr, avg_arr, mem_arr, cls_arr, pr_arr=None):
        self.idxs, self.sp, self.avg, self.mem, self.cls, self.pr = idxs, sp_arr, avg_arr, mem_arr, cls_arr, pr_arr
        self.items = []
        for idx in idxs:
            p_str = build_prompt_string(cls_arr[idx])
            ids, ws, p_len = build_polarity_weights_for_bert(p_str, RECORDS[idx]["report"], TOK)
            self.items.append((idx, ids, ws, p_len))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        idx, ids, ws, p_len = self.items[i]
        return (
            self.sp[idx].astype(np.float32), self.avg[idx], self.mem[idx],
            ids, ws, p_len, self.cls[idx],
            self.pr[idx] if self.pr is not None else np.zeros((2, 18), dtype=np.float32),
        )

def collate_pmrg(batch):
    sps, avgs, mems, id_l, w_l, plens, clss, prs = zip(*batch)
    pad_id = TOK.pad_token_id
    max_l = max(len(x) for x in id_l)
    inp = torch.full((len(id_l), max_l), pad_id, dtype=torch.long)
    att = torch.zeros((len(id_l), max_l), dtype=torch.long)
    lab = torch.full((len(id_l), max_l), -100, dtype=torch.long)
    pws = torch.zeros((len(id_l), max_l), dtype=torch.float32)
    for i, (ids, ws, pl) in enumerate(zip(id_l, w_l, plens)):
        L = len(ids)
        inp[i, :L] = ids; att[i, :L] = 1
        lab[i, pl:L] = ids[pl:L]   # mask prompt tokens from LM loss (exact PromptMRG)
        pws[i, :L] = ws
    return (
        torch.from_numpy(np.stack(sps, 0)).float(),
        torch.from_numpy(np.stack(avgs, 0)).float(),
        torch.from_numpy(np.stack(mems, 0)).float(),
        inp, att, lab, torch.from_numpy(np.stack(clss, 0)).long(), pws,
        torch.from_numpy(np.stack(prs, 0)).float(),
    )

def run_arm(tag, mode, sp_arr, avg_arr, pr_arr=None, epochs=18):
    seed_all(SEED)
    vis_dim = sp_arr.shape[-1]
    model = PromptMRGModel(TOK, mode=mode, vis_dim=vis_dim).to(DEVICE)
    tr_loader = DataLoader(PMRGDataset(TR_IDX, sp_arr, avg_arr, CLIP_MEM, CLS_LABELS, pr_arr), batch_size=16, shuffle=True, collate_fn=collate_pmrg)
    va_loader = DataLoader(PMRGDataset(VA_IDX, sp_arr, avg_arr, CLIP_MEM, CLS_LABELS, pr_arr), batch_size=32, shuffle=False, collate_fn=collate_pmrg)

    # Differential LR: 5e-5 for pretrained BERT, 2e-4 for newly initialized cross-attention/projection/cls/gate layers
    bert_params, new_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith("decoder.") and "crossattention" not in name:
            bert_params.append(p)
        else:
            new_params.append(p)
    opt = torch.optim.AdamW([
        {"params": bert_params, "lr": 5e-5},
        {"params": new_params, "lr": 2e-4},
    ], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
    use_native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_native_bf16)
    best_val, best_state, bad = float("inf"), None, 0

    for ep in range(1, epochs + 1):
        model.train()
        for sp, avg, mem, inp, att, lab, clsl, pws, pr in tr_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lm_l, cls_l = model(sp.to(DEVICE), avg.to(DEVICE), mem.to(DEVICE), inp.to(DEVICE), att.to(DEVICE),
                                    lab.to(DEVICE), clsl.to(DEVICE), pos_weights=pws.to(DEVICE),
                                    probs_in=pr.to(DEVICE) if mode == "plus" else None)
                loss = lm_l + 4.0 * cls_l
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval(); vs_lm, vs_cls, nb = 0.0, 0.0, 0
        with torch.inference_mode():
            for sp, avg, mem, inp, att, lab, clsl, _, pr in va_loader:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lm_l, cls_l = model(sp.to(DEVICE), avg.to(DEVICE), mem.to(DEVICE), inp.to(DEVICE), att.to(DEVICE),
                                        lab.to(DEVICE), clsl.to(DEVICE), pos_weights=None,
                                        probs_in=pr.to(DEVICE) if mode == "plus" else None)
                vs_lm += float(lm_l.item()); vs_cls += float(cls_l.item()); nb += 1
        vn_lm = vs_lm / max(1, nb); vn_cls = vs_cls / max(1, nb)
        vn = vn_lm + 0.25 * vn_cls
        if vn < best_val - 1e-4:
            best_val, bad = vn, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"[{tag}] Ep {ep:02d} | val_lm={vn_lm:.4f} | val_cls={vn_cls:.4f} | best={best_val:.4f}", flush=True)
        if bad >= 5: break

    model.load_state_dict(best_state); model.eval()

    # Val-calibrated decoding for PromptMRG++ (strictly on Val!)
    best_min, best_lp, best_nrep = 0, 1.0, 0
    if mode == "plus":
        va_sub = VA_IDX[:150]; va_refs = [RECORDS[i]["report"] for i in va_sub]
        best_sc = -1.0
        for mn, lp_v, nr in [(0, 1.0, 0), (32, 1.3, 3), (42, 1.5, 3)]:
            vp = []
            for s in range(0, len(va_sub), 16):
                idx_b = va_sub[s:s+16]
                vp.extend(model.generate_reports(
                    torch.from_numpy(sp_arr[idx_b].astype(np.float32)).to(DEVICE),
                    torch.from_numpy(avg_arr[idx_b]).to(DEVICE),
                    torch.from_numpy(CLIP_MEM[idx_b]).to(DEVICE),
                    probs_in=torch.from_numpy(pr_arr[idx_b]).to(DEVICE),
                    min_new_tokens=mn, lp=lp_v, nrep=nr,
                ))
            vm = score_strict(va_refs, vp)
            sc = vm["BLEU-4"] + 0.5 * vm["ROUGE-L"] + 0.3 * vm["METEOR"]
            if sc > best_sc:
                best_sc, best_min, best_lp, best_nrep = sc, mn, lp_v, nr
        print(f"[{tag}] Val-Calib decoding: min={best_min}, lp={best_lp}, nrep={best_nrep}", flush=True)

    # Test evaluation on all 418 test studies
    te_refs = [RECORDS[i]["report"] for i in TE_IDX]; te_ids = [RECORDS[i]["id"] for i in TE_IDX]
    preds = []
    for s in range(0, len(TE_IDX), 16):
        idx_b = TE_IDX[s:s+16]
        preds.extend(model.generate_reports(
            torch.from_numpy(sp_arr[idx_b].astype(np.float32)).to(DEVICE),
            torch.from_numpy(avg_arr[idx_b]).to(DEVICE),
            torch.from_numpy(CLIP_MEM[idx_b]).to(DEVICE),
            probs_in=torch.from_numpy(pr_arr[idx_b]).to(DEVICE) if mode == "plus" else None,
            min_new_tokens=best_min, lp=best_lp, nrep=best_nrep,
        ))
    del model; gc.collect(); torch.cuda.empty_cache()

    mm = score_strict(te_refs, preds)
    rg = score_radgraph(te_refs, preds)
    row = {
        "exp_name": tag,
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in mm.items()},
        "RG_E": round(rg["RG_E"], 4), "RG_ER": round(rg["RG_ER"], 4), "RG_ER_bar": round(rg["RG_ER_bar"], 4),
    }
    (OUT_DIR / f"{tag}.json").write_text(json.dumps({
        "summary": row, "ids": te_ids, "references": te_refs, "predictions": preds,
        "radgraph_per_sample": {k: v for k, v in rg.items() if k.startswith("per_sample_")},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE", tag, json.dumps(row, ensure_ascii=False), flush=True)
    return row, rg, preds

r_base, rg_base, p_base = run_arm("PromptMRG_Baseline_AAAI2024", "baseline", RN_SP, RN_AVG, pr_arr=None, epochs=18)
r_plus, rg_plus, p_plus = run_arm("PromptMRG_Plus_TXRV_DVGate_PolLoss", "plus", TX_SP, TX_AVG, pr_arr=TX_PR, epochs=18)

# Extended ReXrank Metrics (BERTScore + RaTEScore + CheXbert-14/5)
try:
    from loguru import logger as _loguru_logger
    _loguru_logger.remove()
except Exception:
    pass
te_refs = [RECORDS[i]["report"] for i in TE_IDX]
EXT = {}
from bert_score import score as bs_score
from RaTEScore import RaTEScore
from f1chexbert import F1CheXbert
rs_sc = RaTEScore()
cb_sc = F1CheXbert()

for tag, preds in [("PromptMRG_Baseline_AAAI2024", p_base), ("PromptMRG_Plus_TXRV_DVGate_PolLoss", p_plus)]:
    safe = [p if p.strip() else "normal" for p in preds]
    _, _, F1 = bs_score(safe, te_refs, lang="en", model_type="distilroberta-base", rescale_with_baseline=True, verbose=False)
    rate_v = float(np.mean(rs_sc.compute_score(safe, te_refs)))
    acc, _, cr14, cr5 = cb_sc(hyps=safe, refs=te_refs)
    EXT[tag] = {
        "BERTScore_F1": round(float(F1.mean()), 4),
        "RaTEScore": round(rate_v, 4),
        "CheXbert_Acc": round(float(acc) if isinstance(acc, (int, float, np.floating)) else float(np.mean(acc)), 4),
        "CheXbert14_uF1": round(float(cr14["micro avg"]["f1-score"]), 4),
        "CheXbert5_uF1": round(float(cr5["micro avg"]["f1-score"]), 4),
        "CheXbert5_mF1": round(float(cr5["macro avg"]["f1-score"]), 4),
    }

CI = {m: paired_bootstrap_ci(rg_base[f"per_sample_{m}"], rg_plus[f"per_sample_{m}"]) for m in ["RG_E", "RG_ER", "RG_ER_bar"]}
df_main = pd.DataFrame([r_base, r_plus])
df_ext = pd.DataFrame.from_dict(EXT, orient="index")
df_main.to_csv(OUT_DIR / "promptmrg_comparison_summary.csv", index=False)
df_ext.to_csv(OUT_DIR / "promptmrg_extended_metrics.csv")
(OUT_DIR / "promptmrg_bootstrap_ci.json").write_text(json.dumps(CI, indent=2), encoding="utf-8")

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT_DIR.rglob("*"):
        if p.is_file(): z.write(p, arcname=p.relative_to(OUT_DIR))

print("\n================ PROMPTMRG BASELINE VS PROMPTMRG++ ================")
print(df_main.to_string(index=False))
print("\n================ EXTENDED REXRANK METRICS ================")
print(df_ext.to_string())
print("\nBootstrap 95% CI (PromptMRG++ vs PromptMRG Baseline):", json.dumps(CI, indent=2))
print(f"\nALL RESULTS SAVED TO DRIVE: {ZIP_PATH}")
'''

    for src in [c0_drive, c1_setup, c2_cohort_labels, c3_features, c4_models, c5_train_eval]:
        ast.parse(src)

    nb = {
        "cells": [
            make_cell("markdown", md_intro),
            make_cell("code", c0_drive),
            make_cell("code", c1_setup),
            make_cell("code", c2_cohort_labels),
            make_cell("code", c3_features),
            make_cell("code", c4_models),
            make_cell("code", c5_train_eval),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4, "nbformat_minor": 4,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote & AST-validated {OUT_NB} ({OUT_NB.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    build()
