# Colab L4 Playbook — Paper 2 (ASEJ) Final Reviewer-Closure Controls

> **Purpose:** Closes the remaining experimental reviewer items in **one single NVIDIA L4 session (~35–40 min total, zero wasted compute)**:
>
> 1. **Cell 2 (~30 sec, uses cached embeddings):** Validation-only post-hoc temperature scaling on `fusion_dev` ($n=12,376$, zero external test labels touched) + StyleGAN1 Fake Recall (TPR) / EER audit.
> 2. **Cell 3 (~3 min, zero retraining):** Evaluates your already-trained `Wang2020_128` (`CNNDetection` ResNet-50) checkpoint from Drive (if present) across `seen_test`, strictly native PNG-only, and all 6 external domains (RAW + Same-JPEG `Q=85`) to add a 3rd direct external baseline.
> 3. **Cell 4 (~35 min, ONE shared frozen-CLIP pass over 439,222 images):** Simultaneously trains and evaluates **three matched 439K single-layer controls** side-by-side in a single 3-epoch pass:
>    - `UniversalFakeDetect_439K` (final 768-D, 769-param linear probe, BCE, 439K data) — removes the 7.56× training-data confound.
>    - `SingleLayerCLIP_502K_BCE` (final Block 23 + 768-D, ~496K MLP, smoothed BCE only, 439K data) — isolates head capacity.
>    - `SingleLayerCLIP_502K_Cont` (final Block 23 + 768-D, ~496K MLP, smoothed BCE + MarginContrastive $\lambda_c=0.2$, 439K data) — matches `EFFORT_128` in **every** respect except using final Block 23 alone instead of 4 blocks `{5, 11, 17, 23}`!

---

## Cell 1: Mount Drive, Pull Repo, Install Stack & Load Cached Paper 2 Artifacts (~1 min)

```python
from google.colab import drive
drive.mount('/content/drive')

import gc, io, os, sys, csv, json, math, time, random, subprocess
from pathlib import Path
from collections import Counter

REPO_ROOT = Path('/content/Novel-Deepfake-Detection')
if not REPO_ROOT.exists():
    subprocess.run([
        'git', 'clone', '--branch', 'GeneralizationDeepFakeDetection',
        'https://github.com/AbdelrahmanHassan131/Novel-Deepfake-Detection.git',
        str(REPO_ROOT),
    ], check=True)
else:
    subprocess.run(['git', 'pull', '--ff-only', 'origin', 'GeneralizationDeepFakeDetection'], cwd=REPO_ROOT, check=True)

os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q',
    'setuptools<81', 'ftfy', 'regex', 'PyWavelets', 'pytorch-wavelets',
    'datasets', 'scikit-learn', 'scipy', 'pillow', 'opencv-python-headless',
    'git+https://github.com/openai/CLIP.git',
], check=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

assert torch.cuda.is_available(), 'Select an NVIDIA L4 GPU runtime!'
print(f'GPU: {torch.cuda.get_device_name(0)} | Torch: {torch.__version__}')

DRIVE_RUNS = Path('/content/drive/MyDrive/deepfake_multidomain_v2_runs')
OUT_DIR    = Path('/content/drive/MyDrive/paper2_asej_effort_mha')
CACHE_FILE = OUT_DIR / 'cache/paper2_effort_wav_embeddings_v1.pt'
assert CACHE_FILE.is_file(), f'Missing cache file: {CACHE_FILE}'

cache = torch.load(CACHE_FILE, map_location='cpu', weights_only=False)
DOMAIN_NAMES = ['LDM', 'SDXL_Refine', 'DiffFace', 'Midjourney', 'Imagic', 'StyleGAN']
print('Loaded Paper 2 embedding cache cleanly! seen_test =', len(cache['seen_test']['y']))
```

---

## Cell 2: Validation-Only Temperature Scaling on `fusion_dev` (~30 sec, Zero Retraining!)

Fits a single scalar temperature $T > 0$ strictly on `fusion_dev` ($n=12,376$, zero external labels touched) for every model and evaluates before vs. after calibration on `seen_test` and all 6 external domains (JPEG `Q=85`).

```python
from models.mha.ablation_heads import build_ablation_head
from tools.paper1_revision_suite import compute_exact_metrics

HEAD_FILES = [
    ('MHA_128 (TokenAttn)',   'token_attention'),
    ('GatedFusion (Sample)',  'gated'),
    ('ConcatMatched (MLP)',   'concat_matched'),
    ('NoAttnFFN (Ablation)',  'no_attn_ffn'),
    ('LinearMix (NoSoftmax)', 'linear_mix'),
    ('Fusion_128 (Orig)',     'fusion_128'),
]

heads_s42 = {}
for lbl, kind in HEAD_FILES:
    ckpt = torch.load(OUT_DIR / f'checkpoints/{kind}_seed42.pt', map_location='cuda:0', weights_only=False)
    h = build_ablation_head(ckpt['kind'], **ckpt['kwargs']).cuda().eval()
    h.load_state_dict(ckpt['state_dict'])
    heads_s42[lbl] = h

def eval_head(head, pack, bs=512):
    out = []
    zr, zw = pack['z_rgb'], pack['z_wav']
    with torch.no_grad():
        for i in range(0, len(zr), bs):
            out.append(head(zr[i:i+bs].cuda(), zw[i:i+bs].cuda()).flatten().cpu().numpy())
    return np.concatenate(out)

def fit_temperature(dev_logits: np.ndarray, dev_y: np.ndarray) -> float:
    logits_t = torch.tensor(dev_logits, dtype=torch.float32, device='cuda')
    y_t      = torch.tensor(dev_y, dtype=torch.float32, device='cuda')
    log_T    = torch.zeros(1, device='cuda', requires_grad=True)
    opt      = torch.optim.LBFGS([log_T], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad()
        T = torch.exp(log_T).clamp(0.05, 50.0)
        loss = F.binary_cross_entropy_with_logits(logits_t / T, y_t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(log_T).clamp(0.05, 50.0).item())

model_fns = {
    'EFFORT_128 (4L CLIP)':  lambda p: p['logit_rgb'].numpy(),
    'Wolter2021_128 (Freq)': lambda p: p['logit_wav'].numpy(),
    'LateEnsemble (0.5)':    lambda p: 0.5 * p['logit_rgb'].numpy() + 0.5 * p['logit_wav'].numpy(),
}
for lbl, h in heads_s42.items():
    model_fns[lbl] = (lambda p, hh=h: eval_head(hh, p))

dv_y = cache['fusion_dev']['y'].numpy()
ts_y = cache['seen_test']['y'].numpy()
y_pool = np.array([0]*1000 + [1]*(1000*len(DOMAIN_NAMES)))

temp_report = {}
print(f"{'Model':<24} | {'T*':>5} | {'Seen ECE (Raw->Cal)':<20} | {'Bal6 ECE (Raw->Cal)':<20} | {'Pool ECE (Raw->Cal)':<20}")
print('-' * 102)
for mname, fn in model_fns.items():
    T = fit_temperature(fn(cache['fusion_dev']), dv_y)
    # Seen test
    sl = fn(cache['seen_test'])
    m_seen_raw = compute_exact_metrics(ts_y, sl)
    m_seen_cal = compute_exact_metrics(ts_y, sl / T)
    # 6-domain Q85
    lr = fn(cache['unseen_q85']['LFW_Real'])
    bal_ece_raw, bal_ece_cal = [], []
    pool_raw, pool_cal = [lr], [lr / T]
    for g in DOMAIN_NAMES:
        lf = fn(cache['unseen_q85'][g])
        pool_raw.append(lf); pool_cal.append(lf / T)
        y_u = np.array([0]*len(lr) + [1]*len(lf))
        bal_ece_raw.append(compute_exact_metrics(y_u, np.concatenate([lr, lf]))['ece'])
        bal_ece_cal.append(compute_exact_metrics(y_u, np.concatenate([lr / T, lf / T]))['ece'])
    m_pool_raw = compute_exact_metrics(y_pool, np.concatenate(pool_raw))
    m_pool_cal = compute_exact_metrics(y_pool, np.concatenate(pool_cal))

    temp_report[mname] = {
        'temperature': T,
        'seen_ece_raw': m_seen_raw['ece'], 'seen_ece_cal': m_seen_cal['ece'],
        'seen_brier_raw': m_seen_raw['brier_score'], 'seen_brier_cal': m_seen_cal['brier_score'],
        'bal6_ece_raw': float(np.mean(bal_ece_raw)), 'bal6_ece_cal': float(np.mean(bal_ece_cal)),
        'pool_ece_raw': m_pool_raw['ece'], 'pool_ece_cal': m_pool_cal['ece'],
    }
    print(f"{mname:<24} | {T:5.2f} | {m_seen_raw['ece']:.4f} -> {m_seen_cal['ece']:.4f}     | "
          f"{np.mean(bal_ece_raw):.4f} -> {np.mean(bal_ece_cal):.4f}     | "
          f"{m_pool_raw['ece']:.4f} -> {m_pool_cal['ece']:.4f}")
```

---

## Cell 3: Optional — Evaluate Existing `Wang2020_128` (`CNNDetection` ResNet-50) Checkpoint on All 6 Domains + `seen_test` (~3 min, Zero Retraining!)

Auto-detects your existing `Wang2020_128` checkpoint on Google Drive (if saved) and benchmarks it on the exact same splits so you can add a 3rd direct external baseline to Tables 3 & 4.

```python
from sklearn.datasets import fetch_lfw_people
from datasets import load_dataset
from evaluation.checkpoint_loader import CheckpointLoader

# Extract DatasetMultiDomainClean_v2 if not yet extracted
DATA_ROOT = Path('/content/dataset/DatasetMultiDomainClean_v2')
DATA_ZIP  = Path('/content/drive/MyDrive/DatasetMultiDomainClean_v2/DatasetMultiDomainClean_v2.zip')
if not (DATA_ROOT / 'val/real').is_dir():
    assert DATA_ZIP.is_file(), f'Missing {DATA_ZIP}'
    Path('/content/dataset').mkdir(parents=True, exist_ok=True)
    print('Extracting DatasetMultiDomainClean_v2.zip (~2 min)...')
    subprocess.run(['7z', 'x', str(DATA_ZIP), '-o/content/dataset/', '-y'], check=True, stdout=subprocess.DEVNULL)

# Load identical 6 unseen benchmarks + LFW (1,000 each)
lfw = fetch_lfw_people(color=True, resize=1.0, slice_=(slice(0, 250), slice(0, 250)))
lfw_reals = [Image.fromarray((a * 255).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)) for a in lfw.images[:1000]]

LDM_DIR = Path('/content/unseen_ldm_tmp')
if not any(LDM_DIR.rglob('*.png')):
    ldm_zip = next((p for p in [
        Path('/content/drive/MyDrive/UnseenData/val to be deleted 2.zip'),
        Path('/content/drive/MyDrive/unseenData/val to be deleted 2.zip'),
        *Path('/content/drive/MyDrive').glob('*/*val*deleted*.zip'),
    ] if p.is_file()), None)
    assert ldm_zip is not None, 'val to be deleted 2.zip not found!'
    LDM_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(['7z', 'x', str(ldm_zip), '*/fake/*', f'-o{LDM_DIR}/', '-y'], check=True, stdout=subprocess.DEVNULL)
ldm_fakes = [Image.open(p).convert('RGB').copy() for p in sorted([p for p in LDM_DIR.rglob('*.*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg')], key=lambda p: p.name)[:1000]]
sdxl_ref_imgs = [Image.open(p).convert('RGB').copy() for p in sorted((DATA_ROOT / 'val/fake').glob('SDXL_Refine*'))[:1000]]
diffface_imgs = [Image.open(p).convert('RGB').copy() for p in sorted((DATA_ROOT / 'val/fake').glob('DiffFace*'))[:1000]]

def load_1k_from_zip(zip_candidates, name, max_n=1000):
    zp = next((p for p in zip_candidates if p.is_file()), None)
    assert zp is not None, f'Could not find {name} zip!'
    out_dir = Path(f'/content/unseen_{name.lower()}_tmp')
    if not any(out_dir.rglob('*.*')):
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(['7z', 'x', str(zp), f'-o{out_dir}/', '-y'], check=True, stdout=subprocess.DEVNULL)
    files = sorted([p for p in out_dir.rglob('*.*') if p.suffix.lower() in ('.png','.jpg','.jpeg') and '__MACOSX' not in str(p) and not p.name.startswith('.')], key=lambda p: p.name)
    rng_z = random.Random(42); rng_z.shuffle(files)
    imgs = []
    for p in files:
        try:
            im = Image.open(p).convert('RGB').copy()
            w, h = im.size
            if w != h:
                s = min(w, h)
                im = im.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2))
            imgs.append(im.resize((256, 256), Image.Resampling.BICUBIC))
        except Exception:
            continue
        if len(imgs) >= max_n: break
    return imgs

SHARED = Path('/content/drive/MyDrive/shared_project_files')
midjourney_imgs = load_1k_from_zip([SHARED / 'test/T2I/Midjourney.zip', *Path('/content/drive/MyDrive').rglob('*Midjourney*.zip')], 'Midjourney', 1000)
imagic_imgs     = load_1k_from_zip([SHARED / 'test/FE/Imagic.zip',      *Path('/content/drive/MyDrive').rglob('*Imagic*.zip')],     'Imagic',     1000)

sg_ds = load_dataset('TheKernel01/140k-Real-and-Fake-Faces', split='test', streaming=True)
names = getattr(sg_ds.features.get('label'), 'names', None)
fake_id = next(i for i, n in enumerate(names) if 'fake' in n.lower()) if names else 0
stylegan_fakes = []
for s in sg_ds:
    if s['label'] == fake_id:
        stylegan_fakes.append(s['image'].convert('RGB'))
    if len(stylegan_fakes) >= 1000: break

def to_jpeg(imgs, q=85):
    out = []
    for im in imgs:
        buf = io.BytesIO(); im.convert('RGB').save(buf, format='JPEG', quality=q); buf.seek(0)
        out.append(Image.open(buf).convert('RGB').copy())
    return out

UNSEEN_RAW_IMGS = {
    'LFW_Real': lfw_reals, 'LDM': ldm_fakes, 'SDXL_Refine': sdxl_ref_imgs,
    'DiffFace': diffface_imgs, 'Midjourney': midjourney_imgs, 'Imagic': imagic_imgs, 'StyleGAN': stylegan_fakes,
}
UNSEEN_Q85_IMGS = {k: to_jpeg(v, 85) for k, v in UNSEEN_RAW_IMGS.items()}

wang_cands = sorted(DRIVE_RUNS.glob('*wang2020*/checkpoints/best.pth')) + sorted(DRIVE_RUNS.glob('*Wang2020*/checkpoints/best.pth'))
wang_report = None
if wang_cands:
    BEST_WANG = wang_cands[-1]
    print('Found Wang2020_128 checkpoint:', BEST_WANG)
    wang_model = CheckpointLoader(str(BEST_WANG), device='cuda:0').load()
    wang_net   = wang_model.model.eval()
    wang_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    def score_wang_pils(pils, bs=128):
        out = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                x = torch.stack([wang_tf(im.convert('RGB')) for im in pils[i:i+bs]]).cuda()
                out.append(wang_net(x).flatten().cpu().numpy())
        return np.concatenate(out)

    # Evaluate on seen_test + PNG-only + 6 unseen domains (Q85 & RAW)
    seen_meta = cache['seen_test_meta']
    class PathDS(Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return wang_tf(Image.open(self.rows[i]['path']).convert('RGB'))
    dl_w = DataLoader(PathDS(seen_meta), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    sl_w = []
    with torch.no_grad():
        for xb in dl_w:
            sl_w.append(wang_net(xb.cuda(non_blocking=True)).flatten().cpu().numpy())
    sl_w = np.concatenate(sl_w)
    y_seen = cache['seen_test']['y'].numpy()
    png_mask = np.array([(r['label'] == 1) or (r['source'].lower() in ('ffhq256', 'fairface_val')) for r in seen_meta])

    wang_report = {
        'seen_test': compute_exact_metrics(y_seen, sl_w),
        'png_only':  compute_exact_metrics(y_seen[png_mask], sl_w[png_mask]),
        'unseen_q85': {}, 'unseen_raw': {},
    }
    for pname, imgs_map in [('unseen_q85', UNSEEN_Q85_IMGS), ('unseen_raw', UNSEEN_RAW_IMGS)]:
        lr = score_wang_pils(imgs_map['LFW_Real'])
        aucs, accs, eces = [], [], []
        for g in DOMAIN_NAMES:
            lf = score_wang_pils(imgs_map[g])
            m = compute_exact_metrics(np.array([0]*len(lr)+[1]*len(lf)), np.concatenate([lr, lf]))
            wang_report[pname][g] = m
            aucs.append(m['roc_auc']); accs.append(m['accuracy']); eces.append(m['ece'])
        wang_report[pname]['macro_6domain'] = {
            'roc_auc': float(np.mean(aucs)), 'accuracy': float(np.mean(accs)),
            'bal_ece': float(np.mean(eces)), 'lfw_real_recall': float((lr < 0.0).mean()),
        }
    st = wang_report['seen_test']; pn = wang_report['png_only']; cm = st['confusion_matrix']
    q = wang_report['unseen_q85']; rw = wang_report['unseen_raw']
    print(f"Wang2020_128 Seen | Acc={st['accuracy']*100:.2f}% AUC={st['roc_auc']:.4f} EER={st['eer']*100:.2f}% Brier={st['brier_score']:.4f} ECE={st['ece']:.4f} | CM={cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}")
    print(f"Wang2020_128 PNG  | Acc={pn['accuracy']*100:.2f}% EER={pn['eer']*100:.2f}% Brier={pn['brier_score']:.4f}")
    print(f"Wang2020_128 Q85  | LFW={q['macro_6domain']['lfw_real_recall']*100:.2f}% | " + " | ".join(f"{g}={q[g]['roc_auc']:.4f}/{q[g]['accuracy']*100:.2f}%" for g in DOMAIN_NAMES) + f" | 6Dom={q['macro_6domain']['accuracy']*100:.2f}%/{q['macro_6domain']['roc_auc']:.4f} BalECE={q['macro_6domain']['bal_ece']:.4f}")
    print(f"Wang2020_128 RAW  | LFW={rw['macro_6domain']['lfw_real_recall']*100:.2f}% | 6Dom={rw['macro_6domain']['accuracy']*100:.2f}%/{rw['macro_6domain']['roc_auc']:.4f} | SG1 FR={q['StyleGAN']['fake']['recall']*100:.2f}% EER={q['StyleGAN']['eer']*100:.2f}%")
else:
    print('No Wang2020_128 checkpoint found on Drive — skipping Cell 3 cleanly.')
```

---

## Cell 4: Matched 439K Single-Layer CLIP Controls (ONE Shared Frozen-CLIP Pass, ~35 min on L4!)

Trains **all three** 439K single-layer controls simultaneously inside **one single 3-epoch pass** over the exact same `439,222` active LOGO training split (exact same `clip_forensic_v1` augmentations, batch size 64, AdamW, cosine LR, BF16 AMP, FP32 validation, seed 42):

1. **`UniversalFakeDetect_439K`** — Frozen final 768-D $L_2$-normalized CLIP + `Linear(768 -> 1)` (769 params, BCE, 439K images).
2. **`SingleLayerCLIP_502K_BCE`** — Frozen final Block 23 (1024-D) + final 768-D (`1792-D`) + exact same 2-layer MLP head (`1792->256->128->1`, 496,257 params), label-smoothed BCE only (`s=0.05`, $\lambda_c=0.0$).
3. **`SingleLayerCLIP_502K_Cont`** — Exact same final-layer 496K MLP head + exact same `EFFORTCombinedLoss` (`s=0.05`, $\lambda_c=0.2$, $m_+=0.0$, $m_-=1.0$) — isolates **4-layer vs. 1-layer aggregation** with zero confounds!

```python
from data.transforms.clip_forensic_transforms import CLIPForensicTrainTransform, CLIPForensicValTransform
from models.drct.backbone import build_drct_backbone
from models.effort.loss import EFFORTCombinedLoss

# 1. Build exact 439,222 active LOGO training rows (identical to COLAB_TRAIN_MULTIDOMAIN_V2_L4.md)
LOGO_HOLDOUT = {'sdxl_refine', 'diffface'}
train_rows = []
with open(DATA_ROOT / 'dataset_manifest.csv', newline='', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r['split'] != 'train':
            continue
        lbl = int(r['label'])
        if lbl == 1 and r['generator'].lower() in LOGO_HOLDOUT:
            continue
        train_rows.append((str((DATA_ROOT / r['relative_path']).resolve()), lbl))

print(f'Active Phase-1 LOGO train rows: {len(train_rows):,} (Real={sum(1 for _,y in train_rows if y==0):,}, Fake={sum(1 for _,y in train_rows if y==1):,})')
assert len(train_rows) == 439222, f'Expected 439,222 active train images, got {len(train_rows)}'

# 2. Frozen CLIP ViT-L/14 with a single forward hook on final Block 23 (index 23)
torch.manual_seed(42); np.random.seed(42); random.seed(42)
clip_encoder, _ = build_drct_backbone('clip_vit_l14', pretrained=True, freeze=True, allow_download=True)
clip_encoder = clip_encoder.cuda().eval()
for p in clip_encoder.parameters():
    p.requires_grad_(False)

blk23_buf = {}
def _hook_b23(_mod, _inp, out):
    t = out[0] if isinstance(out, (tuple, list)) else out
    # OpenAI CLIP resblocks are sequence-first [L, B, D] -> CLS token is t[0]
    blk23_buf['cls'] = t[0] if (t.ndim == 3 and t.shape[0] != _inp[0].shape[0] or t.shape[0] == 257) else t[:, 0, :]

hook_handle = clip_encoder.visual.transformer.resblocks[23].register_forward_hook(_hook_b23)

AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print('Using frozen-CLIP AMP dtype:', AMP_DTYPE)

def extract_clip_single_layer(x):
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=AMP_DTYPE):
        f768 = clip_encoder(x)
        if isinstance(f768, (tuple, list)):
            f768 = f768[0]
        c23 = blk23_buf['cls']
    return c23.float(), f768.float()

# 3. Define the 3 matched single-layer heads
class SingleLayerMLPHead(nn.Module):
    """Exact architectural twin of EFFORT_128 projection head using ONLY final Block 23 + final 768-D."""
    def __init__(self, dropout=0.4):
        super().__init__()
        self.ln_c23   = nn.LayerNorm(1024)
        self.ln_final = nn.LayerNorm(768)
        self.proj = nn.Sequential(
            nn.Linear(1792, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128),  nn.LayerNorm(128),
        )
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(128, 1)
    def forward(self, c23, f768):
        u = torch.cat([self.ln_c23(c23), self.ln_final(f768)], dim=-1)
        emb = self.proj(u)
        logit = self.fc(self.drop(emb)).squeeze(1)
        return logit, emb

head_ufd_439k = nn.Linear(768, 1).cuda()
head_1l_bce   = SingleLayerMLPHead(dropout=0.4).cuda()
head_1l_cont  = SingleLayerMLPHead(dropout=0.4).cuda()

print('Params | UFD_439K:', sum(p.numel() for p in head_ufd_439k.parameters()),
      '| 1L_MLP_BCE:', sum(p.numel() for p in head_1l_bce.parameters()),
      '| 1L_MLP_Cont:', sum(p.numel() for p in head_1l_cont.parameters()))

# Exact same optimizer, LR, weight decay, and cosine schedule as EFFORT_128 Phase 1
EPOCHS = 3
BATCH  = 64
train_tf = CLIPForensicTrainTransform(size=224)
val_tf   = CLIPForensicValTransform(size=224)

class TrainLogoDS(Dataset):
    def __init__(self, rows, tf): self.rows, self.tf = rows, tf
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        p, y = self.rows[i]
        return self.tf(Image.open(p).convert('RGB')), y

# Class-balanced sampler matching --class_bal
ys_arr = np.array([y for _, y in train_rows])
n0, n1 = (ys_arr == 0).sum(), (ys_arr == 1).sum()
weights = torch.DoubleTensor([1.0/n0 if y==0 else 1.0/n1 for y in ys_arr])
sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
dl_tr = DataLoader(TrainLogoDS(train_rows, train_tf), batch_size=BATCH, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

opt_ufd  = torch.optim.AdamW(head_ufd_439k.parameters(), lr=1e-3, weight_decay=1e-2)
opt_bce  = torch.optim.AdamW(head_1l_bce.parameters(),   lr=2e-4, weight_decay=0.02)
opt_cont = torch.optim.AdamW(head_1l_cont.parameters(),  lr=2e-4, weight_decay=0.02)
sch_ufd  = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ufd,  T_max=EPOCHS * len(dl_tr))
sch_bce  = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bce,  T_max=EPOCHS * len(dl_tr))
sch_cont = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cont, T_max=EPOCHS * len(dl_tr))

crit_bce  = EFFORTCombinedLoss(label_smoothing=0.05, contrastive_alpha=0.0, ortho_weight=0.0)
crit_cont = EFFORTCombinedLoss(label_smoothing=0.05, contrastive_alpha=0.2, pos_margin=0.0, neg_margin=1.0, ortho_weight=0.0)

t0 = time.time()
for ep in range(1, EPOCHS + 1):
    head_ufd_439k.train(); head_1l_bce.train(); head_1l_cont.train()
    run_u = run_b = run_c = 0.0
    for step, (xb, yb) in enumerate(dl_tr, 1):
        xb = xb.cuda(non_blocking=True)
        yb = yb.float().cuda(non_blocking=True)
        c23, f768 = extract_clip_single_layer(xb)
        f768_n = F.normalize(f768, p=2, dim=-1)

        # 1. UniversalFakeDetect_439K
        opt_ufd.zero_grad()
        lu = F.binary_cross_entropy_with_logits(head_ufd_439k(f768_n).squeeze(1), yb)
        lu.backward(); opt_ufd.step(); sch_ufd.step()

        # 2. SingleLayerCLIP_502K_BCE
        opt_bce.zero_grad()
        lg_b, emb_b = head_1l_bce(c23, f768)
        lb, _, _, _ = crit_bce(lg_b, yb, emb_b, is_train=True)
        lb.backward(); opt_bce.step(); sch_bce.step()

        # 3. SingleLayerCLIP_502K_Cont
        opt_cont.zero_grad()
        lg_c, emb_c = head_1l_cont(c23, f768)
        lc, _, _, _ = crit_cont(lg_c, yb, emb_c, is_train=True)
        lc.backward(); opt_cont.step(); sch_cont.step()

        run_u += lu.item(); run_b += lb.item(); run_c += lc.item()
        if step % 1500 == 0 or step == len(dl_tr):
            print(f'Ep {ep}/{EPOCHS} step {step}/{len(dl_tr)} ({(time.time()-t0)/60:.1f} min) | '
                  f'UFD={run_u/step:.4f} | 1L_BCE={run_b/step:.4f} | 1L_Cont={run_c/step:.4f}', flush=True)

# 4. Evaluate all three 439K single-layer controls on seen_test, PNG-only, and all 6 external domains (RAW + Q85)
head_ufd_439k.eval(); head_1l_bce.eval(); head_1l_cont.eval()

def extract_pils_1l(pils, bs=128):
    cs, fs = [], []
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            x = torch.stack([val_tf(im.convert('RGB')) for im in pils[i:i+bs]]).cuda()
            c23, f768 = extract_clip_single_layer(x)
            cs.append(c23.cpu()); fs.append(f768.cpu())
    return torch.cat(cs), torch.cat(fs)

class SeenValDS(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return val_tf(Image.open(self.rows[i]['path']).convert('RGB'))

seen_meta = cache['seen_test_meta']
dl_s = DataLoader(SeenValDS(seen_meta), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
cs_s, fs_s = [], []
with torch.no_grad():
    for xb in dl_s:
        c23, f768 = extract_clip_single_layer(xb.cuda(non_blocking=True))
        cs_s.append(c23.cpu()); fs_s.append(f768.cpu())
seen_c23, seen_f768 = torch.cat(cs_s), torch.cat(fs_s)

unseen_1l_q85 = {k: extract_pils_1l(v) for k, v in UNSEEN_Q85_IMGS.items()}
unseen_1l_raw = {k: extract_pils_1l(v) for k, v in UNSEEN_RAW_IMGS.items()}

def score_1l(head, is_linear, c23, f768, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, len(f768), bs):
            f = f768[i:i+bs].cuda()
            if is_linear:
                out.append(head(F.normalize(f, p=2, dim=-1)).squeeze(1).cpu().numpy())
            else:
                out.append(head(c23[i:i+bs].cuda(), f)[0].cpu().numpy())
    return np.concatenate(out)

y_seen = cache['seen_test']['y'].numpy()
png_mask = np.array([(r['label'] == 1) or (r['source'].lower() in ('ffhq256', 'fairface_val')) for r in seen_meta])

controls_report = {}
for cname, hd, is_lin in [
    ('UniversalFakeDetect_439K (1L Lin)', head_ufd_439k, True),
    ('SingleLayerCLIP_502K_BCE (B23)',    head_1l_bce,   False),
    ('SingleLayerCLIP_502K_Cont (B23)',   head_1l_cont,  False),
]:
    sl = score_1l(hd, is_lin, seen_c23, seen_f768)
    res = {
        'seen_test': compute_exact_metrics(y_seen, sl),
        'png_only':  compute_exact_metrics(y_seen[png_mask], sl[png_mask]),
        'unseen_q85': {}, 'unseen_raw': {},
    }
    for pname, pack_map in [('unseen_q85', unseen_1l_q85), ('unseen_raw', unseen_1l_raw)]:
        lr = score_1l(hd, is_lin, *pack_map['LFW_Real'])
        aucs, accs, eces = [], [], []
        for g in DOMAIN_NAMES:
            lf = score_1l(hd, is_lin, *pack_map[g])
            m = compute_exact_metrics(np.array([0]*len(lr)+[1]*len(lf)), np.concatenate([lr, lf]))
            res[pname][g] = m
            aucs.append(m['roc_auc']); accs.append(m['accuracy']); eces.append(m['ece'])
        res[pname]['macro_6domain'] = {
            'roc_auc': float(np.mean(aucs)), 'accuracy': float(np.mean(accs)),
            'bal_ece': float(np.mean(eces)), 'lfw_real_recall': float((lr < 0.0).mean()),
        }
    controls_report[cname] = res

hook_handle.remove()

final_out = {
    'temperature_scaling': temp_report,
    'wang2020_baseline': wang_report,
    'single_layer_439k_controls': controls_report,
}
save_path = OUT_DIR / 'metrics/paper2_asej_final_controls.json'
save_path.write_text(json.dumps(final_out, indent=2), encoding='utf-8')
print('\nSaved:', save_path)

# Print compact copy-paste summary
print('\n' + '=' * 110)
print('  PAPER 2 (ASEJ) FINAL CONTROLS SUMMARY — COPY & PASTE BACK FOR MANUSCRIPT UPDATE')
print('=' * 110)
for cname, r in controls_report.items():
    st = r['seen_test']; pn = r['png_only']; cm = st['confusion_matrix']; q = r['unseen_q85']; rw = r['unseen_raw']
    m6 = q['macro_6domain']; sg = q['StyleGAN']
    print(f"\n[{cname}]")
    print(f"  Seen | Acc={st['accuracy']*100:.2f}% AUC={st['roc_auc']:.4f} EER={st['eer']*100:.2f}% Brier={st['brier_score']:.4f} ECE={st['ece']:.4f} | CM={cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}")
    print(f"  PNG  | Acc={pn['accuracy']*100:.2f}% EER={pn['eer']*100:.2f}% Brier={pn['brier_score']:.4f}")
    print(f"  Q85  | LFW={m6['lfw_real_recall']*100:.2f}% | " + " | ".join(f"{g}={q[g]['roc_auc']:.4f}/{q[g]['accuracy']*100:.2f}%" for g in DOMAIN_NAMES) + f" | 6Dom={m6['accuracy']*100:.2f}%/{m6['roc_auc']:.4f} BalECE={m6['bal_ece']:.4f}")
    print(f"  RAW  | LFW={rw['macro_6domain']['lfw_real_recall']*100:.2f}% | 6Dom={rw['macro_6domain']['accuracy']*100:.2f}%/{rw['macro_6domain']['roc_auc']:.4f} | SG1 FR={sg['fake']['recall']*100:.2f}% EER={sg['eer']*100:.2f}%")
```
