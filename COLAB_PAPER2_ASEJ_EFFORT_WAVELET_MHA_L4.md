# Colab L4 Master Playbook — Paper 2 (*Ain Shams Engineering Journal*, Elsevier Q1)

> **Paper Title (Working):** *Universal Zero-Shot Cross-Paradigm Deepfake Detection via Frozen Multi-Layer Vision-Language Representations and Frequency-Aware Multi-Token Attention*
>
> **Core System:** Frozen 4-Layer CLIP ViT-L/14 (`EFFORT_128`, `svd_rank=0`, learnable intermediate block weights across `[5, 11, 17, 23]`) + GPU 3-Level Haar Wavelet CNN (`WolterWavelet2021_128`) → Cross-Fitted Multi-Token Self-Attention (`MHA_128`) vs. `GatedFusion`, `ConcatMatchedMLP`, `NoAttnFFN`, `LinearMix`, `Fusion_128`, `LateEnsemble`, and Single-Layer `UniversalFakeDetect` across **6 completely unseen generative paradigms** (`LDM`, `SDXL_Refine`, `DiffFace`, `Midjourney`, `Imagic`, `StyleGAN` — **0 GANs in training!**).
>
> **Runtime on NVIDIA L4:** **~25–35 minutes total** (reuses your already-trained `EFFORT_128` and `WolterWavelet2021_128` checkpoints on Google Drive; caches embeddings + every JSON/PNG to `/content/drive/MyDrive/paper2_asej_effort_mha/`).

---

## Cell 1: Mount Drive, Pull Repo, Install Stack, Build Cross-Fitted Splits & All 6 Unseen Benchmarks (~4 min)

```python
from google.colab import drive
drive.mount('/content/drive')

import gc, io, os, sys, csv, json, time, copy, random, zipfile, subprocess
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
for mod_name in list(sys.modules):
    if mod_name.split('.')[0] in ('data', 'models', 'config', 'training', 'evaluation', 'tools'):
        del sys.modules[mod_name]

subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q',
    'setuptools<81', 'ftfy', 'regex', 'PyWavelets', 'pytorch-wavelets',
    'datasets', 'scikit-learn', 'scipy', 'matplotlib', 'pillow', 'opencv-python-headless',
    'git+https://github.com/openai/CLIP.git',
], check=True)

import torch, numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from datasets import load_dataset

assert torch.cuda.is_available(), 'Select NVIDIA L4 GPU runtime!'
print(f'GPU: {torch.cuda.get_device_name(0)} | Torch: {torch.__version__}')

DRIVE_RUNS = Path('/content/drive/MyDrive/deepfake_multidomain_v2_runs')
OUT_DIR    = Path('/content/drive/MyDrive/paper2_asej_effort_mha')
for sub in ('metrics', 'figures', 'checkpoints', 'cache'):
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

# 1. Locate already-trained Phase-1 experts on Drive
effort_cands = sorted(DRIVE_RUNS.glob('effort128_frozen_multilayer_v2_logo_*/checkpoints/best.pth'))
wav_cands    = sorted(DRIVE_RUNS.glob('wolter_wavelet128_v2_logo_forensic_*/checkpoints/best.pth'))
assert effort_cands, 'Missing EFFORT_128 checkpoint on Drive!'
assert wav_cands,    'Missing WolterWavelet2021_128 checkpoint on Drive!'
BEST_EFFORT = effort_cands[-1]
BEST_WAV    = wav_cands[-1]
print('Phase-1 EFFORT_128  :', BEST_EFFORT)
print('Phase-1 Wavelet_128 :', BEST_WAV)

# 2. Extract DatasetMultiDomainClean_v2.zip (if not already extracted)
DATA_ROOT = Path('/content/dataset/DatasetMultiDomainClean_v2')
DATA_ZIP  = Path('/content/drive/MyDrive/DatasetMultiDomainClean_v2/DatasetMultiDomainClean_v2.zip')
if not (DATA_ROOT / 'val/real').is_dir():
    assert DATA_ZIP.is_file(), f'Missing {DATA_ZIP}'
    Path('/content/dataset').mkdir(parents=True, exist_ok=True)
    print('Extracting DatasetMultiDomainClean_v2.zip (~2-3 min)...')
    subprocess.run(['7z', 'x', str(DATA_ZIP), '-o/content/dataset/', '-y'], check=True, stdout=subprocess.DEVNULL)

# 3. Build strict identity-disjoint 70 / 15 / 15 cross-fitted Phase-2 splits
src_manifest = DATA_ROOT / 'dataset_manifest.csv'
val_seen_rows = []
with open(src_manifest, newline='', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r['split'] == 'train':
            continue
        lbl, src, gen = int(r['label']), r['dataset_source'], r['generator']
        if lbl == 1 and gen.lower() in ('sdxl_refine', 'diffface'):
            continue
        raw_id = (r.get('identity_id') or '').strip()
        ident = r['sample_id'] if (not raw_id or raw_id.lower() in ('unknown', 'none', 'na', 'null')) else raw_id
        val_seen_rows.append({
            'path': str((DATA_ROOT / r['relative_path']).resolve()),
            'label': lbl, 'source': src, 'generator': gen, 'identity_id': ident,
        })

rng = random.Random(42)
buckets = {}
for rec in val_seen_rows:
    buckets.setdefault((rec['label'], rec['generator'] if rec['label'] == 1 else rec['source']), []).append(rec)

fusion_train_rows, fusion_dev_rows, seen_test_rows = [], [], []
for key, items in sorted(buckets.items()):
    by_id = {}
    for it in items:
        by_id.setdefault(it['identity_id'], []).append(it)
    ids = sorted(by_id.keys())
    rng.shuffle(ids)
    n_id = len(ids)
    n_tr, n_dv = int(0.70 * n_id), int(0.15 * n_id)
    for iid in ids[:n_tr]:             fusion_train_rows.extend(by_id[iid])
    for iid in ids[n_tr:n_tr + n_dv]:  fusion_dev_rows.extend(by_id[iid])
    for iid in ids[n_tr + n_dv:]:      seen_test_rows.extend(by_id[iid])

print(f'Cross-fitted splits: fusion_train={len(fusion_train_rows):,}, fusion_dev={len(fusion_dev_rows):,}, seen_test={len(seen_test_rows):,}')
assert len(fusion_train_rows) == 58103 and len(seen_test_rows) == 12729, 'Split mismatch!'

# 4. Load ALL 6 completely unseen fake benchmarks + LFW camera reals (1,000 each)
lfw = fetch_lfw_people(color=True, resize=1.0, slice_=(slice(0, 250), slice(0, 250)))
lfw_reals = [Image.fromarray((a * 255).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)) for a in lfw.images[:1000]]

# Unseen 1: LDM (val to be deleted 2/fake)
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

# Unseen 2 & 3: LOGO SDXL_Refine & DiffFace
sdxl_ref_imgs = [Image.open(p).convert('RGB').copy() for p in sorted((DATA_ROOT / 'val/fake').glob('SDXL_Refine*'))[:1000]]
diffface_imgs = [Image.open(p).convert('RGB').copy() for p in sorted((DATA_ROOT / 'val/fake').glob('DiffFace*'))[:1000]]

# Unseen 4 & 5: Midjourney (Commercial T2I) & Imagic (Diffusion Face Editing) from Drive ZIPs
def load_1k_from_zip(zip_candidates, name, max_n=1000):
    zp = next((p for p in zip_candidates if p.is_file()), None)
    assert zp is not None, f'Could not find {name} zip on Drive! Checked {zip_candidates[:3]}'
    out_dir = Path(f'/content/unseen_{name.lower()}_tmp')
    if not any(out_dir.rglob('*.*')):
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(['7z', 'x', str(zp), f'-o{out_dir}/', '-y'], check=True, stdout=subprocess.DEVNULL)
    files = sorted([
        p for p in out_dir.rglob('*.*')
        if p.suffix.lower() in ('.png', '.jpg', '.jpeg') and '__MACOSX' not in str(p) and not p.name.startswith('.')
    ], key=lambda p: p.name)
    rng_z = random.Random(42)
    rng_z.shuffle(files)
    imgs = []
    for p in files:
        try:
            im = Image.open(p).convert('RGB').copy()
            w, h = im.size
            if w != h:
                s = min(w, h)
                im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
            im = im.resize((256, 256), Image.Resampling.BICUBIC)
            imgs.append(im)
        except Exception:
            continue
        if len(imgs) >= max_n:
            break
    return imgs

SHARED = Path('/content/drive/MyDrive/shared_project_files')
midjourney_imgs = load_1k_from_zip([SHARED / 'test/T2I/Midjourney.zip', *Path('/content/drive/MyDrive').rglob('*Midjourney*.zip')], 'Midjourney', 1000)
imagic_imgs     = load_1k_from_zip([SHARED / 'test/FE/Imagic.zip',      *Path('/content/drive/MyDrive').rglob('*Imagic*.zip')],     'Imagic',     1000)

# Unseen 6: StyleGAN (0 GANs in training!)
sg_ds = load_dataset('TheKernel01/140k-Real-and-Fake-Faces', split='test', streaming=True)
names = getattr(sg_ds.features.get('label'), 'names', None)
fake_id = next(i for i, n in enumerate(names) if 'fake' in n.lower()) if names else 0
stylegan_fakes = []
for s in sg_ds:
    if s['label'] == fake_id:
        stylegan_fakes.append(s['image'].convert('RGB'))
    if len(stylegan_fakes) >= 1000:
        break

UNSEEN_DOMAINS = [
    ('LDM',         ldm_fakes),
    ('SDXL_Refine', sdxl_ref_imgs),
    ('DiffFace',    diffface_imgs),
    ('Midjourney',  midjourney_imgs),
    ('Imagic',      imagic_imgs),
    ('StyleGAN',    stylegan_fakes),
]
print('All 6 unseen benchmarks ready:', {k: len(v) for k, v in [('LFW_Real', lfw_reals)] + UNSEEN_DOMAINS})
```

---

## Cell 2: Log `EFFORT_128` ViT Layer Weights + Extract & Cache Frozen Embeddings to Drive (~9 min)

Extracts exact FP32 frozen `128-D` embeddings & standalone logits from `EFFORT_128` and `WolterWavelet2021_128` (plus final-layer 768-D CLIP features for the `UniversalFakeDetect` single-layer baseline!), and saves to Drive so Cells 3–6 take only seconds if Colab ever restarts!

```python
from PIL import ImageFilter
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from data.transforms.clip_forensic_transforms import CLIPForensicValTransform
from evaluation.checkpoint_loader import CheckpointLoader

CACHE_FILE = OUT_DIR / 'cache/paper2_effort_wav_embeddings_v1.pt'

effort_trainer = CheckpointLoader(str(BEST_EFFORT), device='cuda:0').load()
wav_trainer    = CheckpointLoader(str(BEST_WAV),    device='cuda:0').load()
effort_net     = effort_trainer.model.eval()
wav_net        = wav_trainer.model.eval()
gpu_dwt        = wav_trainer._get_gpu_wavelet_backend()

# Log EFFORT_128 learned softmax layer importance weights across ViT-L/14 blocks [5, 11, 17, 23]
layer_importance = effort_net.get_layer_importance()
print('EFFORT_128 Learned CLIP ViT-L/14 Block Importance:', {f'Block_{k}': f'{v*100:.2f}%' for k, v in layer_importance.items()})
(OUT_DIR / 'metrics/effort_layer_importance.json').write_text(json.dumps(layer_importance, indent=2), encoding='utf-8')

clip_tf = CLIPForensicValTransform(size=224)
wav_tf  = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
])

def to_jpeg(imgs, q=85):
    out = []
    for im in imgs:
        buf = io.BytesIO()
        im.convert('RGB').save(buf, format='JPEG', quality=q)
        buf.seek(0)
        out.append(Image.open(buf).convert('RGB').copy())
    return out

def forensic_aug_pil(im, rng_obj):
    im = im.convert('RGB')
    if rng_obj.random() < 0.35:
        scale = rng_obj.uniform(0.55, 0.95)
        w, h = im.size
        im = im.resize((max(32, int(w*scale)), max(32, int(h*scale))), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    if rng_obj.random() < 0.35:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng_obj.uniform(0.3, 1.8)))
    if rng_obj.random() < 0.80:
        q = rng_obj.choice([50, 60, 70, 75, 80, 85, 90, 95])
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=q)
        buf.seek(0)
        im = Image.open(buf).convert('RGB').copy()
    return im

def forward_effort_all(x_clip):
    # Returns 128-D EFFORT embedding, EFFORT logit, AND raw 768-D final CLIP embedding (for UniversalFakeDetect baseline!)
    with torch.no_grad():
        raw_clip = effort_net.encoder(x_clip)
        if isinstance(raw_clip, (tuple, list)):
            raw_clip = raw_clip[0]
        raw_clip = raw_clip.float()
        feat_128 = effort_net.forward_features(x_clip).float()
        logit    = effort_net.fc(feat_128).flatten().float()
    return feat_128, logit, raw_clip

def forward_wav_feat_and_logit(x_255):
    with torch.no_grad():
        w = gpu_dwt(x_255)
        m = wav_net
        x = m.pool1(torch.relu(m.bn1(m.conv1(w))))
        x = m.pool2(torch.relu(m.bn2(m.conv2(x))))
        x = m.pool3(torch.relu(m.bn3(m.conv3(x))))
        x = torch.relu(m.bn4(m.conv4(x)))
        if min(x.shape[-2:]) >= 2:
            x = m.pool4(x)
        x = torch.flatten(m.global_pool(x), 1)
        feat  = m.classifier[1](m.classifier[0](x))
        logit = m.classifier[3](feat).flatten()
    return feat.float(), logit.float()

class DualRowDS(Dataset):
    def __init__(self, rows, augment=False, seed=42):
        self.rows, self.augment, self.seed = rows, augment, seed
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        im = Image.open(r['path']).convert('RGB')
        if self.augment:
            im = forensic_aug_pil(im, random.Random(self.seed * 1000003 + idx))
        x_clip = clip_tf(im)
        im_w   = wav_tf(im)
        x_wav  = torch.from_numpy(np.array(im_w, dtype=np.float32).transpose(2, 0, 1))
        return x_clip, x_wav, r['label']

def extract_from_rows(rows, augment=False, seed=42, bs=128):
    dl = DataLoader(DualRowDS(rows, augment=augment, seed=seed), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    zr, zw, lr, lw, ys, rc = [], [], [], [], [], []
    with torch.no_grad():
        for xc, xw, y in dl:
            xc, xw = xc.cuda(non_blocking=True), xw.cuda(non_blocking=True)
            fr, l_r, c768 = forward_effort_all(xc)
            fw, l_w = forward_wav_feat_and_logit(xw)
            zr.append(fr.cpu()); zw.append(fw.cpu())
            lr.append(l_r.cpu()); lw.append(l_w.cpu())
            rc.append(c768.half().cpu())
            ys.append(y)
    return {
        'z_rgb': torch.cat(zr), 'z_wav': torch.cat(zw),
        'logit_rgb': torch.cat(lr), 'logit_wav': torch.cat(lw),
        'clip_768': torch.cat(rc), 'y': torch.cat(ys),
    }

def extract_from_pils(pil_list, bs=128):
    zr, zw, lr, lw, rc = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(pil_list), bs):
            chunk = pil_list[i:i+bs]
            xc = torch.stack([clip_tf(im.convert('RGB')) for im in chunk]).cuda()
            xw = torch.stack([torch.from_numpy(np.array(wav_tf(im.convert('RGB')), dtype=np.float32).transpose(2, 0, 1)) for im in chunk]).cuda()
            fr, l_r, c768 = forward_effort_all(xc)
            fw, l_w = forward_wav_feat_and_logit(xw)
            zr.append(fr.cpu()); zw.append(fw.cpu())
            lr.append(l_r.cpu()); lw.append(l_w.cpu())
            rc.append(c768.half().cpu())
    return {
        'z_rgb': torch.cat(zr), 'z_wav': torch.cat(zw),
        'logit_rgb': torch.cat(lr), 'logit_wav': torch.cat(lw),
        'clip_768': torch.cat(rc),
    }

if CACHE_FILE.is_file():
    print('Loading cached Paper 2 embeddings from Drive:', CACHE_FILE)
    cache = torch.load(CACHE_FILE, map_location='cpu', weights_only=False)
else:
    t0 = time.time()
    print('Extracting EFFORT_128 + WolterWavelet2021_128 frozen embeddings (~8-10 min on L4)...')
    tr_clean = extract_from_rows(fusion_train_rows, augment=False)
    tr_aug   = extract_from_rows(fusion_train_rows, augment=True, seed=101)
    dev_pack = extract_from_rows(fusion_dev_rows,   augment=False)
    tst_pack = extract_from_rows(seen_test_rows,    augment=False)

    unseen_raw, unseen_q85 = {}, {}
    unseen_raw['LFW_Real'] = extract_from_pils(lfw_reals)
    unseen_q85['LFW_Real'] = extract_from_pils(to_jpeg(lfw_reals, 85))
    for gname, gimgs in UNSEEN_DOMAINS:
        print(f'  Extracting unseen domain: {gname} (RAW + JPEG q=85)...')
        unseen_raw[gname] = extract_from_pils(gimgs)
        unseen_q85[gname] = extract_from_pils(to_jpeg(gimgs, 85))

    cache = {
        'layer_importance': layer_importance,
        'fusion_train': {
            'z_rgb': torch.cat([tr_clean['z_rgb'], tr_aug['z_rgb']]),
            'z_wav': torch.cat([tr_clean['z_wav'], tr_aug['z_wav']]),
            'clip_768': torch.cat([tr_clean['clip_768'], tr_aug['clip_768']]),
            'y': torch.cat([tr_clean['y'], tr_aug['y']]),
        },
        'fusion_dev': dev_pack,
        'seen_test':  tst_pack,
        'seen_test_meta': seen_test_rows,
        'unseen_raw': unseen_raw,
        'unseen_q85': unseen_q85,
    }
    torch.save(cache, CACHE_FILE)
    print(f'Saved Paper 2 embedding cache ({CACHE_FILE.stat().st_size/1e6:.1f} MB) in {(time.time()-t0)/60:.1f} min!')
```

---

## Cell 3: 4-Seed Cross-Fitted Fusion Benchmark + 6-Domain Unseen Evaluation + `UniversalFakeDetect` + CIs & Holm Stats (~5 min)

```python
from sklearn.metrics import roc_auc_score
from models.mha.ablation_heads import build_ablation_head, count_trainable_params
from tools.paper1_revision_suite import (
    compute_exact_metrics,
    cluster_bootstrap_ci,
    paired_seed_statistics,
    train_cached_fusion_head,
)

SEEDS = [42, 100, 2024, 3407]
DOMAIN_NAMES = ['LDM', 'SDXL_Refine', 'DiffFace', 'Midjourney', 'Imagic', 'StyleGAN']
HEAD_SPECS = [
    ('MHA_128 (TokenAttn)',   'token_attention', dict(embed_dim=128, num_heads=4, dropout=0.2)),
    ('GatedFusion (Sample)',  'gated',           dict(embed_dim=128, dropout=0.2)),
    ('ConcatMatched (MLP)',   'concat_matched',  dict(embed_dim=128, dropout=0.2)),
    ('NoAttnFFN (Ablation)',  'no_attn_ffn',     dict(embed_dim=128, dropout=0.2)),
    ('LinearMix (NoSoftmax)', 'linear_mix',      dict(embed_dim=128, dropout=0.2)),
    ('Fusion_128 (Orig)',     'fusion_128',      dict(embed_dim=128, dropout=0.2)),
]

tr_zr, tr_zw, tr_y = cache['fusion_train']['z_rgb'], cache['fusion_train']['z_wav'], cache['fusion_train']['y']
dv_zr, dv_zw, dv_y = cache['fusion_dev']['z_rgb'],   cache['fusion_dev']['z_wav'],   cache['fusion_dev']['y']
ts_zr, ts_zw, ts_y = cache['seen_test']['z_rgb'],    cache['seen_test']['z_wav'],    cache['seen_test']['y']

# 1. Single-Layer CLIP Linear Probe baseline (UniversalFakeDetect, Ojha et al. CVPR 2023)
ufd_head = torch.nn.Linear(768, 1).cuda()
opt_u = torch.optim.AdamW(ufd_head.parameters(), lr=1e-3, weight_decay=1e-2)
c_tr = cache['fusion_train']['clip_768'].float().cuda()
c_tr = c_tr / (c_tr.norm(dim=-1, keepdim=True) + 1e-8)
y_tr_g = tr_y.float().cuda()
for _ in range(15):
    perm = torch.randperm(len(y_tr_g), device='cuda')
    for i in range(0, len(y_tr_g), 512):
        idx = perm[i:i+512]
        opt_u.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(ufd_head(c_tr[idx]).squeeze(1), y_tr_g[idx])
        loss.backward(); opt_u.step()
ufd_head.eval()

def score_ufd(pack):
    with torch.no_grad():
        c = pack['clip_768'].float().cuda()
        c = c / (c.norm(dim=-1, keepdim=True) + 1e-8)
        return ufd_head(c).squeeze(1).cpu().numpy()

def eval_head_on_pack(head, pack, bs=512):
    head.eval()
    zr, zw = pack['z_rgb'], pack['z_wav']
    logits, attn_rgb, attn_wav = [], [], []
    with torch.no_grad():
        for i in range(0, len(zr), bs):
            out = head(zr[i:i+bs].cuda(), zw[i:i+bs].cuda()).flatten()
            logits.append(out.cpu().numpy())
            if getattr(head, 'last_attention', None) is not None:
                w = head.last_attention[:, :, 0, :].mean(dim=1).cpu().numpy()
                attn_rgb.append(w[:, 1]); attn_wav.append(w[:, 2])
            elif getattr(head, 'last_gate', None) is not None:
                g = head.last_gate.cpu().numpy()
                attn_rgb.append(g[:, 0]); attn_wav.append(g[:, 1])
    attn_info = None
    if attn_rgb:
        attn_info = {'rgb_weight_mean': float(np.mean(np.concatenate(attn_rgb))), 'wav_weight_mean': float(np.mean(np.concatenate(attn_wav)))}
    return np.concatenate(logits), attn_info

def eval_6domains_from_logits(fn_get_logits):
    out = {}
    for proto_key in ('unseen_q85', 'unseen_raw'):
        lr, ar = fn_get_logits(cache[proto_key]['LFW_Real'])
        out[proto_key] = {}
        if proto_key == 'unseen_q85' and ar is not None:
            out.setdefault('attn_q85', {})['LFW_Real'] = ar
        aucs, accs, eers, briers = [], [], [], []
        for gname in DOMAIN_NAMES:
            lf, af = fn_get_logits(cache[proto_key][gname])
            if proto_key == 'unseen_q85' and af is not None:
                out.setdefault('attn_q85', {})[gname] = af
            y_u = np.array([0]*len(lr) + [1]*len(lf))
            m = compute_exact_metrics(y_u, np.concatenate([lr, lf]))
            out[proto_key][gname] = m
            aucs.append(m['roc_auc']); accs.append(m['accuracy']); eers.append(m['eer']); briers.append(m['brier_score'])
        out[proto_key]['macro_6domain'] = {
            'roc_auc': float(np.mean(aucs)), 'accuracy': float(np.mean(accs)),
            'eer': float(np.mean(eers)), 'brier_score': float(np.mean(briers)),
            'lfw_real_recall': float((lr < 0.0).mean()),
        }
        out[proto_key]['macro_4domain'] = {
            'roc_auc': float(np.mean([out[proto_key][g]['roc_auc'] for g in ('LDM','SDXL_Refine','DiffFace','StyleGAN')])),
            'accuracy': float(np.mean([out[proto_key][g]['accuracy'] for g in ('LDM','SDXL_Refine','DiffFace','StyleGAN')])),
            'eer': float(np.mean([out[proto_key][g]['eer'] for g in ('LDM','SDXL_Refine','DiffFace','StyleGAN')])),
            'lfw_real_recall': float((lr < 0.0).mean()),
        }
    return out

# 2. Evaluate all baselines (EFFORT_128, WolterWavelet_128, LateEnsemble 0.5/0.5, UniversalFakeDetect)
standalone = {}
baseline_fns = {
    'EFFORT_128 (4L CLIP)':      lambda p: (p['logit_rgb'].numpy(), None),
    'WolterWavelet_128 (Freq)':  lambda p: (p['logit_wav'].numpy(), None),
    'LateEnsemble (0.5/0.5)':    lambda p: (0.5 * p['logit_rgb'].numpy() + 0.5 * p['logit_wav'].numpy(), None),
    'UniversalFakeDetect (1L)':  lambda p: (score_ufd(p), None),
}
seen_logits_map = {}
for bname, bfn in baseline_fns.items():
    sl, _ = bfn(cache['seen_test'])
    seen_logits_map[bname] = sl
    ev = eval_6domains_from_logits(bfn)
    ev['seen_test'] = compute_exact_metrics(ts_y.numpy(), sl)
    standalone[bname] = ev

# 3. Train & evaluate all 6 fusion heads x 4 seeds
ablation_runs, seed42_heads, seed42_histories = {}, {}, {}
for label, kind, kw in HEAD_SPECS:
    runs = []
    for s in SEEDS:
        head, tr_info = train_cached_fusion_head(
            kind, tr_zr, tr_zw, tr_y, dv_zr, dv_zw, dv_y,
            lr=3e-4, weight_decay=1e-3, batch_size=256, epochs=25, seed=s, device='cuda:0',
            modality_dropout=0.15, label_smoothing=0.05, **kw,
        )
        sl, _ = eval_head_on_pack(head, cache['seen_test'])
        ev = eval_6domains_from_logits(lambda p, h=head: eval_head_on_pack(h, p))
        ev['seen_test'] = compute_exact_metrics(ts_y.numpy(), sl)
        runs.append({'seed': s, 'params': count_trainable_params(head), 'train_info': {k: v for k, v in tr_info.items() if k != 'history'}, 'eval': ev})
        if s == 42:
            seed42_heads[label] = copy.deepcopy(head).eval()
            seed42_histories[label] = tr_info['history']
            seen_logits_map[label] = sl
            torch.save({'state_dict': head.state_dict(), 'kind': kind, 'kwargs': kw, 'seed': s},
                       OUT_DIR / f"checkpoints/{kind}_seed42.pt")
    ablation_runs[label] = runs
    u6_acc = np.mean([r['eval']['unseen_q85']['macro_6domain']['accuracy']*100 for r in runs])
    u6_auc = np.mean([r['eval']['unseen_q85']['macro_6domain']['roc_auc'] for r in runs])
    st_acc = np.mean([r['eval']['seen_test']['accuracy']*100 for r in runs])
    print(f"{label:<24} | Params={runs[0]['params']:7,d} | SeenTest={st_acc:6.2f}% | UnseenQ85 6-Dom Acc={u6_acc:6.2f}% AUC={u6_auc:.4f}")

# 4. Paired 4-seed stats (Holm-Bonferroni + Cohen's d) + Identity-Cluster Bootstrap 95% CIs + PNG-Only Control
paired_stats = {}
for target_name, extractor in [
    ('seen_test',           lambda r: r['eval']['seen_test']),
    ('unseen_q85_macro6',   lambda r: r['eval']['unseen_q85']['macro_6domain']),
    ('unseen_q85_StyleGAN', lambda r: r['eval']['unseen_q85']['StyleGAN']),
]:
    ref_list = [extractor(r) for r in ablation_runs['MHA_128 (TokenAttn)']]
    paired_stats[target_name] = {}
    for other in [k for k in ablation_runs if k != 'MHA_128 (TokenAttn)']:
        paired_stats[target_name][other] = paired_seed_statistics(
            ref_list, [extractor(r) for r in ablation_runs[other]],
            metric_names=('accuracy', 'roc_auc', 'eer', 'brier_score'),
        )

seen_meta = cache['seen_test_meta']
cluster_ids = [r['identity_id'] for r in seen_meta]
y_seen_np = ts_y.numpy()
cluster_cis = {}
for mname in ('EFFORT_128 (4L CLIP)', 'WolterWavelet_128 (Freq)', 'LateEnsemble (0.5/0.5)', 'MHA_128 (TokenAttn)', 'GatedFusion (Sample)', 'ConcatMatched (MLP)'):
    cluster_cis[mname] = cluster_bootstrap_ci(y_seen_np, seen_logits_map[mname], cluster_ids, n_boot=1000, seed=42)

png_mask = np.array([(r['label'] == 1) or (r['source'].lower() in ('ffhq256', 'fairface_val')) for r in seen_meta])
png_only_control = {
    mname: compute_exact_metrics(y_seen_np[png_mask], seen_logits_map[mname][png_mask])
    for mname in ('EFFORT_128 (4L CLIP)', 'WolterWavelet_128 (Freq)', 'LateEnsemble (0.5/0.5)', 'MHA_128 (TokenAttn)', 'GatedFusion (Sample)', 'ConcatMatched (MLP)', 'Fusion_128 (Orig)')
}

report = {
    'layer_importance': cache['layer_importance'],
    'standalone': standalone,
    'ablation_runs': ablation_runs,
    'paired_stats': paired_stats,
    'cluster_cis': cluster_cis,
    'png_only_control': png_only_control,
    'histories_seed42': seed42_histories,
}
(OUT_DIR / 'metrics/paper2_asej_4seed_6domain_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print('Saved paper2_asej_4seed_6domain_report.json cleanly!')
```

---

## Cell 4: Perturbation Robustness + FairFace Demographic Fairness + Exact NVIDIA L4 Latency (~6 min)

```python
from PIL import ImageFilter

# 1. Real-world perturbations on unseen LFW (500) vs unseen LDM (500)
R_SUB, F_SUB = lfw_reals[:500], ldm_fakes[:500]
def apply_perturb(imgs, mode):
    out = []
    for idx, im in enumerate(imgs):
        im = im.convert('RGB')
        if mode == 'Clean RAW':
            out.append(im)
        elif mode.startswith('JPEG q='):
            q = int(mode.split('=')[1])
            buf = io.BytesIO(); im.save(buf, format='JPEG', quality=q); buf.seek(0)
            out.append(Image.open(buf).convert('RGB').copy())
        elif mode.startswith('Blur s='):
            sig = float(mode.split('=')[1])
            out.append(im.filter(ImageFilter.GaussianBlur(radius=sig)))
        elif mode == 'Downscale 0.5x':
            w, h = im.size
            out.append(im.resize((w//2, h//2), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR))
        elif mode == 'Noise s=10':
            rng_n = np.random.default_rng(42 + idx)
            arr = np.clip(np.array(im, dtype=np.float32) + rng_n.normal(0, 10.0, np.array(im).shape), 0, 255).astype(np.uint8)
            out.append(Image.fromarray(arr))
    return out

PERTURB_MODES = ['Clean RAW', 'JPEG q=90', 'JPEG q=70', 'JPEG q=50', 'JPEG q=30', 'Blur s=1.0', 'Blur s=2.0', 'Downscale 0.5x', 'Noise s=10']
perturb_results = {}
for mode in PERTURB_MODES:
    pr = extract_from_pils(apply_perturb(R_SUB, mode))
    pf = extract_from_pils(apply_perturb(F_SUB, mode))
    y_p = np.array([0]*len(R_SUB) + [1]*len(F_SUB))
    perturb_results[mode] = {}
    for mname, fn in [
        ('EFFORT_128',    lambda p: p['logit_rgb'].numpy()),
        ('WolterWavelet', lambda p: p['logit_wav'].numpy()),
        ('LateEnsemble',  lambda p: 0.5*p['logit_rgb'].numpy() + 0.5*p['logit_wav'].numpy()),
        ('ConcatMatched', lambda p: eval_head_on_pack(seed42_heads['ConcatMatched (MLP)'], p)[0]),
        ('GatedFusion',   lambda p: eval_head_on_pack(seed42_heads['GatedFusion (Sample)'], p)[0]),
        ('MHA_128',       lambda p: eval_head_on_pack(seed42_heads['MHA_128 (TokenAttn)'], p)[0]),
    ]:
        perturb_results[mode][mname] = compute_exact_metrics(y_p, np.concatenate([fn(pr), fn(pf)]))
    print(f"{mode:<16} | EFFORT={perturb_results[mode]['EFFORT_128']['accuracy']*100:5.1f}% | Wav={perturb_results[mode]['WolterWavelet']['accuracy']*100:5.1f}% | Gated={perturb_results[mode]['GatedFusion']['accuracy']*100:5.1f}% | MHA={perturb_results[mode]['MHA_128']['accuracy']*100:5.1f}%")

# 2. FairFace Ground-Truth Demographic Fairness Audit (n=2,000 held-out val images across 7 races, 2 genders, 9 age bands)
ff_val = load_dataset('HuggingFaceM4/FairFace', '0.25', split='validation')
race_names   = ff_val.features['race'].names
gender_names = ff_val.features['gender'].names
age_names    = ff_val.features['age'].names
N_FF = min(2000, len(ff_val))
ff_pils    = [ff_val[i]['image'].convert('RGB') for i in range(N_FF)]
ff_races   = [race_names[ff_val[i]['race']] for i in range(N_FF)]
ff_genders = [gender_names[ff_val[i]['gender']] for i in range(N_FF)]
ff_ages    = [age_names[ff_val[i]['age']] for i in range(N_FF)]

ff_pack = extract_from_pils(ff_pils)
fairface_report = {}
for mname, logits in [
    ('EFFORT_128',    ff_pack['logit_rgb'].numpy()),
    ('WolterWavelet', ff_pack['logit_wav'].numpy()),
    ('LateEnsemble',  0.5*ff_pack['logit_rgb'].numpy() + 0.5*ff_pack['logit_wav'].numpy()),
    ('GatedFusion',   eval_head_on_pack(seed42_heads['GatedFusion (Sample)'], ff_pack)[0]),
    ('MHA_128',       eval_head_on_pack(seed42_heads['MHA_128 (TokenAttn)'], ff_pack)[0]),
]:
    preds = (logits >= 0.0).astype(int)
    by_attr = {}
    for aname, avals in [('race', ff_races), ('gender', ff_genders), ('age', ff_ages)]:
        grp = {}
        for g in sorted(set(avals)):
            mask = np.array([v == g for v in avals])
            grp[g] = {'n': int(mask.sum()), 'fpr': float(preds[mask].mean())}
        fprs = [v['fpr'] for v in grp.values()]
        by_attr[aname] = {'groups': grp, 'max_fpr_gap': float(max(fprs) - min(fprs))}
    fairface_report[mname] = {'overall_fpr': float(preds.mean()), 'attributes': by_attr}
    print(f"FairFace [{mname:<14}] Overall FPR={preds.mean()*100:.2f}% | dRace={by_attr['race']['max_fpr_gap']*100:.2f}% | dGender={by_attr['gender']['max_fpr_gap']*100:.2f}% | dAge={by_attr['age']['max_fpr_gap']*100:.2f}%")

# 3. Exact FP32 Batch-1 Latency on NVIDIA L4 (30 warmup + 200 timed)
x_clip_1 = torch.randn(1, 3, 224, 224, device='cuda:0')
x_wav_1  = torch.randn(1, 3, 224, 224, device='cuda:0') * 255.0
z1       = torch.randn(1, 128, device='cuda:0')
mha_h    = seed42_heads['MHA_128 (TokenAttn)'].cuda().eval()
gated_h  = seed42_heads['GatedFusion (Sample)'].cuda().eval()

def bench_ms(fn, warmup=30, iters=200):
    with torch.no_grad():
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

w_pre = gpu_dwt(x_wav_1)
latency = {
    'gpu_name': torch.cuda.get_device_name(0),
    'effort128_ms': bench_ms(lambda: effort_net.forward_features(x_clip_1)),
    'gpu_dwt_ms':   bench_ms(lambda: gpu_dwt(x_wav_1)),
    'wav_cnn_excl_dwt_ms': bench_ms(lambda: wav_net(w_pre)),
    'wav_incl_dwt_ms':     bench_ms(lambda: forward_wav_feat_and_logit(x_wav_1)),
    'mha128_head_ms':      bench_ms(lambda: mha_h(z1, z1)),
    'gated_head_ms':       bench_ms(lambda: gated_h(z1, z1)),
    'end_to_end_mha_incl_dwt_ms': bench_ms(lambda: mha_h(effort_net.forward_features(x_clip_1), forward_wav_feat_and_logit(x_wav_1)[0])),
}
latency['end_to_end_fps'] = 1000.0 / latency['end_to_end_mha_incl_dwt_ms']
print('Latency (ms):', {k: round(v, 2) if isinstance(v, float) else v for k, v in latency.items()})

(OUT_DIR / 'metrics/paper2_perturb_fairness_latency.json').write_text(
    json.dumps({'perturbations': perturb_results, 'fairface': fairface_report, 'latency': latency}, indent=2), encoding='utf-8'
)
```

---

## Cell 5: Generate All 6 Publication-Grade 300-DPI Figures for ASEJ (~3 min)

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, precision_recall_curve, silhouette_score

plt.rcParams.update({'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5})

# --- Fig 2: EFFORT_128 Learned ViT-L/14 Layer Importance + Cross-Fitted Train/Dev Convergence ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
li = report['layer_importance']
blks = [f'Block {k}\n(Layer {int(k)+1}/24)' for k in sorted(li.keys(), key=int)]
vals = [li[k]*100 for k in sorted(li.keys(), key=int)]
colors = ['#64748b', '#1d4ed8', '#2563eb', '#94a3b8']
bars = ax1.bar(blks, vals, color=colors, edgecolor='#0f172a', linewidth=0.9, width=0.58)
for b, v in zip(bars, vals):
    ax1.text(b.get_x() + b.get_width()/2, v + 1.0, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax1.set_ylim(0, max(vals) + 10)
ax1.set_ylabel('Learned Softmax Layer Weight (%)')
ax1.set_title('(a) EFFORT_128 CLIP ViT-L/14 Block Importance')
ax1.grid(axis='y', alpha=0.3)

for label, col in [('MHA_128 (TokenAttn)', '#1d4ed8'), ('GatedFusion (Sample)', '#15803d'), ('ConcatMatched (MLP)', '#d97706')]:
    h = report['histories_seed42'][label]
    ep = range(1, len(h['dev_loss']) + 1)
    ax2.plot(ep, h['dev_loss'], label=f'{label} (Dev)', color=col, linewidth=1.8)
    ax2.plot(ep, h['train_loss'], linestyle='--', color=col, alpha=0.45, linewidth=1.2)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('BCE Loss (Solid: Clean Dev | Dashed: Aug Train)')
ax2.set_title('(b) Cross-Fitted Phase-2 Convergence (Seed 42)')
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / 'figures/fig2_layer_weights_and_convergence.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# --- Fig 3: 6-Domain Zero-Shot Cross-Paradigm Accuracy Comparison (JPEG q=85) ---
fig, ax = plt.subplots(figsize=(12.2, 4.6), dpi=300)
x = np.arange(len(DOMAIN_NAMES))
w = 0.145
plot_models = [
    ('UniversalFakeDetect (1L)', lambda g: standalone['UniversalFakeDetect (1L)']['unseen_q85'][g]['accuracy']*100, '#94a3b8'),
    ('WolterWavelet_128',        lambda g: standalone['WolterWavelet_128 (Freq)']['unseen_q85'][g]['accuracy']*100, '#f59e0b'),
    ('EFFORT_128 (4L CLIP)',     lambda g: standalone['EFFORT_128 (4L CLIP)']['unseen_q85'][g]['accuracy']*100, '#3b82f6'),
    ('LateEnsemble (0.5)',       lambda g: standalone['LateEnsemble (0.5/0.5)']['unseen_q85'][g]['accuracy']*100, '#8b5cf6'),
    ('GatedFusion (42K)',        lambda g: np.mean([r['eval']['unseen_q85'][g]['accuracy']*100 for r in ablation_runs['GatedFusion (Sample)']]), '#10b981'),
    ('MHA_128 (TokenAttn)',      lambda g: np.mean([r['eval']['unseen_q85'][g]['accuracy']*100 for r in ablation_runs['MHA_128 (TokenAttn)']]), '#1e3a8a'),
]
for idx, (lbl, fn, col) in enumerate(plot_models):
    ys = [fn(g) for g in DOMAIN_NAMES]
    b = ax.bar(x + (idx - 2.5)*w, ys, width=w, label=lbl, color=col, edgecolor='#1e293b', linewidth=0.5)
ax.set_xticks(x); ax.set_xticklabels(DOMAIN_NAMES, fontweight='bold')
ax.set_ylim(45, 105); ax.set_ylabel('Zero-Tuning Accuracy @ 0.5 (%)')
ax.set_title('Six-Domain Zero-Shot Cross-Paradigm Generalization (LFW Camera Reals vs. 6 Unseen Generators, JPEG Q=85)')
ax.legend(ncol=3, fontsize=8.3, loc='lower left')
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / 'figures/fig3_6domain_unseen_comparison.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# --- Fig 4: Pooled 6-Domain ROC, PR & 15-Bin Reliability Diagram (JPEG q=85) ---
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)
y_pool = np.array([0]*1000 + [1]*(1000*len(DOMAIN_NAMES)))
for lbl, fn, col in [
    ('EFFORT_128',    lambda p: p['logit_rgb'].numpy(), '#3b82f6'),
    ('WolterWavelet', lambda p: p['logit_wav'].numpy(), '#f59e0b'),
    ('LateEnsemble',  lambda p: 0.5*p['logit_rgb'].numpy() + 0.5*p['logit_wav'].numpy(), '#8b5cf6'),
    ('GatedFusion',   lambda p: eval_head_on_pack(seed42_heads['GatedFusion (Sample)'], p)[0], '#10b981'),
    ('MHA_128',       lambda p: eval_head_on_pack(seed42_heads['MHA_128 (TokenAttn)'], p)[0], '#1e3a8a'),
]:
    sc = np.concatenate([fn(cache['unseen_q85']['LFW_Real'])] + [fn(cache['unseen_q85'][g]) for g in DOMAIN_NAMES])
    m = compute_exact_metrics(y_pool, sc)
    fpr, tpr, _ = roc_curve(y_pool, sc)
    prec, rec, _ = precision_recall_curve(y_pool, sc)
    ax1.plot(fpr, tpr, label=f"{lbl} (AUC={m['roc_auc']:.4f})", color=col, lw=1.7)
    ax2.plot(rec, prec, label=f"{lbl} (AP={m['average_precision']:.4f})", color=col, lw=1.7)
    rel = m['reliability']
    xs = [c for c, n in zip(rel['bin_conf'], rel['bin_count']) if n > 0]
    ys = [a for a, n in zip(rel['bin_acc'],  rel['bin_count']) if n > 0]
    ax3.plot(xs, ys, marker='o', ms=3.5, label=f"{lbl} (ECE={m['ece']:.3f})", color=col, lw=1.5)
ax1.plot([0,1],[0,1],'k--',alpha=0.3); ax1.set_title('(a) Pooled 6-Domain ROC'); ax1.set_xlabel('FPR'); ax1.set_ylabel('TPR'); ax1.legend(fontsize=7.5); ax1.grid(alpha=0.3)
ax2.set_title('(b) Pooled 6-Domain Precision-Recall'); ax2.set_xlabel('Recall'); ax2.set_ylabel('Precision'); ax2.legend(fontsize=7.5); ax2.grid(alpha=0.3)
ax3.plot([0,1],[0,1],'k--',alpha=0.4); ax3.set_title('(c) 15-Bin Reliability Diagram'); ax3.set_xlabel('Mean Predicted Prob.'); ax3.set_ylabel('Empirical Accuracy'); ax3.legend(fontsize=7.5); ax3.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / 'figures/fig4_roc_pr_reliability_6domain.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# --- Fig 5: Dynamic Sample-Dependent Modality Weights + Social-Media Perturbation Curves ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300)
doms_all = ['LFW_Real'] + DOMAIN_NAMES
g_attn = ablation_runs['GatedFusion (Sample)'][0]['eval']['attn_q85']
rgb_w = [g_attn[d]['rgb_weight_mean']*100 for d in doms_all]
wav_w = [g_attn[d]['wav_weight_mean']*100 for d in doms_all]
xd = np.arange(len(doms_all))
ax1.bar(xd - 0.18, rgb_w, width=0.35, label='EFFORT_128 (CLIP RGB)', color='#2563eb')
ax1.bar(xd + 0.18, wav_w, width=0.35, label='WolterWavelet_128 (Freq)', color='#f59e0b')
ax1.set_xticks(xd); ax1.set_xticklabels(doms_all, rotation=22, ha='right', fontsize=8.5)
ax1.set_ylim(0, 105); ax1.set_ylabel('Mean Gate Modality Weight (%)')
ax1.set_title('(a) Per-Domain Sample-Dependent Modality Weighting')
ax1.legend(fontsize=8); ax1.grid(axis='y', alpha=0.3)

p_conds = ['Clean RAW', 'JPEG q=90', 'JPEG q=70', 'JPEG q=50', 'JPEG q=30', 'Blur s=1.0', 'Blur s=2.0', 'Downscale 0.5x', 'Noise s=10']
xp = np.arange(len(p_conds))
for lbl, col, mk in [('EFFORT_128', '#3b82f6', 'o'), ('WolterWavelet', '#f59e0b', 's'), ('GatedFusion', '#10b981', '^'), ('MHA_128', '#1e3a8a', 'D')]:
    ax2.plot(xp, [perturb_results[c][lbl]['accuracy']*100 for c in p_conds], marker=mk, ms=5, lw=1.8, label=lbl, color=col)
ax2.set_xticks(xp); ax2.set_xticklabels(['RAW','Q90','Q70','Q50','Q30','B1.0','B2.0','0.5x','N10'], fontsize=8.5)
ax2.set_ylabel('Accuracy @ 0.5 (%)'); ax2.set_title('(b) Unseen LFW vs. LDM Perturbation Resilience')
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / 'figures/fig5_dynamic_weights_and_perturbations.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# --- Fig 6: Single-Row t-SNE Separability Across Unseen Paradigms ---
tsne_doms = ['LFW_Real', 'LDM', 'DiffFace', 'Midjourney', 'StyleGAN']
pal = {'LFW_Real': '#16a34a', 'LDM': '#dc2626', 'DiffFace': '#9333ea', 'Midjourney': '#ea580c', 'StyleGAN': '#2563eb'}
N_T = 300
z_rgb_t = torch.cat([cache['unseen_q85'][d]['z_rgb'][:N_T] for d in tsne_doms]).numpy()
z_wav_t = torch.cat([cache['unseen_q85'][d]['z_wav'][:N_T] for d in tsne_doms]).numpy()
mha42 = seed42_heads['MHA_128 (TokenAttn)'].eval()
with torch.no_grad():
    zr_g = torch.from_numpy(z_rgb_t).cuda(); zw_g = torch.from_numpy(z_wav_t).cuda()
    tokens = torch.cat((mha42.cls.expand(len(zr_g), -1, -1),
                        mha42.rgb_norm(zr_g).unsqueeze(1), mha42.wavelet_norm(zw_g).unsqueeze(1)), 1) + mha42.types
    attn_out, _ = mha42.attn(tokens, tokens, tokens, need_weights=False)
    h1 = mha42.norm1(tokens + attn_out)
    h2 = mha42.norm2(h1 + mha42.ffn(h1))
    z_mha_t = h2[:, 0, :].cpu().numpy()

y_bin_t = np.array([0]*N_T + [1]*(N_T*(len(tsne_doms)-1)))
d_labs  = [d for d in tsne_doms for _ in range(N_T)]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=300)
sep_stats = {}
for ax, (title, Z) in zip(axes, [('EFFORT_128 (4L CLIP)', z_rgb_t), ('WolterWavelet_128 (Freq)', z_wav_t), ('MHA_128 (Fused [CLS])', z_mha_t)]):
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    sil = float(silhouette_score(Zn, y_bin_t))
    c0, c1 = Zn[y_bin_t==0].mean(0), Zn[y_bin_t==1].mean(0)
    dist = float(np.linalg.norm(c0 - c1))
    v0 = np.mean(np.sum((Zn[y_bin_t==0]-c0)**2, axis=1))
    v1 = np.mean(np.sum((Zn[y_bin_t==1]-c1)**2, axis=1))
    fisher = float((dist**2) / (v0 + v1 + 1e-8))
    sep_stats[title] = {'silhouette': sil, 'centroid_dist': dist, 'fisher_ratio': fisher}
    emb2 = TSNE(n_components=2, perplexity=30, init='pca', random_state=42).fit_transform(Zn)
    for d in tsne_doms:
        idx = [i for i, dl in enumerate(d_labs) if dl == d]
        ax.scatter(emb2[idx, 0], emb2[idx, 1], s=7, alpha=0.65, c=pal[d], label=d)
    ax.set_title(f"{title}\nSil={sil:.3f} | Dist={dist:.3f} | Fisher={fisher:.2f}", fontsize=9.2)
    ax.set_xticks([]); ax.set_yticks([])
axes[-1].legend(fontsize=7.5, markerscale=1.6, loc='best')
fig.tight_layout()
fig.savefig(OUT_DIR / 'figures/fig6_tsne_6domain_separability.png', dpi=300, bbox_inches='tight')
plt.close(fig)
(OUT_DIR / 'metrics/paper2_separability.json').write_text(json.dumps(sep_stats, indent=2), encoding='utf-8')
print('All Paper 2 figures saved to:', OUT_DIR / 'figures')
```

---

## Cell 6: Print Complete Auditable Summary for Paper 2 Manuscript Drafting

```python
print('=' * 115)
print('  PAPER 2 (ASEJ) MASTER RESULTS SUMMARY — COPY & PASTE BACK FOR MANUSCRIPT GENERATION')
print('=' * 115)
print('\n[1] EFFORT_128 Learned CLIP ViT-L/14 Block Weights:', {k: round(v*100, 2) for k, v in report['layer_importance'].items()})

print('\n[2] UNTOUCHED SEEN_TEST (n=12,729) — 4-SEED MEAN ± SD & SEED-42 CM')
for bname, ev in standalone.items():
    m = ev['seen_test']; cm = m['confusion_matrix']
    print(f"  {bname:<26} | Acc={m['accuracy']*100:6.2f}% AUC={m['roc_auc']:.4f} EER={m['eer']*100:5.2f}% Brier={m['brier_score']:.4f} ECE={m['ece']:.4f} | CM={cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}")
for label, runs in ablation_runs.items():
    accs = [r['eval']['seen_test']['accuracy']*100 for r in runs]
    eers = [r['eval']['seen_test']['eer']*100 for r in runs]
    m0 = runs[0]['eval']['seen_test']; cm = m0['confusion_matrix']
    print(f"  {label:<26} | Acc={np.mean(accs):6.2f}±{np.std(accs,ddof=1):.2f}% AUC={m0['roc_auc']:.4f} EER={np.mean(eers):5.2f}±{np.std(eers,ddof=1):.2f}% Brier={m0['brier_score']:.4f} ECE={m0['ece']:.4f} | CM={cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}")

print('\n[3] 6-DOMAIN ZERO-SHOT UNSEEN BENCHMARK (SAME-JPEG Q=85, ZERO TUNING @0.5)')
hdr = f"{'Model':<26} | {'LFW R':>6} | " + " | ".join(f"{g[:7]:>13}" for g in DOMAIN_NAMES) + " | 6Dom Acc/AUC"
print(hdr); print('-'*len(hdr))
for bname, ev in standalone.items():
    u = ev['unseen_q85']
    cols = " | ".join(f"{u[g]['roc_auc']:.4f}/{u[g]['accuracy']*100:5.1f}%" for g in DOMAIN_NAMES)
    print(f"{bname:<26} | {u['macro_6domain']['lfw_real_recall']*100:5.1f}% | {cols} | {u['macro_6domain']['accuracy']*100:5.2f}%/{u['macro_6domain']['roc_auc']:.4f}")
for label, runs in ablation_runs.items():
    u0 = runs[0]['eval']['unseen_q85']
    m6_acc = [r['eval']['unseen_q85']['macro_6domain']['accuracy']*100 for r in runs]
    m6_auc = [r['eval']['unseen_q85']['macro_6domain']['roc_auc'] for r in runs]
    cols = " | ".join(f"{u0[g]['roc_auc']:.4f}/{u0[g]['accuracy']*100:5.1f}%" for g in DOMAIN_NAMES)
    print(f"{label:<26} | {u0['macro_6domain']['lfw_real_recall']*100:5.1f}% | {cols} | {np.mean(m6_acc):5.2f}±{np.std(m6_acc,ddof=1):.2f}/{np.mean(m6_auc):.4f}")

print('\n[4] STRICTLY PNG-ONLY CONTROL (seen_test)')
for mname, m in png_only_control.items():
    print(f"  {mname:<26} | Acc={m['accuracy']*100:6.2f}% BalAcc={m['balanced_accuracy']*100:6.2f}% AUC={m['roc_auc']:.4f} EER={m['eer']*100:5.2f}% Brier={m['brier_score']:.4f}")

print('\n[5] DYNAMIC MODALITY WEIGHTS (JPEG q=85)')
for mname in ('MHA_128 (TokenAttn)', 'GatedFusion (Sample)'):
    print(f"  {mname}:", {d: f"RGB={v['rgb_weight_mean']*100:.1f}%/Wav={v['wav_weight_mean']*100:.1f}%" for d, v in ablation_runs[mname][0]['eval']['attn_q85'].items()})

print('\n[6] LATENCY & SEPARABILITY')
print('  Latency:', {k: round(v, 2) if isinstance(v, float) else v for k, v in latency.items()})
print('  Separability:', sep_stats)
print('Saved metric files:', sorted(p.name for p in (OUT_DIR / 'metrics').glob('*.json')))
print('Saved figure files:', sorted(p.name for p in (OUT_DIR / 'figures').glob('*.png')))
```

---

## Cell 7: ASEJ Reviewer Revision Patch (~90 sec on L4 — Zero Retraining, Zero Dataset ZIP Extraction!)

Fixes all 3 numerical items flagged in the adversarial ASEJ reviews using your already-cached Drive embeddings & checkpoints:
1. **Missing 3 PNG-Only Control Rows (Table 3):** Evaluates `NoAttnFFN`, `LinearMix`, and `UniversalFakeDetect` alongside all other models (all 10 rows complete).
2. **100% Zero-Leakage FairFace Demographic Audit + Full Subgroup Wilson 95% CIs (Table 7):** Evaluates strictly on the untouched `seen_test` FairFace subset (`0%` Phase-1 or Phase-2 overlap) **plus** the completely external FairFace tail (`idx >= 9500`, never included in the 556K dataset at all!).
3. **Reconciled `torch.cuda.Event` + Wall-Clock NVIDIA L4 Latency Audit (Table 7):** Separates pure GPU kernel time from CPU-dispatch overhead across isolated stages, strictly sequential single-stream execution, and dual-stream concurrent execution.

```python
from google.colab import drive
drive.mount('/content/drive')

import os, re, sys, json, math, time, subprocess
from pathlib import Path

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
    'datasets', 'scikit-learn', 'scipy', 'pillow',
    'git+https://github.com/openai/CLIP.git',
], check=True)

import torch, numpy as np
from PIL import Image
from torchvision import transforms
from datasets import load_dataset
from data.transforms.clip_forensic_transforms import CLIPForensicValTransform
from evaluation.checkpoint_loader import CheckpointLoader
from models.mha.ablation_heads import build_ablation_head
from tools.paper1_revision_suite import compute_exact_metrics

assert torch.cuda.is_available(), 'Select NVIDIA L4 GPU runtime!'
DRIVE_RUNS = Path('/content/drive/MyDrive/deepfake_multidomain_v2_runs')
OUT_DIR    = Path('/content/drive/MyDrive/paper2_asej_effort_mha')
CACHE_FILE = OUT_DIR / 'cache/paper2_effort_wav_embeddings_v1.pt'
assert CACHE_FILE.is_file(), f'Missing cache file: {CACHE_FILE}'

print(f'GPU: {torch.cuda.get_device_name(0)} | Loading cached embeddings...')
cache = torch.load(CACHE_FILE, map_location='cpu', weights_only=False)

# Load all 6 saved Seed-42 fusion checkpoints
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

def eval_head(head, zr, zw, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, len(zr), bs):
            out.append(head(zr[i:i+bs].cuda(), zw[i:i+bs].cuda()).flatten().cpu().numpy())
    return np.concatenate(out)

# Deterministic Seed-42 UniversalFakeDetect (1-layer CLIP linear probe) for complete Table 3 PNG-only row
torch.manual_seed(42)
np.random.seed(42)
ufd_head = torch.nn.Linear(768, 1).cuda()
opt_u = torch.optim.AdamW(ufd_head.parameters(), lr=1e-3, weight_decay=1e-2)
c_tr = cache['fusion_train']['clip_768'].float().cuda()
c_tr = c_tr / (c_tr.norm(dim=-1, keepdim=True) + 1e-8)
y_tr = cache['fusion_train']['y'].float().cuda()
g_gen = torch.Generator(device='cuda').manual_seed(42)
for _ in range(15):
    perm = torch.randperm(len(y_tr), generator=g_gen, device='cuda')
    for i in range(0, len(y_tr), 512):
        idx = perm[i:i+512]
        opt_u.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(ufd_head(c_tr[idx]).squeeze(1), y_tr[idx])
        loss.backward(); opt_u.step()
ufd_head.eval()
with torch.no_grad():
    c_ts = cache['seen_test']['clip_768'].float().cuda()
    c_ts = c_ts / (c_ts.norm(dim=-1, keepdim=True) + 1e-8)
    ufd_seen_logits = ufd_head(c_ts).squeeze(1).cpu().numpy()

# ==============================================================================
# [FIX 1] COMPLETE STRICTLY NATIVE PNG-ONLY CONTROL — ALL 10 MODELS (TABLE 3)
# ==============================================================================
seen_meta = cache['seen_test_meta']
ts_pack   = cache['seen_test']
y_seen    = ts_pack['y'].numpy()
png_mask  = np.array([(r['label'] == 1) or (r['source'].lower() in ('ffhq256', 'fairface_val')) for r in seen_meta])

seen_logits = {
    'UniversalFakeDetect (1L)': ufd_seen_logits,
    'WolterWavelet_128 (Freq)': ts_pack['logit_wav'].numpy(),
    'EFFORT_128 (4L CLIP)':     ts_pack['logit_rgb'].numpy(),
    'LateEnsemble (0.5/0.5)':   0.5 * ts_pack['logit_rgb'].numpy() + 0.5 * ts_pack['logit_wav'].numpy(),
}
for lbl, h in heads_s42.items():
    seen_logits[lbl] = eval_head(h, ts_pack['z_rgb'], ts_pack['z_wav'])

png_only_all10 = {
    mname: compute_exact_metrics(y_seen[png_mask], sc[png_mask])
    for mname, sc in seen_logits.items()
}

# ==============================================================================
# [FIX 2] ZERO-LEAKAGE FAIRFACE AUDIT (UNTOUCHED seen_test + EXTERNAL TAIL)
# ==============================================================================
def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))

ff_val = load_dataset('HuggingFaceM4/FairFace', '0.25', split='validation')
race_names   = ff_val.features['race'].names
gender_names = ff_val.features['gender'].names
age_names    = ff_val.features['age'].names

# 2A. Exact untouched FairFace subset inside seen_test (0% Phase-1, 0% fusion_train, 0% fusion_dev overlap)
ff_seen_positions, ff_seen_orig_idx = [], []
for pos, r in enumerate(seen_meta):
    if r['source'].lower() == 'fairface_val':
        m = re.search(r'fairface_val_(\d+)', r['path']) or re.search(r'fairface_val_(\d+)', r['identity_id'])
        assert m is not None, f"Could not parse FairFace index from {r}"
        ff_seen_positions.append(pos)
        ff_seen_orig_idx.append(int(m.group(1)))

ff_seen_positions = np.array(ff_seen_positions, dtype=int)
print(f"Untouched seen_test FairFace count: n={len(ff_seen_positions)} | max_orig_idx={max(ff_seen_orig_idx)} (total FairFace val={len(ff_val)})")
assert max(ff_seen_orig_idx) < 9500, f"Unexpected FairFace max index {max(ff_seen_orig_idx)}"

# 2B. Load Phase-1 experts for external FairFace tail (idx >= 9500, NEVER in 556K dataset) + Latency Audit
BEST_EFFORT = sorted(DRIVE_RUNS.glob('effort128_frozen_multilayer_v2_logo_*/checkpoints/best.pth'))[-1]
BEST_WAV    = sorted(DRIVE_RUNS.glob('wolter_wavelet128_v2_logo_forensic_*/checkpoints/best.pth'))[-1]
effort_trainer = CheckpointLoader(str(BEST_EFFORT), device='cuda:0').load()
wav_trainer    = CheckpointLoader(str(BEST_WAV),    device='cuda:0').load()
effort_net     = effort_trainer.model.eval()
wav_net        = wav_trainer.model.eval()
gpu_dwt        = wav_trainer._get_gpu_wavelet_backend()

clip_tf = CLIPForensicValTransform(size=224)
wav_tf  = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
])

def forward_wav_feat_and_logit(x_255):
    with torch.no_grad():
        w = gpu_dwt(x_255)
        m = wav_net
        x = m.pool1(torch.relu(m.bn1(m.conv1(w))))
        x = m.pool2(torch.relu(m.bn2(m.conv2(x))))
        x = m.pool3(torch.relu(m.bn3(m.conv3(x))))
        x = torch.relu(m.bn4(m.conv4(x)))
        if min(x.shape[-2:]) >= 2:
            x = m.pool4(x)
        x = torch.flatten(m.global_pool(x), 1)
        feat  = m.classifier[1](m.classifier[0](x))
        logit = m.classifier[3](feat).flatten()
    return feat.float(), logit.float()

ext_indices = list(range(9500, len(ff_val)))
ext_pils = [ff_val[i]['image'].convert('RGB') for i in ext_indices]
zr_e, zw_e, lr_e, lw_e = [], [], [], []
with torch.no_grad():
    for i in range(0, len(ext_pils), 128):
        ch = ext_pils[i:i+128]
        xc = torch.stack([clip_tf(im) for im in ch]).cuda()
        xw = torch.stack([torch.from_numpy(np.array(wav_tf(im), dtype=np.float32).transpose(2, 0, 1)) for im in ch]).cuda()
        fr = effort_net.forward_features(xc).float()
        lr = effort_net.fc(fr).flatten().float()
        fw, lw = forward_wav_feat_and_logit(xw)
        zr_e.append(fr.cpu()); zw_e.append(fw.cpu()); lr_e.append(lr.cpu()); lw_e.append(lw.cpu())
ext_pack = {'z_rgb': torch.cat(zr_e), 'z_wav': torch.cat(zw_e), 'logit_rgb': torch.cat(lr_e), 'logit_wav': torch.cat(lw_e)}

ext_logits = {
    'EFFORT_128':    ext_pack['logit_rgb'].numpy(),
    'WolterWavelet': ext_pack['logit_wav'].numpy(),
    'LateEnsemble':  0.5 * ext_pack['logit_rgb'].numpy() + 0.5 * ext_pack['logit_wav'].numpy(),
    'GatedFusion':   eval_head(heads_s42['GatedFusion (Sample)'],  ext_pack['z_rgb'], ext_pack['z_wav']),
    'MHA_128':       eval_head(heads_s42['MHA_128 (TokenAttn)'],   ext_pack['z_rgb'], ext_pack['z_wav']),
    'ConcatMatched': eval_head(heads_s42['ConcatMatched (MLP)'],   ext_pack['z_rgb'], ext_pack['z_wav']),
    'Fusion_128':    eval_head(heads_s42['Fusion_128 (Orig)'],     ext_pack['z_rgb'], ext_pack['z_wav']),
}
seen_ff_logits = {
    'EFFORT_128':    seen_logits['EFFORT_128 (4L CLIP)'][ff_seen_positions],
    'WolterWavelet': seen_logits['WolterWavelet_128 (Freq)'][ff_seen_positions],
    'LateEnsemble':  seen_logits['LateEnsemble (0.5/0.5)'][ff_seen_positions],
    'GatedFusion':   seen_logits['GatedFusion (Sample)'][ff_seen_positions],
    'MHA_128':       seen_logits['MHA_128 (TokenAttn)'][ff_seen_positions],
    'ConcatMatched': seen_logits['ConcatMatched (MLP)'][ff_seen_positions],
    'Fusion_128':    seen_logits['Fusion_128 (Orig)'][ff_seen_positions],
}

def audit_fairface(orig_indices, logits_dict):
    races   = [race_names[ff_val[i]['race']]     for i in orig_indices]
    genders = [gender_names[ff_val[i]['gender']] for i in orig_indices]
    ages    = [age_names[ff_val[i]['age']]       for i in orig_indices]
    out = {'n': len(orig_indices), 'models': {}}
    for mname, sc in logits_dict.items():
        preds = (sc >= 0.0).astype(int)
        k_tot = int(preds.sum()); n_tot = len(preds)
        lo, hi = wilson_ci(k_tot, n_tot)
        by_attr = {}
        for aname, avals in [('race', races), ('gender', genders), ('age', ages)]:
            grps = {}
            for g in sorted(set(avals)):
                mask = np.array([v == g for v in avals])
                kg = int(preds[mask].sum()); ng = int(mask.sum())
                glo, ghi = wilson_ci(kg, ng)
                grps[g] = {'fp': kg, 'n': ng, 'fpr': kg / ng, 'ci95': [glo, ghi]}
            fprs = [v['fpr'] for v in grps.values()]
            by_attr[aname] = {'groups': grps, 'max_fpr_gap': float(max(fprs) - min(fprs))}
        out['models'][mname] = {'fp': k_tot, 'n': n_tot, 'fpr': k_tot / n_tot, 'ci95': [lo, hi], 'attributes': by_attr}
    return out

ff_audit_seen_only = audit_fairface(ff_seen_orig_idx, seen_ff_logits)
ff_audit_ext_tail  = audit_fairface(ext_indices, ext_logits)
ff_audit_combined  = audit_fairface(
    ff_seen_orig_idx + ext_indices,
    {m: np.concatenate([seen_ff_logits[m], ext_logits[m]]) for m in ext_logits},
)

# ==============================================================================
# [FIX 3] RECONCILED CUDA-EVENT + WALL-CLOCK LATENCY BENCHMARK ON NVIDIA L4
# ==============================================================================
x_clip_1 = torch.randn(1, 3, 224, 224, device='cuda:0')
x_wav_1  = torch.randn(1, 3, 224, 224, device='cuda:0') * 255.0
z1       = torch.randn(1, 128, device='cuda:0')
w_pre    = gpu_dwt(x_wav_1)
mha_h    = heads_s42['MHA_128 (TokenAttn)']
gated_h  = heads_s42['GatedFusion (Sample)']

def bench_reconciled(fn, warmup=50, iters=300):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        # 1. Per-iteration CUDA Event GPU-only timings (mean & median)
        ev_times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ev_times.append(s.elapsed_time(e))
        # 2. Tight wall-clock loop (amortized host dispatch, synchronized at loop boundaries)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0 / iters
        return {
            'cuda_event_mean_ms': float(np.mean(ev_times)),
            'cuda_event_std_ms':  float(np.std(ev_times, ddof=1)),
            'cuda_event_p50_ms':  float(np.median(ev_times)),
            'wall_loop_mean_ms':  float(wall_ms),
        }

s_clip = torch.cuda.Stream()
s_wav  = torch.cuda.Stream()

def run_e2e_seq_mha():
    zr = effort_net.forward_features(x_clip_1)
    zw = forward_wav_feat_and_logit(x_wav_1)[0]
    return mha_h(zr, zw)

def run_e2e_seq_gated():
    zr = effort_net.forward_features(x_clip_1)
    zw = forward_wav_feat_and_logit(x_wav_1)[0]
    return gated_h(zr, zw)

def run_e2e_dual_stream_mha():
    with torch.cuda.stream(s_clip):
        zr = effort_net.forward_features(x_clip_1)
    with torch.cuda.stream(s_wav):
        zw = forward_wav_feat_and_logit(x_wav_1)[0]
    cur = torch.cuda.current_stream()
    cur.wait_stream(s_clip)
    cur.wait_stream(s_wav)
    return mha_h(zr, zw)

latency_v2 = {
    'gpu_name':           torch.cuda.get_device_name(0),
    'effort128':          bench_reconciled(lambda: effort_net.forward_features(x_clip_1)),
    'gpu_dwt_only':       bench_reconciled(lambda: gpu_dwt(x_wav_1)),
    'wav_cnn_only':       bench_reconciled(lambda: wav_net(w_pre)),
    'wav_full':           bench_reconciled(lambda: forward_wav_feat_and_logit(x_wav_1)),
    'mha128_head':        bench_reconciled(lambda: mha_h(z1, z1)),
    'gated_head':         bench_reconciled(lambda: gated_h(z1, z1)),
    'e2e_seq_mha':        bench_reconciled(run_e2e_seq_mha),
    'e2e_seq_gated':      bench_reconciled(run_e2e_seq_gated),
    'e2e_dualstream_mha': bench_reconciled(run_e2e_dual_stream_mha),
}

patch_out = {
    'png_only_all10': png_only_all10,
    'fairface_seen_test_only': ff_audit_seen_only,
    'fairface_external_tail_only': ff_audit_ext_tail,
    'fairface_zero_overlap_combined': ff_audit_combined,
    'latency_reconciled': latency_v2,
}
(OUT_DIR / 'metrics/paper2_asej_reviewer_patch.json').write_text(json.dumps(patch_out, indent=2), encoding='utf-8')

# ==============================================================================
# PRINT COMPACT SUMMARY — COPY & PASTE BACK FOR FINAL ASEJ SUBMISSION PACKAGE
# ==============================================================================
print('\n' + '='*110)
print('  PAPER 2 (ASEJ) REVIEWER PATCH RESULTS — COPY & PASTE THIS OUTPUT BACK')
print('='*110)
print('\n[1] COMPLETE PNG-ONLY CONTROL ON seen_test (ALL 10 MODELS, n=9,729)')
for mname, m in png_only_all10.items():
    print(f"  {mname:<26} | Acc={m['accuracy']*100:6.2f}% BalAcc={m['balanced_accuracy']*100:6.2f}% AUC={m['roc_auc']:.4f} EER={m['eer']*100:5.2f}% Brier={m['brier_score']:.4f} ECE={m['ece']:.4f}")

for tag, aud in [
    ('[2A] ZERO-LEAKAGE FAIRFACE (seen_test ONLY)', ff_audit_seen_only),
    ('[2B] ZERO-LEAKAGE FAIRFACE (EXTERNAL TAIL idx>=9500 ONLY)', ff_audit_ext_tail),
    ('[2C] ZERO-LEAKAGE FAIRFACE (COMBINED seen_test + EXTERNAL TAIL)', ff_audit_combined),
]:
    print(f"\n{tag} (n={aud['n']})")
    for mname, d in aud['models'].items():
        lo, hi = d['ci95']
        dr = d['attributes']['race']['max_fpr_gap']*100
        dg = d['attributes']['gender']['max_fpr_gap']*100
        da = d['attributes']['age']['max_fpr_gap']*100
        print(f"  {mname:<15} | FP={d['fp']:2d}/{d['n']} ({d['fpr']*100:4.2f}%, CI [{lo*100:.2f}, {hi*100:.2f}]) | dRace={dr:4.2f}% | dGender={dg:4.2f}% | dAge={da:4.2f}%")

print('\n[2D] COMBINED ZERO-LEAKAGE FAIRFACE SUBGROUP BREAKDOWN (EFFORT_128 vs GatedFusion vs MHA_128)')
for attr in ('race', 'gender', 'age'):
    print(f'  -- {attr.upper()} --')
    grps = sorted(ff_audit_combined['models']['EFFORT_128']['attributes'][attr]['groups'].keys())
    for g in grps:
        parts = []
        for mname in ('EFFORT_128', 'GatedFusion', 'MHA_128'):
            gd = ff_audit_combined['models'][mname]['attributes'][attr]['groups'][g]
            parts.append(f"{mname}={gd['fp']}/{gd['n']}({gd['fpr']*100:.2f}%[{gd['ci95'][0]*100:.2f},{gd['ci95'][1]*100:.2f}])")
        print(f"    {g:<16} | " + " | ".join(parts))

print('\n[3] RECONCILED NVIDIA L4 LATENCY (CUDA EVENT PER-ITER vs WALL-CLOCK LOOP, 50 warmup / 300 iters)')
for k, v in latency_v2.items():
    if isinstance(v, dict):
        fps_ev = 1000.0 / v['cuda_event_mean_ms']
        fps_wl = 1000.0 / v['wall_loop_mean_ms']
        print(f"  {k:<20} | CUDA_Event={v['cuda_event_mean_ms']:6.2f}±{v['cuda_event_std_ms']:4.2f} ms (p50={v['cuda_event_p50_ms']:5.2f}, {fps_ev:5.1f} FPS) | WallLoop={v['wall_loop_mean_ms']:6.2f} ms ({fps_wl:5.1f} FPS)")
sum_ev = latency_v2['effort128']['cuda_event_mean_ms'] + latency_v2['wav_full']['cuda_event_mean_ms'] + latency_v2['mha128_head']['cuda_event_mean_ms']
sum_wl = latency_v2['effort128']['wall_loop_mean_ms'] + latency_v2['wav_full']['wall_loop_mean_ms'] + latency_v2['mha128_head']['wall_loop_mean_ms']
print(f"  SUM CHECK (CLIP+Wav+MHA): CUDA_Event sum={sum_ev:.2f} ms vs E2E_Seq={latency_v2['e2e_seq_mha']['cuda_event_mean_ms']:.2f} ms vs DualStream={latency_v2['e2e_dualstream_mha']['cuda_event_mean_ms']:.2f} ms")
print(f"                            WallLoop   sum={sum_wl:.2f} ms vs E2E_Seq={latency_v2['e2e_seq_mha']['wall_loop_mean_ms']:.2f} ms vs DualStream={latency_v2['e2e_dualstream_mha']['wall_loop_mean_ms']:.2f} ms")
print('Saved JSON:', OUT_DIR / 'metrics/paper2_asej_reviewer_patch.json')
```
