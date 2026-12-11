# Colab Playbook — Paper 2 (*ASEJ*) Professor Review Closure Audit

> **Purpose:** Runs from a **fresh Colab GPU runtime (T4 or L4)** in **~4 minutes total with ZERO model retraining**, using your already-saved checkpoints and cached embeddings on Google Drive, to close every high-priority empirical point in `Revision_06.12.docx`:
>
> 1. **Zero-Leakage `seen_test_clean` Audit (Major #1):** Splits `seen_test` ($n=12,729$) into strictly untouched **`seen_test_clean`** (~11,050 images with **0%** Phase 1 train, **0%** Phase 1 checkpoint selection, **0%** Phase 2 train, **0%** Phase 2 dev) vs. the Phase-1-selection-overlap slice (~1,680 images), across all 9 models + cluster bootstrap 95% CIs.
> 2. **Counterfactual Phase 1 Epoch-Selection Proof (Major #1):** Re-evaluates every saved Phase 1 epoch checkpoint (`model_epoch_1..3.pth` for `EFFORT_128`, `model_epoch_1..5.pth` for `WolterWavelet2021_128`) on the Phase 1 validation subset with all `seen_test` rows removed (`dev \ seen_test`), proving whether the exact same epoch (`best.pth`) still wins without `seen_test`.
> 3. **External 6-Domain Stratified Bootstrap 95% CIs (Major #6):** 1,000 joint stratified bootstrap resamples across `LFW_Real` + all 6 unseen generators (and the 4 strictly untouched external generators) for macro Accuracy, macro AUC, `DiffFace`, and `StyleGAN1`.
> 4. **Complete Per-Dataset & Per-Generator Partition Table (Minor #6):** Exact row counts across all 4 authentic sources + 15 synthetic generators summing to `556,082`.
> 5. **Exact Software Stack & Environment Audit (Major #10):** Prints exact Python, PyTorch, CUDA, `pytorch-wavelets`, `PyWavelets`, `scikit-learn`, and CLIP versions.

---

## Cell 1: Fresh Runtime Setup — Mount Drive, Pull Repo, Install Stack, Extract Manifest + `val/` Only (~1 min)

```python
from google.colab import drive
drive.mount('/content/drive')

import gc, io, os, sys, csv, json, time, random, platform, subprocess
from pathlib import Path
from collections import Counter, defaultdict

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
    'scikit-learn', 'scipy', 'pillow', 'opencv-python-headless',
    'git+https://github.com/openai/CLIP.git',
], check=True)

import torch, torchvision, sklearn, scipy, pywt, cv2
import numpy as np
from PIL import Image
import pytorch_wavelets

assert torch.cuda.is_available(), 'Please select a GPU runtime (T4 or L4)!'
GPU_NAME = torch.cuda.get_device_name(0)
env_info = {
    'gpu': GPU_NAME,
    'python': platform.python_version(),
    'torch': torch.__version__,
    'cuda': torch.version.cuda,
    'cudnn': str(torch.backends.cudnn.version()),
    'torchvision': torchvision.__version__,
    'numpy': np.__version__,
    'sklearn': sklearn.__version__,
    'scipy': scipy.__version__,
    'pywt': pywt.__version__,
    'pytorch_wavelets': getattr(pytorch_wavelets, '__version__', 'installed'),
    'opencv': cv2.__version__,
    'repo_commit': subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip(),
}
print('=== ENVIRONMENT AUDIT ===')
for k, v in env_info.items():
    print(f'  {k:<18}: {v}')

DRIVE_RUNS = Path('/content/drive/MyDrive/deepfake_multidomain_v2_runs')
OUT_DIR    = Path('/content/drive/MyDrive/paper2_asej_effort_mha')
CACHE_FILE = OUT_DIR / 'cache/paper2_effort_wav_embeddings_v1.pt'
DATA_ROOT  = Path('/content/dataset/DatasetMultiDomainClean_v2')
DATA_ZIP   = Path('/content/drive/MyDrive/DatasetMultiDomainClean_v2/DatasetMultiDomainClean_v2.zip')

assert CACHE_FILE.is_file(), f'Missing cache: {CACHE_FILE}'
assert DATA_ZIP.is_file(),   f'Missing dataset zip: {DATA_ZIP}'

# Fast partial extraction: ONLY dataset_manifest.csv + val/* (~15-25 sec, skips 440K train images!)
if not (DATA_ROOT / 'dataset_manifest.csv').is_file() or not (DATA_ROOT / 'val/real').is_dir():
    Path('/content/dataset').mkdir(parents=True, exist_ok=True)
    print('Extracting ONLY dataset_manifest.csv + val/* from ZIP (~20 sec)...', flush=True)
    subprocess.run([
        '7z', 'x', str(DATA_ZIP),
        'DatasetMultiDomainClean_v2/dataset_manifest.csv',
        'DatasetMultiDomainClean_v2/val/*',
        '-o/content/dataset/', '-y',
    ], check=False, stdout=subprocess.DEVNULL)
    if not (DATA_ROOT / 'dataset_manifest.csv').is_file():
        # Fallback if ZIP has no top-level folder prefix
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            '7z', 'x', str(DATA_ZIP),
            'dataset_manifest.csv', 'val/*',
            f'-o{DATA_ROOT}/', '-y',
        ], check=True, stdout=subprocess.DEVNULL)

assert (DATA_ROOT / 'dataset_manifest.csv').is_file(), 'dataset_manifest.csv not found after extraction!'
assert (DATA_ROOT / 'val/real').is_dir(), 'val/real not found after extraction!'

cache = torch.load(CACHE_FILE, map_location='cpu', weights_only=False)
print(f"Loaded cache cleanly: seen_test={len(cache['seen_test']['y']):,}, seen_test_meta={len(cache['seen_test_meta']):,}")

# Locate Phase 1 run folders and saved epoch checkpoints
effort_run = sorted(DRIVE_RUNS.glob('effort128_frozen_multilayer_v2_logo_*'))[-1]
wav_run    = sorted(DRIVE_RUNS.glob('wolter_wavelet128_v2_logo_forensic_*'))[-1]
print('\nPhase 1 EFFORT run :', effort_run)
print('  Checkpoints      :', [p.name for p in sorted((effort_run / 'checkpoints').glob('*.pth'))])
if (effort_run / 'checkpoints/best_selection_metadata.json').is_file():
    print('  best_selection   :', (effort_run / 'checkpoints/best_selection_metadata.json').read_text())

print('\nPhase 1 Wavelet run:', wav_run)
print('  Checkpoints      :', [p.name for p in sorted((wav_run / 'checkpoints').glob('*.pth'))])
if (wav_run / 'checkpoints/best_selection_metadata.json').is_file():
    print('  best_selection   :', (wav_run / 'checkpoints/best_selection_metadata.json').read_text())
```

---

## Cell 2: Zero-Leakage `seen_test_clean` Audit + External 6-Domain Bootstrap 95% CIs + Complete Dataset Table (~30–45 sec)

```python
from sklearn.metrics import roc_auc_score, accuracy_score
from models.mha.ablation_heads import build_ablation_head
from tools.paper1_revision_suite import compute_exact_metrics, cluster_bootstrap_ci

# -------------------------------------------------------------------------
# 1. Reconstruct EXACT deterministic Phase 1 LOGO dev split & Phase 2 splits
# -------------------------------------------------------------------------
LOGO_HOLDOUT_DEV_GENS = {'sdxl_refine', 'diffface'}
src_manifest = DATA_ROOT / 'dataset_manifest.csv'

def norm_rel(p_str: str) -> str:
    parts = Path(p_str.replace('\\', '/')).parts
    for i, tok in enumerate(parts):
        if tok in ('train', 'val'):
            return '/'.join(parts[i:])
    return '/'.join(parts[-3:])

all_rows = []
dev_unseen_fakes, dev_in_domain_fakes, dev_reals = [], [], []
val_seen_rows = []

with open(src_manifest, newline='', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rel = norm_rel(r['relative_path'])
        lbl = int(r['label'])
        gen = r['generator']
        src = r['dataset_source']
        raw_id = (r.get('identity_id') or '').strip()
        ident = r['sample_id'] if (not raw_id or raw_id.lower() in ('unknown', 'none', 'na', 'null')) else raw_id
        rec = {
            'rel': rel,
            'path': str((DATA_ROOT / r['relative_path']).resolve()),
            'label': lbl, 'split': r['split'], 'source': src, 'generator': gen, 'identity_id': ident,
        }
        all_rows.append(rec)
        if r['split'] != 'train':
            if lbl == 0:
                dev_reals.append(rec)
                val_seen_rows.append(rec)
            elif gen.lower() in LOGO_HOLDOUT_DEV_GENS:
                dev_unseen_fakes.append(rec)
            else:
                dev_in_domain_fakes.append(rec)
                val_seen_rows.append(rec)

# Exact Phase 1 LOGO dev subset (matches COLAB_TRAIN_MULTIDOMAIN_V2_L4.md Cell 2 line-for-line!)
rng_p1 = random.Random(42)
rng_p1.shuffle(dev_in_domain_fakes)
p1_dev_fakes = dev_unseen_fakes + dev_in_domain_fakes[:len(dev_unseen_fakes)]

reals_by_src = {}
for r in dev_reals:
    reals_by_src.setdefault(r['source'], []).append(r)
per_src_quota = len(p1_dev_fakes) // len(reals_by_src) + 1
p1_dev_reals = []
for src_k, items in sorted(reals_by_src.items()):
    rng_p1.shuffle(items)
    p1_dev_reals.extend(items[:per_src_quota])
p1_dev_reals = p1_dev_reals[:len(p1_dev_fakes)]

p1_dev_all = p1_dev_reals + p1_dev_fakes
p1_dev_rels = {r['rel'] for r in p1_dev_all}
print(f"Reconstructed Phase 1 LOGO dev: total={len(p1_dev_all):,} (real={len(p1_dev_reals):,}, fake={len(p1_dev_fakes):,})")

# Exact Phase 2 split reconstruction (matches COLAB_PAPER2_ASEJ_EFFORT_WAVELET_MHA_L4.md Cell 1!)
rng_p2 = random.Random(42)
buckets = {}
for rec in val_seen_rows:
    buckets.setdefault((rec['label'], rec['generator'] if rec['label'] == 1 else rec['source']), []).append(rec)

fusion_train_rows, fusion_dev_rows, seen_test_rows_check = [], [], []
for key, items in sorted(buckets.items()):
    by_id = {}
    for it in items:
        by_id.setdefault(it['identity_id'], []).append(it)
    ids = sorted(by_id.keys())
    rng_p2.shuffle(ids)
    n_id = len(ids)
    n_tr, n_dv = int(0.70 * n_id), int(0.15 * n_id)
    for iid in ids[:n_tr]:            fusion_train_rows.extend(by_id[iid])
    for iid in ids[n_tr:n_tr + n_dv]: fusion_dev_rows.extend(by_id[iid])
    for iid in ids[n_tr + n_dv:]:     seen_test_rows_check.extend(by_id[iid])

seen_meta = cache['seen_test_meta']
seen_rels_cache = [norm_rel(r['path']) for r in seen_meta]
seen_rels_check = [r['rel'] for r in seen_test_rows_check]
assert seen_rels_cache == seen_rels_check, 'Mismatch between cached seen_test_meta and reconstructed split!'
print(f"Verified 100% exact sample-for-sample match with cached seen_test ({len(seen_meta):,} rows)!")

overlap_mask = np.array([rel in p1_dev_rels for rel in seen_rels_cache], dtype=bool)
clean_mask   = ~overlap_mask
n_ov = int(overlap_mask.sum())
n_cl = int(clean_mask.sum())
y_seen = cache['seen_test']['y'].numpy()
print(f"seen_test breakdown: Total={len(y_seen):,} | Phase-1-dev overlap={n_ov:,} ({n_ov/len(y_seen)*100:.2f}%) | "
      f"STRICTLY ZERO-OVERLAP seen_test_clean={n_cl:,} (Real={(y_seen[clean_mask]==0).sum():,}, Fake={(y_seen[clean_mask]==1).sum():,})")

# -------------------------------------------------------------------------
# 2. Load saved seed-42 fusion heads & evaluate ALL models on seen_test_clean
# -------------------------------------------------------------------------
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

model_fns = {
    'EFFORT_128 (4L CLIP)':  lambda p: p['logit_rgb'].numpy(),
    'Wolter2021_128 (Freq)': lambda p: p['logit_wav'].numpy(),
    'LateEnsemble (0.5)':    lambda p: 0.5 * p['logit_rgb'].numpy() + 0.5 * p['logit_wav'].numpy(),
}
for lbl, h in heads_s42.items():
    model_fns[lbl] = (lambda p, hh=h: eval_head(hh, p))

cluster_ids_clean = [seen_meta[i]['identity_id'] for i in range(len(seen_meta)) if clean_mask[i]]

zero_overlap_audit = {}
print('\n=== STRICTLY ZERO-OVERLAP seen_test_clean AUDIT (Seed 42) ===')
print(f"{'Model':<24} | {'Full (12,729)':<16} | {'Clean (0% Ov)':<22} | {'Overlap-Only':<15} | {'Clean 95% CI Acc / EER'}")
print('-' * 112)
for mname, fn in model_fns.items():
    sl = fn(cache['seen_test'])
    m_full  = compute_exact_metrics(y_seen, sl)
    m_clean = compute_exact_metrics(y_seen[clean_mask], sl[clean_mask])
    m_ov    = compute_exact_metrics(y_seen[overlap_mask], sl[overlap_mask])
    ci_cl   = cluster_bootstrap_ci(y_seen[clean_mask], sl[clean_mask], cluster_ids_clean, n_boot=1000, seed=42)
    zero_overlap_audit[mname] = {
        'full': m_full, 'clean_zero_overlap': m_clean, 'overlap_only': m_ov, 'clean_cluster_ci': ci_cl
    }
    print(f"{mname:<24} | {m_full['accuracy']*100:6.2f}% / {m_full['eer']*100:4.2f}% | "
          f"{m_clean['accuracy']*100:6.2f}% / EER {m_clean['eer']*100:4.2f}% / B {m_clean['brier_score']:.4f} | "
          f"{m_ov['accuracy']*100:6.2f}% / {m_ov['eer']*100:4.2f}% | "
          f"[{ci_cl['accuracy'][0]*100:.2f}, {ci_cl['accuracy'][1]*100:.2f}] / "
          f"[{ci_cl['eer'][0]*100:.2f}, {ci_cl['eer'][1]*100:.2f}]")

# -------------------------------------------------------------------------
# 3. External 6-Domain & 4-Domain Stratified Bootstrap 95% CIs (1,000 resamples)
# -------------------------------------------------------------------------
DOMAIN_NAMES = ['LDM', 'SDXL_Refine', 'DiffFace', 'Midjourney', 'Imagic', 'StyleGAN']
EXT4_DOMAINS = ['LDM', 'Midjourney', 'Imagic', 'StyleGAN']  # 4 strictly untouched external zero-shot generators
N_BOOT = 1000

rng_b = np.random.default_rng(42)
boot_idx_r = rng_b.integers(0, 1000, size=(N_BOOT, 1000))
boot_idx_f = {g: rng_b.integers(0, 1000, size=(N_BOOT, 1000)) for g in DOMAIN_NAMES}
y_pair = np.array([0]*1000 + [1]*1000)

def ci95(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {'mean': float(np.mean(arr)), 'ci_low': float(lo), 'ci_high': float(hi)}

ext_boot_cis = {}
print('\n=== EXTERNAL 6-DOMAIN & STRICT-4-EXTERNAL STRATIFIED BOOTSTRAP 95% CIs (JPEG Q=85, Seed 42, 1,000 Resamples) ===')
print(f"{'Model':<24} | {'6-Dom Acc 95% CI':<20} | {'6-Dom AUC 95% CI':<20} | {'4-Ext Acc 95% CI':<20} | {'DiffFace Acc CI':<18} | {'StyleGAN1 AUC / Acc CI'}")
print('-' * 136)
for mname, fn in model_fns.items():
    lr = fn(cache['unseen_q85']['LFW_Real'])
    lf_map = {g: fn(cache['unseen_q85'][g]) for g in DOMAIN_NAMES}
    acc6_b, auc6_b, acc4_b, auc4_b = [], [], [], []
    per_dom_acc = {g: [] for g in DOMAIN_NAMES}
    per_dom_auc = {g: [] for g in DOMAIN_NAMES}
    sg_fr_b = []

    for b in range(N_BOOT):
        sr = lr[boot_idx_r[b]]
        r_ok = (sr < 0.0).mean()
        d_accs, d_aucs = {}, {}
        for g in DOMAIN_NAMES:
            sf = lf_map[g][boot_idx_f[g][b]]
            f_ok = (sf >= 0.0).mean()
            acc_g = 0.5 * (r_ok + f_ok)
            auc_g = roc_auc_score(y_pair, np.concatenate([sr, sf]))
            d_accs[g] = acc_g
            d_aucs[g] = auc_g
            per_dom_acc[g].append(acc_g)
            per_dom_auc[g].append(auc_g)
            if g == 'StyleGAN':
                sg_fr_b.append(f_ok)
        acc6_b.append(np.mean(list(d_accs.values())))
        auc6_b.append(np.mean(list(d_aucs.values())))
        acc4_b.append(np.mean([d_accs[g] for g in EXT4_DOMAINS]))
        auc4_b.append(np.mean([d_aucs[g] for g in EXT4_DOMAINS]))

    res = {
        'macro6_acc': ci95(acc6_b), 'macro6_auc': ci95(auc6_b),
        'ext4_acc': ci95(acc4_b),   'ext4_auc': ci95(auc4_b),
        'stylegan_fr': ci95(sg_fr_b),
        'per_domain': {g: {'acc': ci95(per_dom_acc[g]), 'auc': ci95(per_dom_auc[g])} for g in DOMAIN_NAMES},
    }
    ext_boot_cis[mname] = res
    df_ci = res['per_domain']['DiffFace']['acc']
    sg_au = res['per_domain']['StyleGAN']['auc']
    sg_ac = res['per_domain']['StyleGAN']['acc']
    print(f"{mname:<24} | [{res['macro6_acc']['ci_low']*100:5.2f}, {res['macro6_acc']['ci_high']*100:5.2f}]%    | "
          f"[{res['macro6_auc']['ci_low']:.4f}, {res['macro6_auc']['ci_high']:.4f}]   | "
          f"[{res['ext4_acc']['ci_low']*100:5.2f}, {res['ext4_acc']['ci_high']*100:5.2f}]%    | "
          f"[{df_ci['ci_low']*100:5.2f}, {df_ci['ci_high']*100:5.2f}]%  | "
          f"[{sg_au['ci_low']:.4f},{sg_au['ci_high']:.4f}] / [{sg_ac['ci_low']*100:5.2f},{sg_ac['ci_high']*100:5.2f}]%")

# -------------------------------------------------------------------------
# 4. Complete Per-Dataset & Per-Generator Accounting Table (Minor #6)
# -------------------------------------------------------------------------
ft_set = {r['rel'] for r in fusion_train_rows}
fd_set = {r['rel'] for r in fusion_dev_rows}
st_set = set(seen_rels_cache)
st_clean_set = {seen_rels_cache[i] for i in range(len(seen_rels_cache)) if clean_mask[i]}

acct = defaultdict(lambda: Counter())
for r in all_rows:
    key = (r['label'], r['source'] if r['label'] == 0 else r['generator'])
    if r['split'] == 'train':
        if r['label'] == 1 and r['generator'].lower() in LOGO_HOLDOUT_DEV_GENS:
            acct[key]['logo_quarantine_train'] += 1
        else:
            acct[key]['phase1_train'] += 1
    else:
        if r['label'] == 1 and r['generator'].lower() in LOGO_HOLDOUT_DEV_GENS:
            acct[key]['logo_unseen_val'] += 1
        else:
            if r['rel'] in ft_set: acct[key]['fusion_train'] += 1
            elif r['rel'] in fd_set: acct[key]['fusion_dev'] += 1
            elif r['rel'] in st_set:
                acct[key]['seen_test'] += 1
                if r['rel'] in st_clean_set:
                    acct[key]['seen_test_clean'] += 1
    acct[key]['total'] += 1

print('\n=== COMPLETE 556,082-IMAGE DATASET ACCOUNTING TABLE ===')
print(f"{'Class':<6} {'Source / Generator':<18} | {'P1 Train':>9} | {'LOGO Q-Tr':>9} | {'Fus Train':>9} | {'Fus Dev':>8} | {'SeenTest':>8} | {'CleanST':>8} | {'LOGO Val':>8} | {'Total':>9}")
print('-' * 116)
totals = Counter()
dataset_table = []
for (lbl, name), c in sorted(acct.items(), key=lambda kv: (kv[0][0], -kv[1]['total'], kv[0][1])):
    cname = 'Real' if lbl == 0 else 'Fake'
    print(f"{cname:<6} {name:<18} | {c['phase1_train']:9,d} | {c['logo_quarantine_train']:9,d} | "
          f"{c['fusion_train']:9,d} | {c['fusion_dev']:8,d} | {c['seen_test']:8,d} | "
          f"{c['seen_test_clean']:8,d} | {c['logo_unseen_val']:8,d} | {c['total']:9,d}")
    for k, v in c.items():
        totals[k] += v
    dataset_table.append({'class': cname, 'name': name, **dict(c)})
print('-' * 116)
print(f"{'TOTAL':<25} | {totals['phase1_train']:9,d} | {totals['logo_quarantine_train']:9,d} | "
      f"{totals['fusion_train']:9,d} | {totals['fusion_dev']:8,d} | {totals['seen_test']:8,d} | "
      f"{totals['seen_test_clean']:8,d} | {totals['logo_unseen_val']:8,d} | {totals['total']:9,d}")
```

---

## Cell 3: Counterfactual Phase 1 Epoch-Selection Proof (`dev \ seen_test`, ~2–3 min on L4 / ~4 min on T4)

Evaluates EVERY saved Phase 1 epoch checkpoint (`model_epoch_*.pth` + `best.pth`) of `EFFORT_128` and `WolterWavelet2021_128` on:
1. Full Phase 1 LOGO `dev` (`14,608` images),
2. **Strictly `seen_test`-Excluded Phase 1 LOGO `dev \ seen_test`** (~12,920 images — ZERO `seen_test` samples),
3. **Pure Unseen LOGO `dev`** (`SDXL_Refine` + `DiffFace` vs. `dev_reals \ seen_test`),

to prove mathematically whether the exact same winning epoch (`best.pth`) is selected when `seen_test` is completely excluded from Phase 1 validation!

```python
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from data.transforms.clip_forensic_transforms import CLIPForensicValTransform
from evaluation.checkpoint_loader import CheckpointLoader

seen_rel_set = set(seen_rels_cache)
# Mask inside p1_dev_all:
#   - not_in_seen_test: strictly excludes every seen_test image from Phase 1 validation!
#   - pure_unseen_logo: only quarantined SDXL_Refine/DiffFace fakes + reals not in seen_test!
p1_y = np.array([r['label'] for r in p1_dev_all], dtype=int)
mask_no_seen = np.array([r['rel'] not in seen_rel_set for r in p1_dev_all], dtype=bool)
mask_unseen_logo = np.array([
    (r['rel'] not in seen_rel_set) and (r['label'] == 0 or r['generator'].lower() in LOGO_HOLDOUT_DEV_GENS)
    for r in p1_dev_all
], dtype=bool)

print(f"Phase 1 dev audit subsets: Full={len(p1_dev_all):,} | "
      f"Strict dev\\seen_test={int(mask_no_seen.sum()):,} (removed {int((~mask_no_seen).sum()):,} seen_test imgs) | "
      f"Pure Unseen LOGO (no seen_test)={int(mask_unseen_logo.sum()):,}")

clip_tf = CLIPForensicValTransform(size=224)
wav_tf  = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
])

class P1DevDS(Dataset):
    def __init__(self, rows, mode='clip'):
        self.rows, self.mode = rows, mode
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        im = Image.open(self.rows[idx]['path']).convert('RGB')
        if self.mode == 'clip':
            return clip_tf(im)
        im_w = wav_tf(im)
        return torch.from_numpy(np.array(im_w, dtype=np.float32).transpose(2, 0, 1))

def score_effort_ckpt(ckpt_path, dl):
    tr = CheckpointLoader(str(ckpt_path), device='cuda:0').load()
    net = tr.model.eval()
    # Use FP32 for exact parity with Phase 1 validation (--val_precision fp32)
    scores = []
    with torch.no_grad():
        for xb in dl:
            xb = xb.cuda(non_blocking=True)
            feat = net.forward_features(xb).float()
            logit = net.fc(feat).flatten().float()
            scores.append(logit.cpu().numpy())
    del tr, net
    gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(scores)

def score_wav_ckpt(ckpt_path, dl):
    tr = CheckpointLoader(str(ckpt_path), device='cuda:0').load()
    net = tr.model.eval()
    dwt = tr._get_gpu_wavelet_backend()
    scores = []
    with torch.no_grad():
        for xb in dl:
            xb = xb.cuda(non_blocking=True)
            w = dwt(xb)
            logit = net(w).flatten().float()
            scores.append(logit.cpu().numpy())
    del tr, net, dwt
    gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(scores)

def audit_phase1_epochs(name, run_dir, mode, scorer_fn, bs=128):
    ckpt_dir = run_dir / 'checkpoints'
    ckpts = sorted(ckpt_dir.glob('model_epoch_*.pth'), key=lambda p: int(p.stem.split('_')[-1]))
    if (ckpt_dir / 'best.pth').is_file():
        ckpts.append(ckpt_dir / 'best.pth')
    dl = DataLoader(P1DevDS(p1_dev_all, mode=mode), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    rows_out = []
    print(f"\n=== COUNTERFACTUAL EPOCH SELECTION: {name} ===")
    col_nos = 'dev\\seen_test AUC / Acc'
    print(f"{'Checkpoint':<22} | {'Full Dev AUC / Acc':<20} | {col_nos:<24} | {'Unseen-LOGO (no ST) AUC'}")
    print('-' * 95)
    for cp in ckpts:
        t0 = time.time()
        sc = scorer_fn(cp, dl)
        auc_full = roc_auc_score(p1_y, sc)
        acc_full = accuracy_score(p1_y, (sc >= 0.0).astype(int)) * 100
        auc_nos  = roc_auc_score(p1_y[mask_no_seen], sc[mask_no_seen])
        acc_nos  = accuracy_score(p1_y[mask_no_seen], (sc[mask_no_seen] >= 0.0).astype(int)) * 100
        auc_unl  = roc_auc_score(p1_y[mask_unseen_logo], sc[mask_unseen_logo])
        rows_out.append({
            'checkpoint': cp.name,
            'full_dev_auc': float(auc_full), 'full_dev_acc': float(acc_full),
            'no_seen_test_auc': float(auc_nos), 'no_seen_test_acc': float(acc_nos),
            'unseen_logo_no_st_auc': float(auc_unl),
        })
        print(f"{cp.name:<22} | {auc_full:.6f} / {acc_full:6.2f}%  | {auc_nos:.6f} / {acc_nos:6.2f}%      | {auc_unl:.6f}  ({time.time()-t0:.1f}s)")
    ep_only = [r for r in rows_out if r['checkpoint'].startswith('model_epoch_')]
    if ep_only:
        win_full = max(ep_only, key=lambda r: r['full_dev_auc'])['checkpoint']
        win_nos  = max(ep_only, key=lambda r: r['no_seen_test_auc'])['checkpoint']
        win_unl  = max(ep_only, key=lambda r: r['unseen_logo_no_st_auc'])['checkpoint']
        print(f"  --> Winner on FULL dev          : {win_full}")
        print(f"  --> Winner on STRICT dev\\seen   : {win_nos}  (IDENTICAL={win_full == win_nos})")
        print(f"  --> Winner on Unseen LOGO only  : {win_unl}")
    return rows_out

# NOTE: EFFORT_128 uses CLIP ViT-L/14; bs=128 on L4, bs=64 on T4
bs_clip = 64 if 'T4' in GPU_NAME.upper() else 128
cf_effort = audit_phase1_epochs('EFFORT_128 (4L CLIP)', effort_run, 'clip', score_effort_ckpt, bs=bs_clip)
cf_wav    = audit_phase1_epochs('Wolter2021_128 (Freq)', wav_run,    'wav',  score_wav_ckpt,    bs=256)

# Save full professor audit JSON to Google Drive
audit_payload = {
    'env_info': env_info,
    'seen_test_split_counts': {
        'total': int(len(y_seen)),
        'phase1_dev_overlap': n_ov,
        'strictly_zero_overlap_clean': n_cl,
        'clean_real': int((y_seen[clean_mask] == 0).sum()),
        'clean_fake': int((y_seen[clean_mask] == 1).sum()),
    },
    'zero_overlap_seen_test_audit': zero_overlap_audit,
    'external_bootstrap_95ci_q85': ext_boot_cis,
    'dataset_accounting_table': dataset_table,
    'counterfactual_epoch_selection': {
        'EFFORT_128': cf_effort,
        'Wolter2021_128': cf_wav,
    },
}
out_json = OUT_DIR / 'metrics/paper2_professor_audit.json'
out_json.write_text(json.dumps(audit_payload, indent=2), encoding='utf-8')
print(f'\nSaved complete professor audit report -> {out_json}')
```
