# -*- coding: utf-8 -*-
"""Render crisp publication-grade Figure 1 for Paper 2 (ASEJ):
Frozen 4-Layer CLIP ViT-L/14 (EFFORT_128, r=0) + GPU 3-Level Haar Wavelet CNN -> MHA_128 & GatedFusion.
Synced with exact 4-seed Table 4 means, zero-leakage FairFace (n=2,869), and reconciled L4/T4 latency.
"""
import tempfile
import subprocess
from pathlib import Path
from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATHS = [
    REPO_ROOT / "manuscript" / "paper2_asej" / "artifacts" / "figures" / "fig1_architecture.png",
    REPO_ROOT / "manuscript" / "paper2_asej" / "overleaf_ready" / "figures" / "fig1_architecture.png",
]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; background: #ffffff; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
  svg text { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="680" viewBox="0 0 1440 680">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arr-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c2410c"/>
    </marker>
    <marker id="arr-grey" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>

  <rect width="1440" height="680" fill="#ffffff"/>

  <!-- Main Title -->
  <text x="720" y="34" text-anchor="middle" font-size="19" font-weight="700" fill="#0f172a">
    Cross-Paradigm Facial Synthetic-Image Architecture: Frozen 4-Layer CLIP + Haar Wavelet CNN → Sample-Dependent Fusion
  </text>

  <!-- Input Box -->
  <rect x="18" y="268" width="160" height="142" rx="12" fill="#f8fafc" stroke="#475569" stroke-width="1.9"/>
  <text x="98" y="308" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">Input RGB Face</text>
  <text x="98" y="335" text-anchor="middle" font-size="13" font-weight="600" fill="#334155">224 × 224 × 3</text>
  <text x="98" y="360" text-anchor="middle" font-size="12" fill="#475569">CLIP Bicubic Norm</text>
  <text x="98" y="382" text-anchor="middle" font-size="12" fill="#475569">Wavelet Bilinear</text>

  <!-- Phase 1 Dashed Container -->
  <rect x="204" y="56" width="626" height="596" rx="14" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="7,5"/>
  <text x="517" y="82" text-anchor="middle" font-size="14.5" font-weight="700" fill="#334155">
    Phase 1: Independent Foundation &amp; Spectral Experts (Strictly Frozen in Phase 2)
  </text>

  <!-- Branch 1: Frozen 4-Layer CLIP ViT-L/14 -->
  <rect x="224" y="102" width="266" height="202" rx="12" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.9"/>
  <text x="357" y="131" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">Foundation Expert (EFFORT_128)</text>
  <text x="357" y="153" text-anchor="middle" font-size="12.6" font-weight="700" fill="#1e3a8a">Frozen CLIP ViT-L/14 (304.47M, r=0)</text>
  <text x="357" y="180" text-anchor="middle" font-size="12.2" fill="#334155">4-Block Multi-Layer [CLS] Hooks:</text>
  <text x="357" y="201" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1d4ed8">B5 13.0% • B11 38.4% • B17 32.1% • B23 16.5%</text>
  <text x="357" y="226" text-anchor="middle" font-size="12.2" fill="#334155">Softmax Σ α_l LN(CLS_l) [1024-D]</text>
  <text x="357" y="248" text-anchor="middle" font-size="12.2" fill="#334155">Concat Final LN(CLIP_proj) [768-D]</text>
  <text x="357" y="276" text-anchor="middle" font-size="12.4" font-weight="700" fill="#0f172a">Descriptor: 1,792-D (70.5% Middle)</text>

  <!-- EFFORT 128-D Bottleneck -->
  <rect x="530" y="122" width="280" height="162" rx="12" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.9"/>
  <text x="670" y="152" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">128-D Forensic Projection</text>
  <text x="670" y="180" text-anchor="middle" font-size="12.3" fill="#1e293b">Linear(1792→256) + LN + GELU</text>
  <text x="670" y="202" text-anchor="middle" font-size="12.3" fill="#1e293b">Drop(0.4) → Linear(256→128) + LN</text>
  <text x="670" y="226" text-anchor="middle" font-size="12" fill="#334155">Loss: Smoothed BCE + Contrastive</text>
  <text x="670" y="254" text-anchor="middle" font-size="12.3" font-weight="700" fill="#1e3a8a">502,404 Head Params (Frozen)</text>

  <!-- Branch 2: 3-Level Haar WPD -->
  <rect x="224" y="336" width="266" height="132" rx="12" fill="#fff7ed" stroke="#c2410c" stroke-width="1.9"/>
  <text x="357" y="366" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">3-Level Haar WPD (GPU, db1)</text>
  <text x="357" y="393" text-anchor="middle" font-size="12.4" fill="#334155">Reflect Padding + signed_log1p(C)</text>
  <text x="357" y="416" text-anchor="middle" font-size="12.4" fill="#334155">3 × 4³ = 192 Spectral Sub-Bands</text>
  <text x="357" y="442" text-anchor="middle" font-size="12.6" font-weight="700" fill="#9a3412">Wavelet Tensor: 192 × 28 × 28</text>

  <!-- Wavelet CNN Backbone -->
  <rect x="224" y="498" width="266" height="132" rx="12" fill="#ffedd5" stroke="#c2410c" stroke-width="1.9"/>
  <text x="357" y="528" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">Wavelet CNN (Wolter2021_128)</text>
  <text x="357" y="555" text-anchor="middle" font-size="12.3" fill="#334155">4×[Conv3×3 + BN + ReLU + Pool]</text>
  <text x="357" y="578" text-anchor="middle" font-size="12.4" fill="#334155">192 → 64 → 128 → 256 → 512</text>
  <text x="357" y="602" text-anchor="middle" font-size="12.4" fill="#334155">GlobalAvgPool → 512-D</text>

  <!-- Frequency 128-D Bottleneck -->
  <rect x="530" y="498" width="280" height="132" rx="12" fill="#fed7aa" stroke="#c2410c" stroke-width="1.9"/>
  <text x="670" y="530" text-anchor="middle" font-size="14.2" font-weight="700" fill="#0f172a">128-D Spectral Bottleneck</text>
  <text x="670" y="558" text-anchor="middle" font-size="12.5" fill="#1e293b">Linear(512 → 128) + ReLU</text>
  <text x="670" y="581" text-anchor="middle" font-size="12.2" fill="#334155">Dropout(0.5) during Phase 1</text>
  <text x="670" y="606" text-anchor="middle" font-size="12.4" font-weight="700" fill="#9a3412">1,727,424 Params (Frozen)</text>

  <!-- Phase 2 Dashed Container -->
  <rect x="908" y="56" width="512" height="596" rx="14" fill="none" stroke="#15803d" stroke-width="1.7" stroke-dasharray="7,5"/>
  <text x="1164" y="82" text-anchor="middle" font-size="14.5" font-weight="700" fill="#166534">
    Phase 2: Held-Out Out-of-Sample Fusion (29.7 FPS L4 / 14.6 FPS T4)
  </text>

  <!-- MHA_128 Block -->
  <rect x="930" y="102" width="468" height="252" rx="12" fill="#f0fdf4" stroke="#15803d" stroke-width="1.9"/>
  <text x="1164" y="132" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">
    MHA_128 (TokenAttentionFusion, 199,425 params)
  </text>
  <text x="1164" y="164" text-anchor="middle" font-size="12.5" fill="#1e293b">1. LayerNorm(X_s), LayerNorm(X_f) → [CLS, X_s, X_f] (L=3)</text>
  <text x="1164" y="189" text-anchor="middle" font-size="12.5" fill="#1e293b">2. Add Learnable Modality-Type Embeddings (3 × 128)</text>
  <text x="1164" y="214" text-anchor="middle" font-size="12.5" fill="#1e293b">3. 4-Head Self-Attention (D_k=32, softmax over L=3)</text>
  <text x="1164" y="239" text-anchor="middle" font-size="12.5" fill="#1e293b">4. Residual + LN → FFN(128→512→128, GELU) + LN</text>
  <text x="1164" y="264" text-anchor="middle" font-size="12.5" fill="#1e293b">5. Read [CLS] → Linear(128 → 1) Forgery Logit</text>
  <text x="1164" y="298" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">4-Seed 6-Dom: 94.93% ± 0.08% • #1 Bal. ECE (0.0755)</text>
  <text x="1164" y="322" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">#1 Fisher Separability (5.57) • 0.21% FairFace FPR (n=2,869)</text>

  <!-- GatedFusion + Controls Block -->
  <rect x="930" y="380" width="468" height="250" rx="12" fill="#faf5ff" stroke="#7e22ce" stroke-width="1.9"/>
  <text x="1164" y="410" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">
    GatedFusion &amp; Near-Exact Capacity Controls (Same X_s, X_f)
  </text>
  <text x="1164" y="442" text-anchor="middle" font-size="12.4" font-weight="700" fill="#581c87">• GatedFusion (41,987 params): Softmax gate g(X_s‖X_f)</text>
  <text x="1164" y="464" text-anchor="middle" font-size="12" fill="#475569">95.14% 6-Dom • 99.43% SDXL/Imagic • 95.70% DiffFace • 1.05% LFW FPR</text>
  <text x="1164" y="492" text-anchor="middle" font-size="12.3" fill="#1e293b">• ConcatMatchedMLP (198,017; 0.993×): 256→384→256→1</text>
  <text x="1164" y="516" text-anchor="middle" font-size="12.3" fill="#1e293b">• NoAttnFFN (198,657; 0.996×): Proj(256→128) + ResFFN</text>
  <text x="1164" y="540" text-anchor="middle" font-size="12.3" fill="#1e293b">• LinearMix (198,785; 0.997×): Linear cross-mix + FFN</text>
  <text x="1164" y="564" text-anchor="middle" font-size="12.3" fill="#1e293b">• Fusion_128 (107,009; 95.17%) &amp; LateEnsemble (0 params)</text>
  <text x="1164" y="596" text-anchor="middle" font-size="11.8" font-style="italic" fill="#475569">Trained out-of-sample on 58,103 held-out images (4 seeds, 0% Phase-1 overlap)</text>

  <!-- Phase 1 Internal Arrows -->
  <line x1="178" y1="308" x2="220" y2="210" stroke="#334155" stroke-width="2.1" marker-end="url(#arr-dark)"/>
  <line x1="178" y1="362" x2="220" y2="398" stroke="#334155" stroke-width="2.1" marker-end="url(#arr-dark)"/>
  <line x1="357" y1="468" x2="357" y2="494" stroke="#334155" stroke-width="2.1" marker-end="url(#arr-dark)"/>
  <line x1="490" y1="203" x2="526" y2="203" stroke="#334155" stroke-width="2.1" marker-end="url(#arr-dark)"/>
  <line x1="490" y1="564" x2="526" y2="564" stroke="#334155" stroke-width="2.1" marker-end="url(#arr-dark)"/>

  <!-- Clean Routed Cross-Phase Arrows -->
  <line x1="810" y1="188" x2="926" y2="188" stroke="#1d4ed8" stroke-width="2.2" marker-end="url(#arr-blue)"/>
  <path d="M 810 220 L 860 220 L 860 458 L 926 458" fill="none" stroke="#64748b" stroke-width="1.9" marker-end="url(#arr-grey)"/>
  <path d="M 810 544 L 882 544 L 882 276 L 926 276" fill="none" stroke="#c2410c" stroke-width="2.2" marker-end="url(#arr-orange)"/>
  <line x1="810" y1="580" x2="926" y2="580" stroke="#64748b" stroke-width="1.9" marker-end="url(#arr-grey)"/>

  <!-- Clean Pill Labels -->
  <rect x="822" y="146" width="84" height="24" rx="6" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.1"/>
  <text x="864" y="162" text-anchor="middle" font-size="12.2" font-weight="700" fill="#1d4ed8">X_s (128-D)</text>

  <rect x="822" y="594" width="84" height="24" rx="6" fill="#ffffff" stroke="#fed7aa" stroke-width="1.1"/>
  <text x="864" y="610" text-anchor="middle" font-size="12.2" font-weight="700" fill="#c2410c">X_f (128-D)</text>
</svg>
</body>
</html>"""


def main():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        html_path = td_p / "fig1.html"
        raw_png = td_p / "raw.png"
        html_path.write_text(HTML, encoding="utf-8")
        subprocess.run([
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--window-size=1500,720", "--force-device-scale-factor=3",
            "--default-background-color=FFFFFFFF", f"--screenshot={raw_png}", html_path.as_uri()
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = Image.open(raw_png).convert("RGB")
        arr = np.array(im)
        nw = (arr < 252).any(axis=2)
        ys = np.where(nw.any(axis=1))[0]
        xs = np.where(nw.any(axis=0))[0]
        pad = 45
        cropped = Image.fromarray(arr[max(0,ys[0]-pad):min(arr.shape[0],ys[-1]+pad), max(0,xs[0]-pad):min(arr.shape[1],xs[-1]+pad), :])
        for p in OUT_PATHS:
            p.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(p, dpi=(300, 300))
            print("Saved:", p, cropped.size)


if __name__ == "__main__":
    main()
