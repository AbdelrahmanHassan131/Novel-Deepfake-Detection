# -*- coding: utf-8 -*-
"""Render a clean, uncluttered Elsevier Graphical Abstract (16:9, 300 DPI) for Paper 2 (ASEJ)."""
import tempfile
import subprocess
from pathlib import Path
from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATHS = [
    REPO_ROOT / "manuscript" / "paper2_asej" / "overleaf_ready" / "graphical_abstract.png",
    REPO_ROOT / "manuscript" / "paper2_asej" / "artifacts" / "figures" / "graphical_abstract.png",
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
<svg xmlns="http://www.w3.org/2000/svg" width="1328" height="580" viewBox="0 0 1328 580">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
    <linearGradient id="hdr" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e3a8a"/>
    </linearGradient>
  </defs>

  <rect width="1328" height="580" fill="#ffffff"/>

  <!-- Top Header Banner -->
  <rect x="20" y="16" width="1288" height="68" rx="12" fill="url(#hdr)"/>
  <text x="664" y="47" text-anchor="middle" font-size="20" font-weight="700" fill="#ffffff">
    Cross-Paradigm Facial Synthetic-Image Detection (Zero GANs in Training)
  </text>
  <text x="664" y="71" text-anchor="middle" font-size="14" fill="#cbd5e1">
    Frozen 4-Layer CLIP ViT-L/14 + GPU 3-Level Haar Wavelet CNN → Held-Out Sample-Dependent Fusion
  </text>

  <!-- Column 1: Input -->
  <rect x="24" y="198" width="182" height="176" rx="14" fill="#f8fafc" stroke="#334155" stroke-width="2.2"/>
  <text x="115" y="242" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">Facial Image</text>
  <text x="115" y="274" text-anchor="middle" font-size="14.5" font-weight="600" fill="#334155">556,082 Curated</text>
  <text x="115" y="298" text-anchor="middle" font-size="14" fill="#475569">LOGO Split</text>
  <text x="115" y="324" text-anchor="middle" font-size="13.5" font-weight="700" fill="#b91c1c">0 GANs Trained</text>
  <text x="115" y="350" text-anchor="middle" font-size="13" fill="#475569">6 Unseen Paradigms</text>

  <!-- Column 2: Dual Frozen Experts -->
  <rect x="256" y="108" width="320" height="162" rx="14" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2.2"/>
  <text x="416" y="140" text-anchor="middle" font-size="17" font-weight="700" fill="#1e3a8a">Frozen 4-Layer CLIP ViT-L/14</text>
  <text x="416" y="167" text-anchor="middle" font-size="14" font-weight="600" fill="#0f172a">Blocks {5, 11, 17, 23} • r = 0 (304.5M Frozen)</text>
  <rect x="282" y="182" width="268" height="34" rx="8" fill="#dbeafe"/>
  <text x="416" y="204" text-anchor="middle" font-size="14" font-weight="700" fill="#1d4ed8">70.5% Weight on Middle Blocks 11 &amp; 17</text>
  <text x="416" y="242" text-anchor="middle" font-size="13.5" fill="#334155">4.9× Lower EER vs. Matched 439K 1L MLP</text>
  <text x="416" y="261" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e3a8a">+0.1293 StyleGAN1 AUC (0.9720 vs. 0.8427)</text>

  <rect x="256" y="298" width="320" height="162" rx="14" fill="#fff7ed" stroke="#c2410c" stroke-width="2.2"/>
  <text x="416" y="330" text-anchor="middle" font-size="17" font-weight="700" fill="#9a3412">GPU 3-Level Haar Wavelet CNN</text>
  <text x="416" y="357" text-anchor="middle" font-size="14" font-weight="600" fill="#0f172a">192 Spectral Sub-Bands (signed_log1p)</text>
  <rect x="282" y="372" width="268" height="34" rx="8" fill="#ffedd5"/>
  <text x="416" y="394" text-anchor="middle" font-size="14" font-weight="700" fill="#c2410c">1.73M Params • Isolates Swap Seams</text>
  <text x="416" y="432" text-anchor="middle" font-size="13.8" fill="#334155">Beats 304M CLIP on DiffFace Swaps</text>
  <text x="416" y="451" text-anchor="middle" font-size="13.8" font-weight="600" fill="#9a3412">96.2% Accuracy under Severe JPEG Q=30</text>

  <!-- Column 3: Out-of-Sample Sample-Dependent Fusion -->
  <rect x="628" y="138" width="286" height="292" rx="14" fill="#f0fdf4" stroke="#15803d" stroke-width="2.4"/>
  <text x="771" y="172" text-anchor="middle" font-size="17.5" font-weight="700" fill="#14532d">Held-Out Fusion</text>
  <text x="771" y="196" text-anchor="middle" font-size="13.8" fill="#166534">(58,103 Out-of-Sample Images)</text>

  <rect x="648" y="216" width="246" height="82" rx="10" fill="#ffffff" stroke="#15803d" stroke-width="1.6"/>
  <text x="771" y="242" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">MHA_128 (199K)</text>
  <text x="771" y="264" text-anchor="middle" font-size="13.5" fill="#334155">3-Token 4-Head Self-Attention</text>
  <text x="771" y="284" text-anchor="middle" font-size="13.2" font-weight="700" fill="#15803d">Best Bal. ECE (0.0755) &amp; Fisher (5.57)</text>

  <rect x="648" y="314" width="246" height="82" rx="10" fill="#ffffff" stroke="#7e22ce" stroke-width="1.6"/>
  <text x="771" y="340" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">GatedFusion (42K)</text>
  <text x="771" y="362" text-anchor="middle" font-size="13.5" fill="#334155">Dynamic Modality Routing Gate</text>
  <text x="771" y="382" text-anchor="middle" font-size="13.2" font-weight="700" fill="#6b21a8">95.14% 6-Dom • 0.14% FairFace FPR</text>

  <text x="771" y="418" text-anchor="middle" font-size="12.8" font-style="italic" fill="#475569">+ 3 Near-Exact Capacity Controls</text>

  <!-- Column 4: Key Verified Outcomes -->
  <rect x="964" y="108" width="340" height="352" rx="14" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2.2"/>
  <text x="1134" y="142" text-anchor="middle" font-size="17.5" font-weight="700" fill="#0f172a">Key Verified Findings</text>

  <rect x="984" y="160" width="300" height="58" rx="9" fill="#eff6ff"/>
  <text x="1134" y="185" text-anchor="middle" font-size="15.5" font-weight="700" fill="#1e3a8a">99.88% Seen Acc (0.06% EER)</text>
  <text x="1134" y="206" text-anchor="middle" font-size="13.2" fill="#334155">99.87–99.91% Native PNG-Only Control</text>

  <rect x="984" y="230" width="300" height="58" rx="9" fill="#f0fdf4"/>
  <text x="1134" y="255" text-anchor="middle" font-size="15.5" font-weight="700" fill="#166534">94.93–95.17% 6-Dom Unseen</text>
  <text x="1134" y="276" text-anchor="middle" font-size="13.2" fill="#334155">LDM • SDXL • DiffFace • MJ • Imagic • SG1</text>

  <rect x="984" y="300" width="300" height="58" rx="9" fill="#faf5ff"/>
  <text x="1134" y="325" text-anchor="middle" font-size="15.5" font-weight="700" fill="#6b21a8">−72% Race FPR Gap (n=2,869)</text>
  <text x="1134" y="346" text-anchor="middle" font-size="13.2" fill="#334155">Zero-Overlap FairFace (0.14–0.21% FPR)</text>

  <rect x="984" y="370" width="300" height="58" rx="9" fill="#fff7ed"/>
  <text x="1134" y="395" text-anchor="middle" font-size="15.5" font-weight="700" fill="#9a3412">29.7 FPS (L4) / 14.6 FPS (T4)</text>
  <text x="1134" y="416" text-anchor="middle" font-size="13.2" fill="#334155">JPEG Q=85 Robust (+1.84 pp RAW→Q85)</text>

  <!-- Bottom Strip -->
  <rect x="24" y="486" width="1280" height="72" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="664" y="517" text-anchor="middle" font-size="14.8" font-weight="700" fill="#0f172a">
    Standardized JPEG Q=85 Robustness: All 1-layer CLIP controls drop −2.88 to −3.68 pp (RAW→Q85); 4-layer CLIP + Wavelet gains +1.69 to +1.84 pp
  </text>
  <text x="664" y="542" text-anchor="middle" font-size="13.8" fill="#475569">
    Outperforms LateEnsemble by +14.9 pp on zero-shot StyleGAN1 • Candidly maps extreme-corruption boundaries (JPEG Q=30 &amp; Noise σ=10)
  </text>

  <!-- Connecting Arrows -->
  <line x1="206" y1="252" x2="250" y2="200" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arrow)"/>
  <line x1="206" y1="322" x2="250" y2="372" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arrow)"/>
  <line x1="576" y1="196" x2="622" y2="242" stroke="#1d4ed8" stroke-width="2.4" marker-end="url(#arrow)"/>
  <line x1="576" y1="376" x2="622" y2="330" stroke="#c2410c" stroke-width="2.4" marker-end="url(#arrow)"/>
  <line x1="914" y1="284" x2="958" y2="284" stroke="#15803d" stroke-width="2.6" marker-end="url(#arrow)"/>
</svg>
</body>
</html>"""


def main():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        html_path = td_p / "ga.html"
        raw_png = td_p / "raw.png"
        html_path.write_text(HTML, encoding="utf-8")
        subprocess.run([
            CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--window-size=1360,620", "--force-device-scale-factor=3",
            "--default-background-color=FFFFFFFF", f"--screenshot={raw_png}", html_path.as_uri()
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = Image.open(raw_png).convert("RGB")
        arr = np.array(im)
        nw = (arr < 252).any(axis=2)
        ys = np.where(nw.any(axis=1))[0]
        xs = np.where(nw.any(axis=0))[0]
        pad = 30
        cropped = Image.fromarray(arr[max(0,ys[0]-pad):min(arr.shape[0],ys[-1]+pad), max(0,xs[0]-pad):min(arr.shape[1],xs[-1]+pad), :])
        for p in OUT_PATHS:
            p.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(p, dpi=(300, 300))
            print("Saved:", p, cropped.size)


if __name__ == "__main__":
    main()
