# Point-by-Point Response to Pre-Submission Review (`Revision_06.12.docx`)

**Manuscript:** *Cross-Paradigm Facial Synthetic-Image Detection via Frozen Multi-Layer Vision-Language Representations and Sample-Dependent Spectral Fusion*  
**Target Venue:** *Ain Shams Engineering Journal* (*ASEJ*, Elsevier)

We thank you for the thorough pre-submission review. We conducted a targeted verification audit directly on the saved Phase 1 epoch checkpoints, deterministic dataset manifests, and cached representations (saved as `paper2_professor_audit.json`), and revised the manuscript accordingly. Below is a concise summary of every major and minor action taken, followed by the items intentionally scoped as documented limitations / reserve experiments for *ASEJ* peer review.

---

## 1. High-Priority Revisions Completed (Directly Addressing the Editorial Assessment)

### Major Comment #1 — Phase 1 Checkpoint Selection Overlap on `seen_test` (*Resolved Counterfactually & Empirically*)
1. **Counterfactual Phase 1 Epoch-Selection Proof (Section 4.2):** Re-evaluating every saved Phase 1 epoch checkpoint on the strictly `seen_test`-excluded validation set ($\text{dev} \setminus \texttt{seen\_test}$, $n=12,978$, removing all $1,630$ overlapping rows) and on the pure unseen LOGO validation subset ($n=9,888$, zero `seen_test` images) selects the **exact same bit-for-bit checkpoints** for both specialists:
   - **`EFFORT_128`:** `model_epoch_3.pth` (`= best.pth`) wins across Full `dev` (`0.999620` AUC), Strict `dev \ seen_test` (`0.999583` vs. `0.999098` Ep. 1 and `0.999362` Ep. 2), and Pure Unseen LOGO (`0.999259`).
   - **`Wolter2021_128`:** `model_epoch_4.pth` (`= best.pth`) wins across Full `dev` (`0.996161` AUC), Strict `dev \ seen_test` (`0.995880` vs. `0.980610–0.994532` across Epochs 1–3, 5), and Pure Unseen LOGO (`0.994408`).
   - **Conclusion:** Removing `seen_test` from Phase 1 validation yields mathematically identical specialist weights and zero selection-leakage effect.
2. **Strictly Zero-Overlap `seen_test_clean` Evaluation ($n=11,099$; Section 5.2 & Table 9):** Excluding all $1,630$ ($12.81\%$) overlapping rows leaves $n=11,099$ images ($5,447$ real, $5,652$ fake) with **0% overlap** with Phase 1 training, Phase 1 selection, Phase 2 training, or Phase 2 selection. Performance is unchanged within $\le 0.01$ pp for `EFFORT_128` and every learned fusion head:
   - `EFFORT_128`: `99.86%` (`[99.79, 99.93]%`), EER `0.14%` (`[0.07, 0.23]%`), Brier `0.0037`
   - `MHA_128`: `99.88%` (`[99.81, 99.94]%`), EER `0.07%` (`[0.02, 0.15]%`), Brier `0.0027`
   - `GatedFusion`: `99.89%` (`[99.82, 99.95]%`), EER `0.07%` (`[0.02, 0.17]%`), Brier `0.0034`
   - `Fusion_128`: `99.89%` (`[99.83, 99.94]%`), EER `0.07%` (`[0.02, 0.15]%`), Brier `0.0033`
   - `LinearMix`: `99.91%` (`[99.84, 99.96]%`), EER `0.07%` (`[0.02, 0.16]%`), Brier `0.0026`

### Major Comments #3, #4 & Section 7 Editorial Note — Novelty Positioning & Contribution Hierarchy (*Addressed*)
- Reorganized the Abstract, Introduction (Contributions 1–4), Section 3.1, and Conclusion to clearly separate:
  1. **Primary Scientific Contribution:** Unconfounded 439K empirical isolation of strictly frozen intermediate CLIP blocks (`EFFORT_128`, SVD explicitly disabled $r=0$ — clearly distinguishing codebase reuse from SVD-adapted EFFORT and extending RINE with capacity-/loss-matched 439K controls and the RAW$\to$JPEG $Q=85$ reversal discovery).
  2. **Complementary Engineering Contribution:** Decoupled out-of-sample spectral fusion (`GatedFusion` / `MHA_128`) with near-exact capacity-matched controls, candidly presenting distinct deployment operating points (accuracy vs. calibration vs. parameter footprint vs. latent separability) rather than claiming universal accuracy superiority for attention.

### Major Comment #6 (Statistical Uncertainty on External Transfer) (*Addressed*)
- Added **1,000-resample joint stratified bootstrap 95% CIs** for the external 6-domain and strict-4-external (`LDM`, `Midjourney`, `Imagic`, `StyleGAN1`) JPEG $Q=85$ benchmarks directly to **Table 9** (Section 5.5).
- These CIs statistically confirm **non-overlapping 95% CI gains** for learned fusion on `DiffFace` (`[93.35, 97.15]%` vs. `[86.55, 89.35]%` `EFFORT_128` and `[88.75, 91.15]%` `Wolter2021_128`) and on 6-domain macro accuracy above `LateEnsemble` (`[92.06, 92.77]%`), while confirming overlapping external CIs among learned fusion heads.

### Minor Comment #6 (Per-Dataset & Per-Generator Accounting Table) (*Addressed*)
- Added compact **Table 3** (`tab:dataset_splits`, Section 4.1) itemizing exact counts for all 4 authentic datasets and 15 synthetic diffusion generators across `P1 Train` (`439,222`), `LOGO Q-Tr` (`30,000`), `Fus Train` (`58,103`), `Fus Dev` (`12,376`), `SeenTest` (`12,729`), `CleanST (0% Ov)` (`11,099`), `LOGO Val` (`3,652`), and `Total` (`556,082`), plus all strictly untouched external cohorts.

### Minor Comment #7 (PNG-Only Class Imbalance & Balanced Accuracy) (*Addressed*)
- Explicitly explained in Section 5.2 why the native PNG-only control ($n=9,729$: $3,515$ real [$36.1\%$] vs. $6,214$ fake [$63.9\%$]) has fewer authentic images (CelebA reals are native JPEG) and added verified **class-balanced accuracy** alongside raw accuracy (`MHA_128`: `99.83%` balanced vs. `99.87%` raw; `GatedFusion` & `Fusion_128`: `99.81%` vs. `99.86%`; `EFFORT_128`: `99.81%` vs. `99.85%`; `Wolter2021_128`: `97.16%` vs. `96.95%`).

### Major Comments #7, #10, #11, #12 & Minor Comments #2, #3, #8, #10 (*Addressed*)
- **Exact Software Stack (Major #10):** Added complete environment versions in Section 4.2 (Python `3.13`, PyTorch `2.14.1+cu130`, CUDA `13.0`, cuDNN `92801`, `torchvision 0.29.1`, `PyWavelets 1.8.0`, `pytorch-wavelets 1.3.0`, `scikit-learn 1.6.1`, `scipy 1.16.3`, OpenCV `4.14.0`, OpenAI CLIP commit `a1d0717`). Complete public GitHub repository and Zenodo archive (`10.5281/zenodo.24588787`) are linked in the unblinded version and available anonymized to reviewers upon editorial request.
- **Claim Moderation & Precision (Major #7, #11, #12):** Tightened Abstract (`237–245` words, strictly $\le 250$), Contributions, and Conclusion to scope cross-generator transfer to *"the six evaluated generative paradigms"*, qualify FairFace strictly as a *"preliminary authentic-cohort subgroup FPR disparity audit"*, replace broad *"zero GANs"* phrasing with *"no GAN-generated synthetic training images"* (explicitly noting FFHQ authentic overlap in Sections 4.2 and 6), and prominently qualify GPU throughput as *"pre-resized batch-1 GPU inference excluding disk I/O and face detection"*.

---

## 2. Items Scoped as Documented Limitations / Held in Reserve for *ASEJ* Peer Review
To avoid delaying initial submission with multi-week compute expansions that go beyond standard initial-submission requirements, the following items remain transparently disclosed in Section 6 (*Principal Limitations and Future Work*) and can be executed during formal *ASEJ* R1 revision if specifically requested by journal reviewers:
- **Major #2 (Biometric ArcFace clustering over all 556,082 images):** Official split boundaries and annotated identity deduplication (`fake_identity_overlap=0`, `real_identity_overlap=0`) are already enforced, and the absence of biometric clustering on unannotated FairFace/FFHQ metadata is explicitly disclosed in Sections 4.2 and 5.5.
- **Major #5 (Adding StyleGAN2/3 & additional authentic datasets):** Six cross-paradigm generators spanning pixel/latent diffusion, face-swapping, text-guided editing, commercial Midjourney, and zero-shot StyleGAN1 provide substantial breadth; StyleGAN2/3 expansion is noted as future work.
- **Major #6 (Multi-seed retraining of full 439K Phase 1 specialists):** Prohibitively expensive (~10–15+ GPU hours) and explicitly disclosed in Sections 5.5 and 6; sample-level statistical uncertainty is now covered via both `seen_test_clean` cluster bootstrap 95% CIs and external 6-domain stratified bootstrap 95% CIs.
- **Major #7 (Synthetic-image demographic fairness across generators):** FairFace contains authentic images only, and external synthetic benchmarks do not provide ground-truth demographic labels.
- **Major #8 & #9 (Additional recapture/sequential corruption pipelines & leave-one-block-out CLIP retraining):** Nine perturbation conditions (explicitly separating in-support vs. strictly unseen $Q=30$ and noise $\sigma=10$) and three 439K capacity-/loss-matched single-layer controls already isolate the core empirical findings; further corruption families and leave-one-block-out ablations are explicitly listed as future work in Section 6.
