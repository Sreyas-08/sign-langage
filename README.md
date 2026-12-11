# SignSpeak

Experimental ASL fingerspelling recognizer with an experimental ISL vocabulary guide and optional ISL word recognition slot (not a substitute for an interpreter), running completely in the browser with **self-hosted MediaPipe Tasks Vision**, **TensorFlow.js**, **self-hosted fonts**, and the **Web Speech API**.

All video processing, hand landmark tracking, classification, word autocomplete, and personal model training happen 100% on-device. No video frames or images ever leave your browser.

> **Bundled Model Honesty Notice:**
> - **ASL (`public/models/asl-static-v5/`, `v5.0.0`, `geom-v1` 164 features, isotropic 1:1 — Experimental):** Trained on real public ASL landmark data with aspect-ratio-corrected isotropic `1:1` extraction (`A–Y` static letters; `J` and `Z` remain on an experimental motion heuristic).
>   - **4-dev-signer leave-one-signer-out CV** (`danrasband_01`, `massey_hand2`, `massey_hand4`, `massey_hand5`, 4 unseen dev signers): **88.92% ± 2.95%** (pooled **89.00%**). In-app badges lead with this conservative cross-validation mean.
>   - **2-unseen-signer held-out test split** (`massey_hand1`, `massey_hand3`, 711 samples, `testSetPreviouslyInspected: true`): **93.95%** (`massey_hand1`: 94.59%, `massey_hand3`: 90.83%).
>   - **Cross-dataset check — `dorukdemirci/asl-alphabet-dataset`** (1,789 samples, signer count unknown, `testSetPreviouslyInspected: true`, `heldOutBySigner: false`): **85.35%**.
>   - **Cross-dataset check — `juanjodurillo/asl-hg`** (official test split `P9–P10`, 2 documented unseen signers, 4,591 samples, untouched at evaluation time; **now treated as inspected** — see `NEEDS_FROM_USER.md`): **85.97%** (`P9`: 87.86%, `P10`: 83.99%).
>   - **Known weak letters (`asl-static-v5`):** `A, T, S, N, M, X, Q, P, R, D` (dev-CV lowest: `T` 25.0%, `M` 62.9%, `N` 65.2%, `S` 77.0%; `asl-hg` P9–P10 worst confusions: `T→N` 52.5%, `A→S` 48.7%, `X→P` 48.0%, `D→X` 32.5%, `T→S` 29.1%, `M→N` 22.5%, `Q→L` 18.6%). It stays labeled **Experimental** until evaluated once on `>= 6` fresh, untouched unseen signers across all letters (see `NEEDS_FROM_USER.md`).
> - **ISL (`public/models/isl-dynamic-v2/`, `v2.0.0`, `landmarks-v1` 30×126 — Experimental, Not independently evaluated):** Live ISL mode runs **word-first** using `isl-dynamic-v2` (50 everyday ISL words from INCLUDE-50, `CC-BY-4.0`, 7 documented signers, 958 clips across published splits, `heldOutBySigner: false`, `dataLimitationLabel: "small-public-dataset"`, 16:9 training aspect ratio adapted via `src/config/modelInputAspect.json`). It supersedes **retired `isl-dynamic-v1`** (whose `metadata.json` and `evaluation.json` remain in the repo as a historical record only and are never loaded at runtime). Recognized unreviewed ISL outputs carry a small **`unreviewed`** tag, and if `isl-dynamic-v2` files are missing or fail SHA-256 verification, live ISL recognition disables itself with **`"ISL word recognition is unavailable: model files are missing"`** rather than falling back to geometric guesses. Static ISL fingerspelling (`isl-static-v1`, files missing) stays **unavailable / off by default**. In the ISL Sign Guide, **all 32 of 32** draft walkthroughs and **all 90 of 90** entries in `src/config/islVocabulary.json` start **`unreviewed`**. Vocabulary drawn from the Ramakrishna Mission (RKMVERI) ISL dictionary portal (`indiansignlanguage.org`) is used as a word-name reference only (no media used, not the government ISLRTC dictionary; permission and licensing to be requested). Because INCLUDE-50's published splits share signers and lack per-clip signer IDs, SignSpeak **never displays accuracy percentages for ISL** and displays **`"Not independently evaluated"`**.

## Features

- **100% Offline-Ready & Self-Hosted ML**: MediaPipe WASM binaries, `hand_landmarker.task`, self-hosted fonts, and the active bundled TF.js models (`asl-static-v5` and `isl-dynamic-v2`, each with `model.json`, `weights.bin`, `metadata.json`, `evaluation.json`) are self-hosted and precached by the PWA service worker on install—zero runtime CDN dependencies.
- **Transparent Active Classifier Source**: Both the live letter readout and the status bar explicitly name which classifier is running (`"Bundled model v5.0.0"`, `"Bundled model v2.0.0"`, `"Your Teach model"`, `"Your calibration"`, or `"Geometric fallback (unreliable)"`). If the bundled model fails to load or predict, or if geometric fallback actually produces letters, a clear warning banner appears and predict failures are logged in the debug trace.
- **Provenance-Enforced Evaluation UI**: Accuracy figures are **never** shown unless a companion `evaluation.json` manifest passes every check: SHA-256 `modelContentHash` matches the actual loaded `model.json` + weight shards, `heldOutBySigner: true` across a 3-way signer-disjoint split (`train / val / test`), dataset is not synthetic, and data is not single-signer Teach data. ASL leads with its conservative dev-signer cross-validation mean, discloses `testSetPreviouslyInspected`, and retains a visible **Experimental** label until at least 6 fresh, untouched unseen test signers exist. ISL displays **"Not independently evaluated"** with zero accuracy percentages.
- **Jitter-Tolerant Reading Speed Presets**: Configurable **Fast**, **Balanced** (default), and **Careful** reading-speed presets (`src/config/readingSpeedPresets.json`) with sustained-movement velocity gating so brief 1–2 frame tracking spikes do not reset the hold timer while deliberate hand transitions still avoid misfires.
- **Local Self-Test Mode (On-Device IndexedDB)**: Dedicated **Self-Test** tab that prompts ASL (`A–Z` / static 24 / quick check) or ISL words (50 INCLUDE-50 words / quick check) in randomized order, 3 attempts per sign with a hand re-form step between attempts, saving top prediction + confidence + device metadata locally in IndexedDB (no video/images stored, nothing uploaded). Summarizes per-sign hit rate, a dedicated weak-letters table (`A, T, S, N, M, X, Q, P, R, D`), and confusions with an explicit **"Personal check from one person, not an accuracy measurement."** disclaimer and **Export JSON / CSV**.
- **Indian Sign Language (ISL) Safety-First Support**: Word-first live inference (`isl-dynamic-v2`, SHA-256 verified) with automatic disablement (`"ISL word recognition is unavailable: model files are missing"`) if model files are absent or fail hash check (no geometric fallback), **`unreviewed`** tags on unverified ISL output, TTS-only quick spoken phrases bar (no sign claims), typed ISL vocabulary config (`src/config/islVocabulary.json`) with **`No recognition yet, not reviewed.`** labels for non-model words, off-by-default unreviewed ISL walkthrough guidance toggle (all 32 drafts hidden by default), printable Deaf signer review handout (`ISL_WALKTHROUGH_REVIEW.md`), CSV review import script (`python_pipeline/apply_signer_review.py`), isolated per-language personal IndexedDB storage (`ASL` vs `ISL`), and `python_pipeline/config_isl.json`.
- **Credits & Data Sources Modal**: In-app **Credits & Data Sources** modal (accessible from the footer and Settings) listing every dataset's verified license, authors, source URL, required CC-BY-4.0 attribution text, vocabulary reference notes (`indiansignlanguage.org`), and honest license caveats.
- **Isolated Personal Models**: User-trained models in the **Teach** tab live in per-language IndexedDB namespaces (`indexeddb://signspeak-user-*` for ASL and `indexeddb://signspeak-user-isl-*` for ISL) separate from bundled app models, so app updates or language switches never overwrite user models or datasets.
- **Adaptive Performance Fallback & Confusable-Letter Guardrails**: Continuously monitors FPS (<15 FPS auto-fallback), extends stability hold time (1.5×) for confusable fist/curved/crossed letters, and surfaces vocabulary-ranked top-3 candidate chips before auto-speaking.
- **Hidden-by-Default Debug Panel**: Toggle via **Settings**, by pressing **D**, or by **long-pressing “SignSpeak”** in the header (600ms) on touch devices.
- **Offline Word Autocomplete & Two-Way Mode**: Lazy-loaded offline English vocabulary (`src/data/words/en.ts`) with ASL-aware spell correction and a flippable Two-Way reply billboard.

## Project Structure

```text
├── public/
│   ├── mediapipe/                    # Self-hosted MediaPipe WASM + hand_landmarker.task (precached)
│   ├── models/asl-static-v5/         # Bundled ASL static TF.js model v5.0.0 (isotropic 1:1, geom-v1 164-dim)
│   ├── models/isl-dynamic-v2/        # Bundled ISL 50-word dynamic TF.js model v2.0.0 (INCLUDE-50, 30x126, 16:9 adapted)
│   ├── models/asl-static-v4/         # Retired legacy evaluation.json only (unused at runtime)
│   ├── models/isl-dynamic-v1/        # Retired historical metadata.json + evaluation.json only (unused at runtime)
│   └── pwa-*.png / icon.svg          # PWA icons
├── ISL_WALKTHROUGH_REVIEW.md         # Printable Deaf ISL signer review handout (32 walkthroughs, Priority 1 first)
├── NEEDS_FROM_USER.md                # Missing ISL retrain steps, weak-letter volunteer protocol, license & dataset notes
├── python_pipeline/
│   ├── config.json                   # ASL dataset provenance, 3-way split ratios, geom-v1, seed & export config
│   ├── config_isl.json               # ISL 2-hand config (mirroring disabled by default, J-only dynamic exclusion)
│   ├── fixtures/                     # Cross-language Python/TS geom-v1 feature parity fixtures (excluded from dist/)
│   ├── pipeline_utils.py             # geom-v1 engineered features, slot-swapping mirror, SHA-256 hashing, 3-way splits
│   ├── extract_asl_dataset.py        # ASL/ISL image dataset -> 126-feature NPZ/CSV + isotropic aspect correction
│   ├── train_asl_static.py           # 3-way signer-held-out Dense trainer + dev-signer CV -> TF.js + evaluation.json
│   ├── train_isl_dynamic.py          # 30-frame 1D-CNN ISL dynamic word trainer (INCLUDE-50)
│   ├── train_and_export.py           # Static & 30-frame dynamic trainer (enforces >=10 clips/class for dynamic) + export
│   ├── import_volunteer_exports.py   # Validates Teach-tab volunteer exports into a fresh untouched test split
│   ├── collect_data.py               # Offline webcam landmark collector with signer_id & session_id tags
│   ├── apply_signer_review.py        # Applies Deaf ISL signer CSV review into src/config/islVocabulary.json
│   ├── signer_review_template.csv    # CSV template (word,status,reviewer,date,notes) for fluent Deaf ISL signers
│   ├── test_pipeline.py              # Python unittest suite for pipeline guarantees, signer review & geom-v1 parity
│   └── requirements.txt
├── tests/fixtures/                   # Test-only provenance fixtures (excluded from production bundle)
├── src/
│   ├── config/
│   │   ├── islVocabulary.json        # Typed 90-word ISL vocabulary config (all entries start reviewStatus: "unreviewed")
│   │   ├── modelInputAspect.json     # Training frame aspect-ratio registry keyed by model id/version/hash
│   │   └── readingSpeedPresets.json  # Fast / Balanced / Careful hold, agreement, and jitter spike tolerance presets
│   ├── components/                   # CameraStage, CaptionTranscript, TwoWayMode, TeachMode, SignGuide, SelfTestMode, SettingsModal, CreditsModal
│   ├── data/                         # credits.ts (verified licenses, attributions & vocabulary references), words/en.ts
│   ├── hooks/                        # useSignCamera, usePWAInstall
│   ├── ml/
│   │   ├── classifierSource.ts       # Plain-language active classifier labels, fallback banner & ISL availability logic
│   │   ├── islVocabulary.ts          # Typed ISL vocabulary loader, strict review-metadata validator & guidance gating
│   │   ├── normalization.ts          # Wrist-centered, palm-scaled 63/126-dim normalization + geom-v1 164-dim features
│   │   ├── modelEvaluation.ts        # Strict evaluation.json provenance verification, SHA-256 hashing & dynamic gate
│   │   ├── selfTest.ts               # Local Self-Test deck generator, weak-letters table, summary stats & JSON/CSV export
│   │   ├── tfjsTrainer.ts            # Per-language bundled loader (SHA-256 verified) + isolated ASL/ISL IndexedDB stores
│   │   ├── confusableGroups.ts       # Language-specific confusable-letter stability extension & candidate chips
│   │   ├── teachQuality.ts           # Framing, confidence & 2-hand ISL capture quality hints
│   │   ├── smoother.ts               # TemporalSmoother (jitter-tolerant velocity gate), TranscriptBuilder, SlidingWindowBuffer
│   │   ├── performanceMonitor.ts     # Adaptive <15 FPS fallback controller
│   │   ├── autocomplete.ts           # Lazy word loader, prefix matching, ASL-aware edit-distance corrector
│   │   ├── aslClassifier.ts          # ASL geometric static fallback + language-aware dynamic fallback
│   │   ├── islClassifier.ts          # Dedicated ISL 2-hand simulated poses (live fallback disabled when models missing)
│   │   ├── walkthrough.ts            # Complete 32-sign ASL & draft ISL interactive walkthrough definitions
│   │   ├── handTracker.ts            # Self-hosted MediaPipe HandLandmarker wrapper & skeleton overlay
│   │   └── ml.test.ts                # TypeScript unit tests (node:test)
│   └── utils/                        # speech.ts, uiHelpers.ts
└── vite.config.ts
```

## Local Setup & Commands

```bash
# 1. Install dependencies
npm install

# 2. Run local dev server (http://localhost:3000)
npm run dev

# 3. Run TypeScript unit tests
npx tsx --test src/ml/ml.test.ts

# 4. Run Python pipeline unit tests (no TensorFlow required)
python3 -m unittest discover -s python_pipeline -p "test_*.py" -v

# 5. Type-check and build production bundle
npm run lint
npm run build
```

## Training a Real Multi-Signer ASL Model

To train a new multi-signer ASL static model (for example, a future `asl-static-v6` trained with additional diverse signers for the weak letters `A, T, S, N, M, X, Q, P, R, D`), provide a real **multi-signer** ASL alphabet image dataset (with at least 3—and ideally 10+—distinct signers and varied backgrounds). Do **not** overwrite existing model folders or `evaluation.json` files when experimenting.

### 1. Required Dataset Files & Expected Folder Layout

Place your image dataset under `python_pipeline/data/asl_multi_signer_images/` using one of two layouts:

**Layout A — `signer_folders` (Recommended for signer-held-out evaluation):**
```text
python_pipeline/data/asl_multi_signer_images/
├── signer_01/
│   ├── A/
│   │   ├── img_0001.jpg
│   │   └── ...
│   ├── B/
│   └── ... (A–Y; J and Z are excluded from static training)
├── signer_02/
│   ├── A/
│   └── ...
└── signer_10/
    └── ...
```

**Layout B — `label_folders` (with signer filename prefix, e.g. `signer03_A_0012.jpg`):**
```text
python_pipeline/data/asl_multi_signer_images/
├── A/
│   ├── signer01_0001.jpg
│   ├── signer02_0001.jpg
│   └── ...
└── B/
    └── ...
```

> If a dataset lacks signer IDs (such as a single-signer folder), `extract_asl_dataset.py` will warn you and `train_asl_static.py` will set `"heldOutBySigner": false` in `evaluation.json`. SignSpeak will display **"Not independently evaluated"** with no accuracy numbers rather than reporting inflated single-signer metrics.

### 2. Commands to Extract, Train, Evaluate & Export

```bash
cd python_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Step 1: Extract isotropic normalized 126-feature landmarks, log per-class MediaPipe failure rates,
#         check signer count & background uniformity, and record dataset license/source.
python extract_asl_dataset.py \
  --dataset-dir ./data/asl_multi_signer_images \
  --layout auto \
  --dataset-name "Your Multi-Signer ASL Dataset" \
  --dataset-version "2026.1" \
  --dataset-license "CC-BY-4.0" \
  --dataset-source "https://your-dataset-source.example" \
  --out-npz ./data/asl_landmarks_v2026_1.npz \
  --out-csv ./data/asl_landmarks_v2026_1.csv

# Step 2: Train Dense model with strict 3-way signer-held-out split (train / val / test),
#         hand-slot-swapping mirror augmentation, SHA-256 contentHash, and evaluation.json.
python train_asl_static.py \
  --config config.json \
  --input ./data/asl_landmarks_v2026_1.npz \
  --export-dir ../public/models/asl-static-v6
```

This writes `model.json`, `weights.bin`, `metadata.json` (`"trainedOn": "real-dataset"`), and `evaluation.json` (`schemaVersion: "signspeak-evaluation-v1"`) into the target directory. When SignSpeak loads the configured bundled model, it hashes `model.json` + weight shards via Web Crypto SHA-256 and only displays accuracy (paired with unseen signer count) if the hash matches and `heldOutBySigner` is `true`.

### 3. Training a Personal Model from Teach-Tab Exports (Static or 30-Frame Dynamic)

Teach-tab JSON exports (`signspeak-dataset-asl.json`) are tagged with your anonymous local `signerId`, `sessionId`, and `origin: "teach-tab-single-signer"`:
- Record across **at least 3 distinct sessions** (click **New Session** in Teach between sessions) so burst-capture near-duplicates are split strictly by session, never by sample.
- For **dynamic (30-frame)** models, record at least **10 clips per class** (`--min-dynamic-per-class 10`); the script refuses to export a dynamic model below that threshold.
- Teach exports are single-signer personal data and are always marked `heldOutBySigner: false` so they never count as multi-signer evidence.

```bash
# Train a personal static model from a Teach export:
python train_and_export.py \
  --dataset ./signspeak-dataset-asl.json \
  --mode static \
  --out-dir ./out_personal_static

# Train a personal 30-frame dynamic model (requires >= 10 clips per class):
python train_and_export.py \
  --dataset ./signspeak-dataset-asl.json \
  --mode dynamic \
  --arch cnn1d \
  --min-dynamic-per-class 10 \
  --out-dir ./out_personal_dynamic
```

Import the generated `signspeak-<mode>-bundle.json` inside **Teach → Import Model**. It is stored in isolated IndexedDB (`indexeddb://signspeak-user-*`) and never overwritten by app updates.

> **ISL Two-Hand Mirroring Policy:** In both `src/ml/normalization.ts` and `python_pipeline/pipeline_utils.py`, horizontal mirroring swaps left/right hand slots `[0..62] <-> [63..125]` and negates `x`. For ISL two-hand signs, mirroring is **disabled by default** (`horizontal_mirror: false`, `isl_mirror_allowed_labels: []` in `config_isl.json`) unless individual signs are explicitly allowlisted.

### 4. Retraining ISL Models (`isl-dynamic-v2` and Optional `isl-static-v1`)

Note on ISL alphabet hand-count assumptions: claims that almost all ISL letters (`A, B, D–Z`) are two-handed, that `C` is single-handed, and that `Z` is static two-handed are **unverified, pending ISLRTC or signer confirmation**.

`public/models/isl-dynamic-v2/` is rebuilt from INCLUDE-50 (`CC-BY-4.0`, 50 words, 30-frame 1D-CNN, `horizontal_mirror=false`). Optional static ISL fingerspelling (`public/models/isl-static-v1/`) remains missing and disabled by default; see **`NEEDS_FROM_USER.md`** for retraining commands and signer-held-out ISL data needs.

## Deploying over HTTPS (Vercel or Netlify)

Browsers require HTTPS for `navigator.mediaDevices.getUserMedia` and Service Worker installation (only `localhost` is exempt).

1. **Vercel**: Import repo → Framework Preset **Vite**, Build Command `npm run build`, Output Directory `dist`.
2. **Netlify**: Connect repo → Build Command `npm run build`, Publish Directory `dist`. Add `public/_headers` with `Cache-Control: no-cache` on `/sw.js` and `public, max-age=31536000, immutable` on `/mediapipe/*` and `/models/*`.

## Credits & Data Sources

All bundled models are trained strictly on numeric MediaPipe hand landmarks extracted from public sign language datasets. No raw images or videos are redistributed inside SignSpeak.

| Dataset | Language & Role | Signers | Verified License | Source |
| --- | --- | --- | --- | --- |
| **INCLUDE-50** (Sridhar et al., ACM MM 2020) | ISL 50-word dynamic (`isl-dynamic-v2`; `isl-dynamic-v1` retired) | 7 documented (no per-video IDs) | **CC-BY-4.0** *(landmark mirror caveat below)* | https://zenodo.org/records/4010759 |
| **Mendeley Multimodal ISL** (Hambir et al.) | ISL opt-in static (`isl-static-v1`, model files currently missing) | 4 documented | **CC-BY-4.0** | https://data.mendeley.com/datasets/2tj6c7pzfk/3 |
| **Massey University ASL** (Barczak et al., 2011) | ASL static (`asl-static-v5`) | 5 documented | **Kaggle mirror: CC0-1.0** *(original academic citation caveat below)* | https://www.kaggle.com/datasets/ayuraj/asl-dataset |
| **Dan Rasband ASL Alphabet Test** | ASL static (`asl-static-v5`) | 1 documented | **CC0-1.0** | https://www.kaggle.com/datasets/danrasband/asl-alphabet-test |
| **ASLNow! Fingerspelling** (`sid220`) | ASL static train-only (`asl-static-v5` with aspect-stretch augmentation) | Undocumented | **MIT License** | https://huggingface.co/datasets/sid220/asl-now-fingerspelling |
| **ASL Fingerspelling Dataset** (`dorukdemirci`) | ASL cross-dataset check (`previously inspected`) | Undocumented | **Apache-2.0** | https://www.kaggle.com/datasets/dorukdemirci/asl-alphabet-dataset |
| **ASL Hand Gestures (`juanjodurillo/asl-hg`, P9–P10)** | ASL cross-dataset check (`now treated as inspected`) | 2 documented unseen signers (`P9–P10`) | Check upstream repository license | https://github.com/juanjodurillo/asl-hg |
| **Indian Sign Language Dataset** (`soumyakushwaha`) | ISL cross-dataset check (never trained) | Undocumented | **CC0-1.0** | https://www.kaggle.com/datasets/soumyakushwaha/indian-sign-language-dataset |
| **Ramakrishna Mission / RKMVERI ISL Dictionary Portal** (`indiansignlanguage.org`, Coimbatore) | ISL vocabulary reference only (word names only; no media or descriptions used) | N/A (vocabulary index only) | **Permission & licensing to be requested** *(no media included; not the government ISLRTC dictionary)* | https://indiansignlanguage.org/ |

### Required CC-BY-4.0 Attribution Text & Vocabulary Reference Notes

- **INCLUDE-50:** *"INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition" by Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, and Mitesh Khapra (ACM Multimedia 2020), Zenodo DOI `10.5281/zenodo.4010759`, licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: extracted 30-frame 126-dimensional MediaPipe hand landmarks to train the on-device `isl-dynamic-v2` classifier.*
- **Mendeley Multimodal ISL:** *"Indian Sign Language Multimodal Dataset" by Pratiksha Hambir et al., Mendeley Data DOI `10.17632/2tj6c7pzfk.3`, licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: extracted 164-dimensional hand landmarks to train the opt-in experimental `isl-static-v1` classifier.*
- **Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI, Coimbatore — `indiansignlanguage.org`):** Used strictly as a **vocabulary reference (English word names only, no media used)** for the starter ISL vocabulary list in `src/config/islVocabulary.json` (not yet reviewed by an ISL signer). Permission and licensing are to be requested from RKMVERI; no images, videos, or sign descriptions from the portal are included in SignSpeak. This portal is an institutional vocabulary reference and is **NOT the government ISLRTC dictionary**.

### Verified License Caveats

- **Massey University ASL (`ayuraj/asl-dataset`):** The Kaggle mirror carries a `CC0-1.0` tag, whereas the original Barczak et al. (2011) Massey University academic release has no explicit CC0 waiver and expects academic citation (*Barczak, A. L. C., Reyes, N. H., Abastillas, M., Piccio, A., & Susnjak, T. (2011), Res. Lett. Inf. Math. Sci., 15, 12–20*). Confirm rights before commercial redistribution.
- **INCLUDE-50 MediaPipe Mirror (`danielelvs/include50_mediapipe`):** Upstream INCLUDE-50 videos on Zenodo are verified `CC-BY-4.0`, but the Hugging Face pre-extracted landmark mirror has no model/dataset card or explicit license field (`license: None`). For strict provenance, re-extract landmarks directly from Zenodo `4010759` (instructions in `NEEDS_FROM_USER.md`).
- **RKMVERI Portal (`indiansignlanguage.org`):** Permission and licensing are to be requested from RKMVERI; only unreviewed English word names appear in `src/config/islVocabulary.json` (zero portal media or descriptions bundled).
- **SignSpeak Source Code License:** No software license has been chosen yet for SignSpeak's own source code (see `NEEDS_FROM_USER.md`).

## Known Limitations

- **Known weak ASL letters (`asl-static-v5`):** `A, T, S, N, M, X, Q, P, R, D` remain the weakest or most frequently confused letters (`T` 25.0%, `M` 62.9%, `N` 65.2%, `S` 77.0% on 4-dev-signer CV; `T→N`, `A→S`, `X→P`, `D→X`, `T→S`, `M→N`, `Q→L` on `juanjodurillo/asl-hg` P9–P10). `J` and `Z` use a motion heuristic and are experimental. Confusable groups (`{P, G, K}`, `{A, E, M, N, O, S, T}`, `{R, U}`, `{C, O}`) use extended stability, top-3 candidate chips, and configurable spell-correction suggestions (`src/config/spellCorrection.json`), while `J` and `Z` require a confirmation tap by default and are never auto-spoken. You can also use **Teach → Calibrate for me** to train an on-device personal calibration layer for your own hands without modifying the shared model.
- **Small Multi-Signer ASL Test Split (`Experimental`):** `asl-static-v5` (`v5.0.0`, isotropic 1:1, `geom-v1`) achieves **88.92% ± 2.95%** across 4 unseen dev signers (CV), **93.95%** on 2 unseen held-out test signers (`massey_hand1`, `massey_hand3`, `testSetPreviouslyInspected: true`), **85.35%** on `dorukdemirci` (`testSetPreviouslyInspected: true`), and **85.97%** on `juanjodurillo/asl-hg` P9–P10 (2 unseen signers; now treated as inspected). It stays **Experimental** until evaluated once on `>= 6` fresh, untouched unseen signers.
- **Unreviewed ISL Content, Non-Held-Out ISL Word Model & Missing ISL Static Model:** `isl-dynamic-v2` (50 INCLUDE-50 words, 7 signers) is active and SHA-256 verified, but its published splits are not signer-held-out (`heldOutBySigner: false`), so SignSpeak displays **"Not independently evaluated"** with zero accuracy percentages; if its files are missing or fail hash check, live ISL recognition disables itself with `"ISL word recognition is unavailable: model files are missing"`. `public/models/isl-static-v1/` remains missing and disabled by default. All 90 entries in `src/config/islVocabulary.json` and all 32 draft ISL walkthroughs start `unreviewed`. Unreviewed ISL walkthroughs are hidden by default behind `"Show unreviewed ISL guidance"`, recognized ISL outputs carry an `"unreviewed"` tag, and reference-only vocabulary words are labeled `"No recognition yet, not reviewed."`.
- **Heuristic ASL Dynamic Fallback**: ASL `J`, `Z`, and basic dynamic words (`Hello`, `Thank you`, `Yes`, `No`, `Please`, `Help`) run on heuristic motion rules (`J` and `Z` are tagged `experimental`, require a confirmation tap by default, and never auto-speak) until a trained 30-frame model passing `>= 10` clips/class is loaded.
- **MediaPipe Detection Bias & Non-Manual Markers**: Hand landmark detection degrades in dim lighting, rapid motion blur, or occluded fist shapes, and facial expressions/head cues are not yet captured by hand-only landmarks.
