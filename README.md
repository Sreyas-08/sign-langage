# SignSpeak

Experimental ASL fingerspelling recognizer with a small experimental ISL word set (not a substitute for an interpreter), running completely in the browser with **self-hosted MediaPipe Tasks Vision**, **TensorFlow.js**, **self-hosted fonts**, and the **Web Speech API**.

All video processing, hand landmark tracking, classification, word autocomplete, and personal model training happen 100% on-device. No video frames or images ever leave your browser.

> **Bundled Model Honesty Notice:**
> - **ASL (`public/models/asl-static-v4/`, `v4.0.0`, `geom-v1` 164 features — Experimental):** Trained on real public ASL landmark data with `pad50_fallback` extraction (`more fist-letter detection, similar accuracy` compared with `v3.0.0`: on identical 4-fold unseen-dev-signer CV, `v4` mean is within 1 std of `v3` overall while lifting worst-class `T` from 16.9% to 44.6% and `N` from 18.8% to 52.2%). In-app badges lead with the conservative 4-signer cross-validation mean (**88% mean across 4 unseen signers (cross-validation)**). Its 2-unseen-signer test split (`711` `pad50_fallback` samples — not directly comparable to the earlier 549-sample `no_pad` `v3` split) and its `dorukdemirci/asl-alphabet-dataset` cross-dataset check (`cross-dataset check, signer count unknown, previously inspected`) are both marked **`testSetPreviouslyInspected: true`**. It stays labeled **Experimental** until evaluated once on `>= 6` fresh, untouched unseen signers across all letters (see `NEEDS_FROM_USER.md`).
> - **ISL (`public/models/isl-dynamic-v1/` + opt-in `public/models/isl-static-v1/` — Experimental, Not independently evaluated):** Live ISL mode runs **word-first** using `isl-dynamic-v1` (50 everyday ISL words from INCLUDE-50, `CC-BY-4.0`, 7 signers, `heldOutBySigner: false`). Recognized unreviewed ISL outputs carry a small **`unreviewed`** tag. Static ISL fingerspelling (`isl-static-v1`, Mendeley Multimodal ISL, `CC-BY-4.0`, 4 signers, very low cross-dataset accuracy) is **off by default** behind Settings → **"Experimental ISL fingerspelling (very low accuracy)"**. In the ISL Sign Guide, **all 32 of 32** draft walkthroughs start unreviewed and are **hidden by default** behind **"Show unreviewed ISL guidance"** (each displaying **"Not reviewed by an ISL signer. May be incorrect."** when revealed). The default ISL Guide view shows the **ISL Vocabulary List** (`src/config/islVocabulary.json`, 90 words: 50 INCLUDE-50 model words + 40 reference-only names labeled **"No recognition yet, not reviewed."** with zero sign descriptions). Vocabulary drawn from the Ramakrishna Mission (RKMVERI) ISL dictionary portal (`indiansignlanguage.org`) is used as a word-name reference only (no media used, not the government ISLRTC dictionary). Because neither ISL dataset provides per-sample signer-held-out test splits, SignSpeak **never displays accuracy percentages for ISL**.

## Features

- **100% Offline-Ready & Self-Hosted ML**: MediaPipe WASM binaries, `hand_landmarker.task`, and all bundled TF.js models (`asl-static-v4`, `isl-dynamic-v1`, `isl-static-v1` + `evaluation.json`) are self-hosted and precached by the PWA service worker on install—zero runtime CDN dependencies.
- **Provenance-Enforced Evaluation UI**: Accuracy figures are **never** shown unless a companion `evaluation.json` manifest passes every check: SHA-256 `modelContentHash` matches the actual loaded `model.json` + weight shards, `heldOutBySigner: true` across a 3-way signer-disjoint split (`train / val / test`), dataset is not synthetic, and data is not single-signer Teach data. ASL leads with its conservative dev-signer cross-validation mean, discloses `testSetPreviouslyInspected`, and retains a visible **Experimental** label until at least 6 fresh, untouched unseen test signers exist.
- **Local Self-Test Mode (On-Device IndexedDB)**: Dedicated **Self-Test** tab that prompts ASL (`A–Z` / static 24 / quick check) or ISL words (50 INCLUDE-50 words / quick check) in randomized order, 3 attempts per sign with a hand re-form step between attempts, saving top prediction + confidence + device metadata locally in IndexedDB (no video/images stored, nothing uploaded). Summarizes per-sign hit rate and confusions with an explicit **"Personal check from one person — not an accuracy measurement"** disclaimer and **Export JSON / CSV**.
- **Indian Sign Language (ISL) Safety-First Support**: Word-first live inference (`isl-dynamic-v1`) with **`unreviewed`** tags on unverified ISL output, TTS-only quick spoken phrases bar (no sign claims), typed ISL vocabulary config (`src/config/islVocabulary.json`) with **`No recognition yet, not reviewed.`** labels for non-model words, off-by-default experimental ISL fingerspelling toggle, off-by-default unreviewed ISL walkthrough guidance toggle (all 32 drafts hidden by default), printable Deaf signer review handout (`ISL_WALKTHROUGH_REVIEW.md`), CSV review import script (`python_pipeline/apply_signer_review.py`), isolated per-language personal IndexedDB storage (`ASL` vs `ISL`), and `python_pipeline/config_isl.json`.
- **Credits & Data Sources Modal**: In-app **Credits & Data Sources** modal (accessible from the footer and Settings) listing every dataset's verified license, authors, source URL, required CC-BY-4.0 attribution text, vocabulary reference notes (`indiansignlanguage.org`), and honest license caveats.
- **Isolated Personal Models**: User-trained models in the **Teach** tab live in per-language IndexedDB namespaces (`indexeddb://signspeak-user-*` for ASL and `indexeddb://signspeak-user-isl-*` for ISL) separate from bundled app models, so app updates or language switches never overwrite user models or datasets.
- **Adaptive Performance Fallback & Confusable-Letter Guardrails**: Continuously monitors FPS (<15 FPS auto-fallback), extends stability hold time (1.5×) for confusable fist/curved/crossed letters, and surfaces vocabulary-ranked top-3 candidate chips before auto-speaking.
- **Hidden-by-Default Debug Panel**: Toggle via **Settings**, by pressing **D**, or by **long-pressing “SignSpeak”** in the header (600ms) on touch devices.
- **Offline Word Autocomplete & Two-Way Mode**: Lazy-loaded offline English vocabulary (`src/data/words/en.ts`) with ASL-aware spell correction and a flippable Two-Way reply billboard.

## Project Structure

```text
├── public/
│   ├── mediapipe/                    # Self-hosted MediaPipe WASM + hand_landmarker.task (precached)
│   ├── models/asl-static-v4/         # Real trained ASL static TF.js model v4.0.0 (pad50_fallback, geom-v1 164-dim)
│   ├── models/isl-dynamic-v1/        # Real trained ISL 50-word dynamic TF.js model (INCLUDE-50, CC-BY-4.0)
│   ├── models/isl-static-v1/         # Opt-in experimental ISL static TF.js model (Mendeley, CC-BY-4.0, very limited)
│   └── pwa-*.png / icon.svg          # PWA icons
├── ISL_WALKTHROUGH_REVIEW.md         # Printable Deaf ISL signer review handout (32 walkthroughs, Priority 1 first)
├── NEEDS_FROM_USER.md                # External dataset blockers, volunteer protocol & license caveats
├── python_pipeline/
│   ├── config.json                   # ASL dataset provenance, 3-way split ratios, geom-v1, seed & export config
│   ├── config_isl.json               # ISL 2-hand config (mirroring disabled by default, J-only dynamic exclusion)
│   ├── fixtures/                     # Cross-language Python/TS geom-v1 feature parity fixtures (excluded from dist/)
│   ├── pipeline_utils.py             # geom-v1 engineered features, slot-swapping mirror, SHA-256 hashing, 3-way splits
│   ├── extract_asl_dataset.py        # ASL/ISL image dataset -> 126-feature NPZ/CSV + pad50_fallback + detection rates
│   ├── train_asl_static.py           # 3-way signer-held-out Dense trainer + dev-signer CV -> TF.js + evaluation.json
│   ├── train_isl_dynamic.py          # 30-frame 1D-CNN ISL dynamic word trainer (INCLUDE-50)
│   ├── train_and_export.py           # Static & 30-frame dynamic trainer (enforces >=10 clips/class for dynamic) + export
│   ├── collect_data.py               # Offline webcam landmark collector with signer_id & session_id tags
│   ├── apply_signer_review.py        # Applies Deaf ISL signer CSV review into src/config/islVocabulary.json
│   ├── signer_review_template.csv    # CSV template (word,status,reviewer,date,notes) for fluent Deaf ISL signers
│   ├── test_pipeline.py              # Python unittest suite for pipeline guarantees, signer review & geom-v1 parity
│   └── requirements.txt
├── tests/fixtures/                   # Test-only provenance fixtures (excluded from production bundle)
├── src/
│   ├── config/islVocabulary.json     # Typed 90-word ISL vocabulary config (all entries start reviewStatus: "unreviewed")
│   ├── components/                   # CameraStage, CaptionTranscript, TwoWayMode, TeachMode, SignGuide, SelfTestMode, SettingsModal, CreditsModal
│   ├── data/                         # credits.ts (verified licenses, attributions & vocabulary references), words/en.ts
│   ├── hooks/                        # useSignCamera, usePWAInstall
│   ├── ml/
│   │   ├── islVocabulary.ts          # Typed ISL vocabulary loader, strict review-metadata validator & guidance gating
│   │   ├── normalization.ts          # Wrist-centered, palm-scaled 63/126-dim normalization + geom-v1 164-dim features
│   │   ├── modelEvaluation.ts        # Strict evaluation.json provenance verification, SHA-256 hashing & dynamic gate
│   │   ├── selfTest.ts               # Local Self-Test deck generator, summary/confusion stats, IndexedDB & JSON/CSV export
│   │   ├── tfjsTrainer.ts            # Per-language bundled loader (SHA-256 verified) + isolated ASL/ISL IndexedDB stores
│   │   ├── confusableGroups.ts       # Language-specific confusable-letter stability extension & candidate chips
│   │   ├── teachQuality.ts           # Framing, confidence & 2-hand ISL capture quality hints
│   │   ├── smoother.ts               # TemporalSmoother, TranscriptBuilder, 30-frame SlidingWindowBuffer
│   │   ├── performanceMonitor.ts     # Adaptive <15 FPS fallback controller
│   │   ├── autocomplete.ts           # Lazy word loader, prefix matching, ASL-aware edit-distance corrector
│   │   ├── aslClassifier.ts          # ASL geometric static fallback + language-aware dynamic fallback
│   │   ├── islClassifier.ts          # Dedicated ISL 2-hand geometric preview & simulated 1/2-hand ISL poses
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

## Training a Real Multi-Signer Model (Replacing the Experimental Synthetic Model)

To replace the bundled experimental synthetic model with a real independently evaluated model, provide a real **multi-signer** ASL alphabet image dataset (with at least 3—and ideally 10+—distinct signers and varied backgrounds).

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

> If a dataset lacks signer IDs (such as the standard single-signer Kaggle ASL Alphabet folder), `extract_asl_dataset.py` will warn you and `train_asl_static.py` will set `"heldOutBySigner": false` in `evaluation.json`. SignSpeak will display **"Not independently evaluated"** with no accuracy numbers rather than reporting inflated single-signer metrics.

### 2. Commands to Extract, Train, Evaluate & Export

```bash
cd python_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Step 1: Extract normalized 126-feature landmarks, log per-class MediaPipe failure rates,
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
  --export-dir ../public/models/asl-static-v1
```

This writes `model.json`, `group1-shard*.bin`, `metadata.json` (`"experimental": false, "trainedOn": "real-dataset"`), and `evaluation.json` (`schemaVersion: "signspeak-evaluation-v1"`) into `public/models/asl-static-v1/`. When SignSpeak loads the model, it hashes `model.json` + weight shards via Web Crypto SHA-256 and only displays accuracy (always paired with unseen signer count, e.g. `"91% on 6 unseen signers"`) if the hash matches and `heldOutBySigner` is `true`.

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

### 4. Training a Real Multi-Signer ISL Two-Hand Model

In Indian Sign Language (ISLRTC standard), almost all letters (`A, B, D–Z`) are **two-handed** (`C` is single-handed, `Z` is **static** two-handed, and `J` is dynamic two-handed). Place a real multi-signer ISL dataset under `python_pipeline/data/isl_multi_signer_images/` using `signer_folders` layout (`<signer_id>/<A..Z>/<image>.jpg`) and run:

```bash
cd python_pipeline
source .venv/bin/activate

# Step 1: Extract 126-feature two-hand landmarks + per-class MediaPipe detection AND two-hand occlusion rates
python extract_asl_dataset.py \
  --config config_isl.json \
  --language ISL \
  --dataset-dir ./data/isl_multi_signer_images \
  --layout signer_folders \
  --dataset-name "Your Multi-Signer ISL Dataset" \
  --dataset-version "2026.1" \
  --dataset-license "CC-BY-4.0" \
  --dataset-source "https://your-isl-dataset-source.example"

# Step 2: Train 3-way signer-held-out ISL static model (excludes J only; Z is static; mirroring disabled)
python train_asl_static.py \
  --config config_isl.json \
  --export-dir ../public/models/isl-static-v1
```

SignSpeak automatically probes `/models/isl-static-v1/` on launch and applies the exact same SHA-256 `modelContentHash` + `heldOutBySigner: true` verification gate before displaying any accuracy figure.

## Deploying over HTTPS (Vercel or Netlify)

Browsers require HTTPS for `navigator.mediaDevices.getUserMedia` and Service Worker installation (only `localhost` is exempt).

1. **Vercel**: Import repo → Framework Preset **Vite**, Build Command `npm run build`, Output Directory `dist`.
2. **Netlify**: Connect repo → Build Command `npm run build`, Publish Directory `dist`. Add `public/_headers` with `Cache-Control: no-cache` on `/sw.js` and `public, max-age=31536000, immutable` on `/mediapipe/*` and `/models/*`.

## Credits & Data Sources

All bundled models are trained strictly on numeric MediaPipe hand landmarks extracted from public sign language datasets. No raw images or videos are redistributed inside SignSpeak.

| Dataset | Language & Role | Signers | Verified License | Source |
| --- | --- | --- | --- | --- |
| **INCLUDE-50** (Sridhar et al., ACM MM 2020) | ISL 50-word dynamic (`isl-dynamic-v1`) | 7 documented (no per-video IDs) | **CC-BY-4.0** *(landmark mirror caveat below)* | https://zenodo.org/records/4010759 |
| **Mendeley Multimodal ISL** (Hambir et al.) | ISL opt-in static (`isl-static-v1`) | 4 documented | **CC-BY-4.0** | https://data.mendeley.com/datasets/2tj6c7pzfk/3 |
| **Massey University ASL** (Barczak et al., 2011) | ASL static (`asl-static-v4`) | 5 documented | **Kaggle mirror: CC0-1.0** *(original academic citation caveat below)* | https://www.kaggle.com/datasets/ayuraj/asl-dataset |
| **Dan Rasband ASL Alphabet Test** | ASL static (`asl-static-v4`) | 1 documented | **CC0-1.0** | https://www.kaggle.com/datasets/danrasband/asl-alphabet-test |
| **ASLNow! Fingerspelling** (`sid220`) | ASL static train-only (`asl-static-v4`) | Undocumented | **MIT License** | https://huggingface.co/datasets/sid220/asl-now-fingerspelling |
| **ASL Fingerspelling Dataset** (`dorukdemirci`) | ASL cross-dataset check (`previously inspected`) | Undocumented | **Apache-2.0** | https://www.kaggle.com/datasets/dorukdemirci/asl-alphabet-dataset |
| **Indian Sign Language Dataset** (`soumyakushwaha`) | ISL cross-dataset check (never trained) | Undocumented | **CC0-1.0** | https://www.kaggle.com/datasets/soumyakushwaha/indian-sign-language-dataset |
| **Ramakrishna Mission / RKMVERI ISL Dictionary Portal** (`indiansignlanguage.org`, Coimbatore) | ISL vocabulary reference only (word names only; no media or descriptions used) | N/A (vocabulary index only) | **Permission & licensing requested** *(no media included; not the government ISLRTC dictionary)* | https://indiansignlanguage.org/ |

### Required CC-BY-4.0 Attribution Text & Vocabulary Reference Notes

- **INCLUDE-50:** *"INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition" by Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, and Mitesh Khapra (ACM Multimedia 2020), Zenodo DOI `10.5281/zenodo.4010759`, licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: extracted 30-frame 126-dimensional MediaPipe hand landmarks to train the on-device `isl-dynamic-v1` classifier.*
- **Mendeley Multimodal ISL:** *"Indian Sign Language Multimodal Dataset" by Pratiksha Hambir et al., Mendeley Data DOI `10.17632/2tj6c7pzfk.3`, licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: extracted 164-dimensional hand landmarks to train the opt-in experimental `isl-static-v1` classifier.*
- **Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI, Coimbatore — `indiansignlanguage.org`):** Used strictly as a **vocabulary reference (English word names only, no media used)** for the starter ISL vocabulary list in `src/config/islVocabulary.json` (not yet reviewed by an ISL signer). Permission and licensing have been requested from RKMVERI; no images, videos, or sign descriptions from the portal are included in SignSpeak. This portal is an institutional vocabulary reference and is **NOT the government ISLRTC dictionary**.

### Verified License Caveats

- **Massey University ASL (`ayuraj/asl-dataset`):** The Kaggle mirror carries a `CC0-1.0` tag, whereas the original Barczak et al. (2011) Massey University academic release has no explicit CC0 waiver and expects academic citation (*Barczak, A. L. C., Reyes, N. H., Abastillas, M., Piccio, A., & Susnjak, T. (2011), Res. Lett. Inf. Math. Sci., 15, 12–20*). Confirm rights before commercial redistribution.
- **INCLUDE-50 MediaPipe Mirror (`danielelvs/include50_mediapipe`):** Upstream INCLUDE-50 videos on Zenodo are verified `CC-BY-4.0`, but the Hugging Face pre-extracted landmark mirror has no model/dataset card or explicit license field (`license: None`). For strict provenance, re-extract landmarks directly from Zenodo `4010759` (instructions in `NEEDS_FROM_USER.md`).
- **RKMVERI Portal (`indiansignlanguage.org`):** Pending permission and licensing confirmation from RKMVERI; only unreviewed English word names appear in `src/config/islVocabulary.json` (zero portal media or descriptions bundled).

## Known Limitations

- **Known weak letters:** P, T, R, and closed-fist letters (A, E, M, N, O, S, T) are often confused; J and Z use a motion heuristic and are experimental. Confusable groups (`{P, G, K}`, `{A, E, M, N, O, S, T}`, `{R, U}`, `{C, O}`) use extended stability, top-3 candidate chips, and configurable spell-correction suggestions (`src/config/spellCorrection.json`), while `J` and `Z` require a confirmation tap by default and are never auto-spoken. You can also use **Teach → Calibrate for me** to train an on-device personal calibration layer for your own hands without modifying the shared model.
- **Small Multi-Signer ASL Test Split & Camera-Angle Gaps (`Experimental`)**: `asl-static-v4` (`v4.0.0`, `pad50_fallback`, `geom-v1`) is trained on 6 documented signers (`88% mean across 4 unseen signers` on dev CV; `"more fist-letter detection, similar accuracy"` vs `v3`). Both the 2-unseen-signer test split and the `dorukdemirci` cross-dataset check are marked `testSetPreviouslyInspected: true`. Candidate `v5` changes for `P`, `T`, and `R` did not pass the dev-CV keep rule because the underlying gap is limited camera-angle and natural-room training diversity (e.g., training `P` is predominantly side-profile). It stays **Experimental** until evaluated on `>= 6` fresh, untouched unseen signers.
- **Unreviewed ISL Vocabulary, Walkthroughs & Very Limited ISL Fingerspelling**: All 90 entries in `src/config/islVocabulary.json` and all 32 draft ISL walkthroughs start `unreviewed`. Unreviewed ISL walkthroughs are hidden by default behind `"Show unreviewed ISL guidance"`, recognized ISL outputs carry an `"unreviewed"` tag, and reference-only vocabulary words are labeled `"No recognition yet, not reviewed."`. Static ISL fingerspelling (`isl-static-v1`) is off by default behind `"Experimental ISL fingerspelling (very low accuracy)"`. Neither ISL model has signer-held-out evaluation (`heldOutBySigner: false`).
- **Heuristic ASL Dynamic Fallback**: ASL `J`, `Z`, and basic dynamic words (`Hello`, `Thank you`, `Yes`, `No`, `Please`, `Help`) run on heuristic motion rules (`J` and `Z` are tagged `experimental`, require a confirmation tap by default, and never auto-speak) until a trained 30-frame model passing `>= 10` clips/class is loaded.
- **MediaPipe Detection Bias & Non-Manual Markers**: Hand landmark detection degrades in dim lighting, rapid motion blur, or occluded fist shapes, and facial expressions/head cues are not yet captured by hand-only landmarks.

