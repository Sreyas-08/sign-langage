# SignSpeak (`v0.5.0-beta.1` — Experimental Beta)

SignSpeak is an **on-device, experimental** ASL fingerspelling recognizer with an experimental ISL vocabulary guide and optional 50-word ISL recognition mode, running completely in your browser with **self-hosted MediaPipe Tasks Vision**, **TensorFlow.js**, **self-hosted fonts**, and the **Web Speech API**.

## What SignSpeak Is — and Is Not

- **What it is:** A 100% browser-local experimental tool for ASL fingerspelling (`A–Y` static model plus experimental `J`/`Z` motion rules), a 50-word experimental ISL word recognizer (`INCLUDE-50`), an offline Teach & Personal Calibration workbench, a two-way typed-reply billboard, a local Self-Test mode, and a Sign Guide.
- **What it is not:** SignSpeak is **not** a substitute for a qualified sign language interpreter, **not** suitable for medical, legal, or emergency communication, and **not** a full grammatical ASL or ISL translator (it uses hand landmarks only and does not capture facial expressions or other non-manual markers).

---

## Bundled Models & Honest Accuracy Summary

Every bundled model's `model.json` + `weights.bin` is SHA-256 verified at runtime via Web Crypto against `metadata.json` and `evaluation.json`. Accuracy numbers are **never** displayed unless `heldOutBySigner` is `true`, the dataset is real (not synthetic or single-signer Teach data), and the SHA-256 hash matches.

| Model Directory | Status | Scope | Evaluation Summary (Signer Counts & Test Type) |
| --- | --- | --- | --- |
| `public/models/asl-static-v5/` | **Active (`v5.0.0`, Experimental)** | ASL static letters `A–Y` (24 classes, `geom-v1` 164 features, isotropic `1:1`; `J`/`Z` remain on an experimental motion heuristic) | **88.92% ± 2.95%** mean (pooled **89.00%**) across **4 unseen dev signers** (`danrasband_01`, `massey_hand2`, `massey_hand4`, `massey_hand5`, leave-one-signer-out CV — badge headline). Held-out test (`massey_hand1`, `massey_hand3`, **2 unseen signers**, 711 samples, `testSetPreviouslyInspected: true`): **93.95%**. Cross-dataset `dorukdemirci` (1,789 samples, signer count unknown, `testSetPreviouslyInspected: true`): **85.35%**. Cross-dataset `juanjodurillo/asl-hg` (`P9–P10`, **2 unseen signers**, 4,591 samples, untouched at evaluation time; **now treated as inspected**): **85.97%**. |
| `public/models/isl-dynamic-v2/` | **Active (`v2.0.0`, Experimental)** | 50 everyday ISL words (`INCLUDE-50`, `landmarks-v1` `30×126`, `16:9` aspect adapted via `modelInputAspect.json`) | **Not independently evaluated** (7 documented signers, 958 clips across published splits, `heldOutBySigner: false`). SignSpeak **never displays accuracy percentages for ISL**. If files are missing or fail SHA-256 verification, live ISL recognition disables itself with `"ISL word recognition is unavailable: model files are missing"` (no geometric fallback). |
| `public/models/isl-static-v1/` | **Absent / Disabled** | Optional 2-hand ISL fingerspelling | Files are absent; ISL fingerspelling toggle stays locked off and no code path produces ISL letters. |
| `public/models/asl-static-v4/` | **Retired (unused)** | Historical `evaluation.json` only | Replaced by `asl-static-v5`; never loaded at runtime. |
| `public/models/isl-dynamic-v1/` | **Retired (unused)** | Historical `metadata.json` + `evaluation.json` only | Replaced by `isl-dynamic-v2`; never loaded at runtime. |

- **Known weak ASL letters (`asl-static-v5`):** `A, T, S, N, M, X, Q, P, R, D` (dev-CV lowest: `T` 25.0%, `M` 62.9%, `N` 65.2%, `S` 77.0%; `asl-hg` P9–P10 worst confusions: `T→N` 52.5%, `A→S` 48.7%, `X→P` 48.0%, `D→X` 32.5%, `T→S` 29.1%, `M→N` 22.5%, `Q→L` 18.6%). `asl-static-v5` remains labeled **Experimental** until evaluated once on `>= 6` fresh, untouched unseen signers (see `NEEDS_FROM_USER.md`).
- **ISL Review & Honesty Status:** All **90 of 90** entries in `src/config/islVocabulary.json` and all **32 of 32** draft ISL walkthroughs start **`unreviewed`**. Unreviewed ISL walkthrough guidance is hidden by default behind the `"Show unreviewed ISL guidance"` toggle; recognized unreviewed ISL outputs display an **`unreviewed`** tag; non-model vocabulary words show **`"No recognition yet, not reviewed."`**; and if `isl-dynamic-v2` is unavailable, ISL mode labels itself **`"ISL: vocabulary and review only (recognition unavailable)"`**. Vocabulary word names drawn from the Ramakrishna Mission (RKMVERI) portal (`indiansignlanguage.org`) are used strictly as an unreviewed word-name reference (zero portal media or descriptions used; **not** the government ISLRTC dictionary; permission and licensing to be requested).

---

## Privacy & Local Storage (Matches Runtime Code)

Everything runs **100% on-device**. SignSpeak makes **zero third-party network requests**, includes **no analytics or telemetry**, and **never stores, saves, or uploads camera video frames or images**.

- **Stored locally in IndexedDB (`signspeak-user-data-v1`, `signspeak-self-test-v1`, and TensorFlow.js IndexedDB stores):**
  - **Teach sample datasets** (`teach_dataset_ASL`, `teach_dataset_ISL`): numeric 3D hand-landmark vectors only (migrated safely from `localStorage` with read-back verification).
  - **Personal calibration samples** (`personal_calibration_samples_ASL`): numeric landmark attempts only.
  - **Personal trained TF.js models & calibration head:** `indexeddb://signspeak-user-*` (isolated per language from bundled models).
  - **Self-Test history:** text predictions, confidences, timestamps, and viewport metadata (no images/video).
- **Stored locally in `localStorage`:** App settings, theme/reading-speed preferences, custom vocabulary words, and small model/calibration metadata descriptors.
- **Full user control in Settings → "Your data on this device" & Privacy modal:** Inspect approximate byte sizes per category, export any category as JSON, delete individual categories, or wipe everything on the device with a two-step confirmation. If browser storage is full or blocked, SignSpeak shows a visible save-error banner instead of failing silently.

---

## Offline Install & Hosting

- **Precache size:** **27.01 MB (`~27 MB`)** across 26 unique precached assets (down from 41.33 MB unique / 78.20 MB raw manifest prior to beta hardening, ~35% smaller) — includes the app shell, self-hosted `Plus Jakarta Sans` & `JetBrains Mono` fonts, MediaPipe `hand_landmarker.task` + `vision_wasm_internal.{js,wasm}`, `asl-static-v5`, and `isl-dynamic-v2`.
- **Service Worker updates:** Configured with `registerType: 'prompt'` so updates never silently disrupt an active camera session; shows `"Ready to work offline"` when cached and `"A new version is available, reload to update"` with a Reload button when a new build is ready.
- **Camera safety:** Automatically releases the camera stream after 30 seconds in a background tab (`visibilitychange` / `pagehide`) with a one-tap `"Camera paused, tap to resume"` banner, prevents rapid start/stop race conditions, and keeps `"On-device only"` visible beside `"Camera On"`.
- **HTTPS required:** Browsers require HTTPS for `getUserMedia` and Service Workers (only `localhost` is exempt).
- **Static hosting configs included:**
  - **Netlify / Cloudflare Pages:** Ready-to-use `public/_headers` (immutable caching on `/assets/*`, `/mediapipe/*`, `/models/*`, `/fonts/*`; `no-cache` on `/index.html`, `/sw.js`, `/manifest.webmanifest`; `Permissions-Policy: camera=(self), microphone=(), geolocation=()`; `Referrer-Policy: no-referrer`; `X-Content-Type-Options: nosniff`; `X-Frame-Options: SAMEORIGIN`; `Content-Security-Policy-Report-Only`).
  - **Vercel:** Ready-to-use `vercel.json` with identical headers and SPA fallback rewrite.
  - **Testing `Content-Security-Policy-Report-Only` before enforcing:** Deploy to a staging URL, open DevTools Console in both **Chrome** and **Safari** (desktop & iOS), exercise camera start, ASL/ISL recognition, Teach training, and offline reload, and verify zero CSP violation reports before renaming the header from `Content-Security-Policy-Report-Only` to `Content-Security-Policy`.

---

## Local Setup & Commands

- **Node.js:** `>= 20.0.0` (Node 22 LTS recommended)
- **Python:** `3.11+` (stdlib only for `npm run test:py`; optional training uses `python_pipeline/requirements.txt` + `python_pipeline/constraints.txt`)
- **Lockfile:** `bun.lock` (single lockfile; do not add `package-lock.json`)

```bash
# Install dependencies
bun install --frozen-lockfile

# Local dev server (http://localhost:3000)
npm run dev

# Full verification suite (typecheck + TS tests + Python tests + model SHA-256 check + build)
npm run check

# Individual commands
npm run lint           # tsc --noEmit
npm test               # TypeScript unit tests (tsx --test)
npm run test:py        # Python pipeline unit tests (unittest)
npm run verify:models  # SHA-256 check for bundled models, retired dirs, and ISL vocab provenance
npm run build          # Production Vite + PWA build into dist/
npm run preview        # Preview production build locally
```

---

## Offline Model Training Pipeline (`python_pipeline/`)

To train future multi-signer models (e.g., `asl-static-v6` or `isl-dynamic-v3`) without overwriting existing model directories:

```bash
cd python_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt

# Example: extract isotropic 126-feature landmarks from a multi-signer dataset
python extract_asl_dataset.py \
  --dataset-dir ./data/asl_multi_signer_images \
  --layout auto \
  --dataset-name "Your Multi-Signer ASL Dataset" \
  --dataset-version "2026.1" \
  --dataset-license "CC-BY-4.0" \
  --dataset-source "https://your-dataset-source.example" \
  --out-npz ./data/asl_landmarks.npz \
  --out-csv ./data/asl_landmarks.csv

# Train strict 3-way signer-held-out Dense model + evaluation.json
python train_asl_static.py \
  --config config.json \
  --input ./data/asl_landmarks.npz \
  --export-dir ../public/models/asl-static-v6
```

- **ISL two-hand mirroring policy:** Disabled by default (`horizontal_mirror: false` in `python_pipeline/config_isl.json`).
- **Deaf ISL signer review workflow:** Print or share `ISL_WALKTHROUGH_REVIEW.md`, record feedback in `python_pipeline/signer_review_template.csv`, and apply via `python3 python_pipeline/apply_signer_review.py`.
- See **`NEEDS_FROM_USER.md`** for the volunteer collection protocol for weak letters (`A, T, S, N, M, X, Q, P, R, D`), dynamic ASL dataset blockers, and ISL retraining instructions.

---

## Credits, Fonts, Libraries & Licensing

No raw images or videos from any sign language dataset are redistributed inside SignSpeak.

### Datasets & Vocabulary References
- **INCLUDE-50** (Sridhar et al., ACM MM 2020, Zenodo DOI `10.5281/zenodo.4010759`, **CC-BY-4.0**): 30-frame 126-dim MediaPipe hand landmarks used to train `isl-dynamic-v2`. *(Note: the Hugging Face pre-extracted mirror `danielelvs/include50_mediapipe` lacks an explicit license field; re-extraction steps from Zenodo are in `NEEDS_FROM_USER.md`.)*
- **Massey University ASL** (Barczak et al., 2011; Kaggle mirror `ayuraj/asl-dataset` tagged **CC0-1.0**; original academic release expects citation — confirm rights before commercial use).
- **Dan Rasband ASL Alphabet Test** (**CC0-1.0**, `danrasband/asl-alphabet-test`).
- **ASLNow! Fingerspelling** (`sid220/asl-now-fingerspelling`, **MIT**, train-only in `asl-static-v5`).
- **ASL Fingerspelling Dataset** (`dorukdemirci/asl-alphabet-dataset`, **Apache-2.0**, previously inspected cross-dataset check).
- **ASL Hand Gestures** (`juanjodurillo/asl-hg`, official test split `P9–P10`, now treated as inspected; check upstream license).
- **Mendeley Multimodal ISL** (Hambir et al., DOI `10.17632/2tj6c7pzfk.3`, **CC-BY-4.0**, referenced for absent `isl-static-v1`).
- **Indian Sign Language Dataset** (`soumyakushwaha`, **CC0-1.0**, cross-dataset check only).
- **Ramakrishna Mission / RKMVERI ISL Dictionary Portal** (`indiansignlanguage.org`): unreviewed English word-name reference only (zero media/descriptions used; permission and licensing to be requested; **not** the government ISLRTC dictionary).

### Self-Hosted Fonts & Open-Source Libraries
- **Fonts:** `Plus Jakarta Sans` (SIL OFL-1.1) and `JetBrains Mono` (SIL OFL-1.1), bundled locally under `public/fonts/`.
- **Libraries:** `@mediapipe/tasks-vision` (Apache-2.0), `@tensorflow/tfjs` (Apache-2.0), `React` / `React DOM` (MIT), `Lucide Icons` (ISC), `Tailwind CSS` (MIT), `Vite` / `vite-plugin-pwa` / `Workbox` (MIT).

### SignSpeak Source Code License (Not Yet Chosen)
> **Notice:** No software license has been chosen yet for SignSpeak's own source code. Before publishing or redistributing this repository, the repository owner must choose a license (for example MIT, Apache-2.0, or GPL-3.0) and add a root `LICENSE` file and `"license"` field in `package.json`.

---

## Known Limitations & Roadmap

- **Known limitations:** Weak ASL letters (`A, T, S, N, M, X, Q, P, R, D`), experimental heuristic `J`/`Z` and ASL dynamic words, small unseen-signer count (`< 6` fresh untouched signers), non-signer-held-out ISL word model (`Not independently evaluated`), absent `isl-static-v1`, unreviewed ISL vocabulary/walkthroughs, no non-manual markers (face/head), and sensitivity to dim lighting or motion blur.
- **Roadmap (requires human volunteers & reviewers — see `NEEDS_FROM_USER.md`):**
  1. Real-device field testing on `>= 2` Android phones and `>= 1` iPhone (Safari/Chrome camera lifecycle, TTS unlock, and offline PWA).
  2. Fluent Deaf ISL signer review of all 32 walkthroughs and 90 vocabulary entries, plus outreach to RKMVERI and ISLRTC.
  3. Diverse multi-signer volunteer data collection (`>= 6` fresh untouched test signers + `10–15` training signers focused on weak letters) and signer-held-out ISL fingerspelling/word datasets.
  4. Choose a software license for SignSpeak's source code and maintain an external backup of `public/models/`.
