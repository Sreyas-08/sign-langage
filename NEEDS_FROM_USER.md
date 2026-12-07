# External Data, Evaluation & Signer-Review Needs (`NEEDS_FROM_USER.md`)

SignSpeak is designed to ship **three real-data TF.js models** — `asl-static-v4` (ASL alphabet), `isl-dynamic-v1` (50 everyday ISL words from INCLUDE-50), and `isl-static-v1` (25 static ISL letters from Mendeley Multimodal ISL, labeled **very limited**). All three keep the **Experimental** badge until the gaps below are resolved with independent data and fluent Deaf signer review.

---

## 0. Urgent Blocker: Missing Bundled Model Files After Sandbox Error (Do NOT Retrain)

**Stage 0 / Stage 1 Verification Gate Status: BLOCKED ON MISSING MODEL FILES (ASL is running on the geometric fallback until model files are restored).**  
Checked on 2026-12-06 across all three locations:
- **Workspace disk (`public/models/asl-static-v4/`):** ONLY `evaluation.json` (20,589 B) is present. `model.json`, `metadata.json`, and `weights.bin` are **missing**. (`public/models/isl-dynamic-v1/` also misses `model.json` and `weights.bin`; `public/models/isl-static-v1/` does not exist.)
- **Local dev server (`http://localhost:3000/models/asl-static-v4/{model.json,metadata.json,weights.bin}`):** Returns Vite's SPA fallback (`HTTP 200 text/html`, 2,264 B of `index.html`), causing JSON parse failure in `fetchAndVerifyBundledSlot()` and falling back to the unverified geometric rules.
- **Deployed preview URL (`https://ais-pre-gcybnepuedzrne6tfwvxpg-934145155272.asia-northeast1.run.app/models/asl-static-v4/*`):** Returns `HTTP 404` (`text/html`, 272 B) for `model.json`, `metadata.json`, `weights.bin`, and `evaluation.json`.

Per evaluation provenance rules, **no replacement weights were retrained**, no `evaluation.json` hashes were modified, `isl-static-v1` is marked **unavailable** with the ISL fingerspelling toggle locked off, the **Live Comparison Test (A/B)** harness refuses to run live comparisons until Stage 1 hashes verify, and the main UI now states plainly **"The recognition model could not be loaded. Letters will be unreliable."** instead of quietly falling back. Any replay run without the real models is **geometric fallback — 0 real signers, synthetic/Demo Hand logic check only, not accuracy**.

### Stage 1 Per-File Verification Table

Note: SignSpeak's Python exporter and unit tests name the binary shard `weights.bin` (referenced inside `model.json`'s `weightsManifest[0].paths`).

| Model Directory | File | Status | Expected SHA-256 (`model.json` + `weights.bin`) | Hash Check |
|---|---|---|---|---|
| `public/models/asl-static-v4/` | `evaluation.json` | Present (untouched) | `487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258` | — |
| `public/models/asl-static-v4/` | `model.json` | **MISSING** | (part of hash above) | **Cannot verify (missing)** |
| `public/models/asl-static-v4/` | `metadata.json` | **MISSING** | `487947dafa78ef7827e4f86b0e1f42b7d81b31695b502e8afbc91eac104ed258` | **Cannot verify (missing)** |
| `public/models/asl-static-v4/` | `weights.bin` | **MISSING** | (part of hash above) | **Cannot verify (missing)** |
| `public/models/isl-dynamic-v1/` | `evaluation.json` | Present (untouched) | `cd2305745846abcc0ddf605bf190154f40687173bd840381f55c4cf1e6b84bd8` | — |
| `public/models/isl-dynamic-v1/` | `metadata.json` | Present (untouched) | `cd2305745846abcc0ddf605bf190154f40687173bd840381f55c4cf1e6b84bd8` | Metadata matches `evaluation.json` |
| `public/models/isl-dynamic-v1/` | `model.json` | **MISSING** | (part of hash above) | **Cannot verify (missing)** |
| `public/models/isl-dynamic-v1/` | `weights.bin` | **MISSING** | (part of hash above) | **Cannot verify (missing)** |
| `public/models/isl-static-v1/` | `model.json`, `metadata.json`, `weights.bin`, `evaluation.json` | **ENTIRE DIRECTORY MISSING** | None on disk | **Cannot verify (missing)** |

### Current Test Suite Counts (Blocked on Missing Files Above)

- **TypeScript (`npx tsx --test src/ml/ml.test.ts`):** All logic tests pass; **7 pre-existing model-artifact tests fail** with `ENOENT` on missing `public/models/asl-static-v4/{model.json,metadata.json}` and `public/models/isl-dynamic-v1/model.json`.
- **Python (`python3 -m unittest discover -s python_pipeline -p "test_*.py" -v`):** **12 / 16 passing**, **2 skipped** (`numpy`/`cv2` not installed), **2 errors** — both `FileNotFoundError` on missing `public/models/asl-static-v4/metadata.json` and `public/models/isl-static-v1/metadata.json`.

### Exact restore & verification steps

1. Copy the original directories (`public/models/asl-static-v4/{model.json,metadata.json,weights.bin}`, `public/models/isl-dynamic-v1/{model.json,weights.bin}`, and optionally `public/models/isl-static-v1/*`) from your local backup or git history into `public/models/`. (The current Cloud Run preview URL returns `HTTP 404` for `/models/...`, so the files must come from your local backup or artifact archive.)
2. Verify that the SHA-256 of `model.json` + `weights.bin` matches `evaluation.json` without editing any `evaluation.json`:
   ```bash
   node -e '
   const fs = require("fs"), crypto = require("crypto");
   for (const dir of ["public/models/asl-static-v4", "public/models/isl-dynamic-v1"]) {
     const h = crypto.createHash("sha256")
       .update(fs.readFileSync(dir + "/model.json"))
       .update(fs.readFileSync(dir + "/weights.bin"))
       .digest("hex");
     const ev = JSON.parse(fs.readFileSync(dir + "/evaluation.json", "utf8"));
     console.log(dir, h === ev.modelContentHash ? "HASH MATCH" : "MISMATCH", h);
   }
   '
   ```
3. Re-run `npx tsx --test src/ml/ml.test.ts` and `python3 -m unittest discover -s python_pipeline -p "test_*.py" -v` — the 7 TS and 2 Python model-artifact tests that currently fail with `ENOENT` will pass immediately once these exact files are restored.
4. **Dev-signer Reading Speed preset evaluation blocker:** Evaluating `Fast` / `Balanced` / `Careful` on the 4 dev signers (`danrasband_01`, `massey_hand2`, `massey_hand4`, `massey_hand5` — never `massey_hand1`, `massey_hand3`, or `dorukdemirci`) also requires restoring `public/models/asl-static-v4/*` and having the Kaggle dev-signer images (`ayuraj/asl-dataset` + `danrasband/asl-alphabet-test`) available locally (Kaggle returns HTTP 404 without credentials in this sandbox).

---

## 1. Dynamic ASL Model Blocker (Public Datasets Requiring Manual Download / Rule Acceptance)

No dynamic ASL model is bundled yet because the usable public word/motion ASL datasets could not be downloaded autonomously without Kaggle competition rule acceptance or gated video mirrors:

1. **Google — Isolated Sign Language Recognition (`asl-signs`, Kaggle competition)**
   - **URL:** `https://www.kaggle.com/competitions/asl-signs`
   - **Why blocked:** Requires logging into Kaggle and clicking **"I Understand and Accept"** on the competition rules before downloading (`kaggle competitions download -c asl-signs`).
   - **License:** Competition terms / CC-BY-4.0 landmark files (250 everyday ASL signs, multi-signer MediaPipe Holistic landmarks, ~94k sequences).
2. **WLASL (Word-Level American Sign Language)**
   - **URL:** `https://dxli94.github.io/WLASL/` (GitHub: `dxli94/WLASL`)
   - **Why blocked:** Original video URLs are fragmented across external YouTube/ASLLVD hosts (many dead links) and the Kaggle mirror (`risangbaskoro/wlasl-processed`) has an unclear redistribution license (`unknown`) for bundled redistribution.
3. **Google — ASL Fingerspelling (`asl-fingerspelling`, Kaggle competition, for dynamic `J` and `Z`)**
   - **URL:** `https://www.kaggle.com/competitions/asl-fingerspelling`
   - **Why blocked:** Same Kaggle competition rule-acceptance gate.

### How to build `public/models/asl-dynamic-v1/` (including `J` and `Z`) after accepting competition rules

`J` and `Z` currently stay on the existing on-device motion heuristic (labeled `experimental`, confirmation tap required by default, never auto-spoken). To train a real signer-held-out 30-frame dynamic model for `J`, `Z`, and dynamic ASL words:

```bash
# 1. Accept competition rules on Kaggle and save your API token to ~/.kaggle/kaggle.json:
#    - https://www.kaggle.com/competitions/asl-fingerspelling  (for dynamic J and Z sequences)
#    - https://www.kaggle.com/competitions/asl-signs           (for 250 everyday dynamic ASL words)
mkdir -p python_pipeline/data/asl_fingerspelling_raw python_pipeline/data/asl_signs_raw

kaggle competitions download -c asl-fingerspelling -p python_pipeline/data/asl_fingerspelling_raw
unzip python_pipeline/data/asl_fingerspelling_raw/asl-fingerspelling.zip -d python_pipeline/data/asl_fingerspelling_raw

kaggle competitions download -c asl-signs -p python_pipeline/data/asl_signs_raw
unzip python_pipeline/data/asl_signs_raw/asl-signs.zip -d python_pipeline/data/asl_signs_raw

# 2. Extract normalized 30-frame 126-dim hand-landmark clips (including J, Z, and target words)
#    preserving participant_id so train / val / test are strictly held-out by signer,
#    saving them in SignSpeak's dynamic JSON format (./data/asl_dynamic_clips.json).

# 3. Train and export the 30-frame 1D-CNN dynamic model (requires >= 10 clips per class):
cd python_pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_and_export.py \
  --dataset ./data/asl_dynamic_clips.json \
  --mode dynamic \
  --arch cnn1d \
  --min-dynamic-per-class 10 \
  --out-dir ../public/models/asl-dynamic-v1
```

---

## 2. Fresh Untouched ASL Volunteer Test Set & Targeted `P / T / R` Diversity (To Graduate `asl-static-v4`)

`asl-static-v4` (`v4.0.0`, `pad50_fallback`, `geom-v1` 164 features — **"more fist-letter detection, similar accuracy"** vs `v3.0.0`):
- **88.4% ± 4.2% mean across 4 unseen dev signers** (baseline leave-one-dev-signer-out CV; on identical `pad50_fallback` validation folds `v4` achieved `90.41% ± 3.78%` vs `v3` `87.88% ± 3.49%` — within 1 std overall, chosen because `v4` lifted worst-class `T` from `16.9%` to `44.6%` and `N` from `18.8%` to `52.2%`).
- **92.6% on 2 unseen held-out test signers** (`massey_hand1`, `massey_hand3`, `711` `pad50_fallback` samples — **`testSetPreviouslyInspected: true`**, and **not directly comparable** to the earlier 549-sample `no_pad` `v3` test split).
- **84.5% on `dorukdemirci/asl-alphabet-dataset`** (`Apache-2.0`, 1,789 detected images — **`cross-dataset check, signer count unknown, previously inspected`**, `testSetPreviouslyInspected: true`, `heldOutBySigner: false`). Because it was inspected to diagnose `P` (0.0%), `T` (29.8%), and `R` (34.7%), it is **no longer an untouched test set**.
- **Why no `v5` model was shipped (honest null result):** Four candidate fixes for `P`, `T`, and `R` (global palm orientation features, stronger rotation/scale/yaw augmentation, signer+class reweighting, and combined) were tested on dev-signer CV only; **none** passed the keep rule (every candidate dropped >3 points on other letters such as `D`, `F`, `H`, or `N`). Dev diagnosis showed `P` (side-profile training camera angle vs frontal/angled webcam), `T` (thumb-tuck variation across signers), and `R` (MediaPipe tip-flattening at 200–224px in natural rooms) are **data-coverage / camera-angle problems**, not fixable by tweaking features on the same 4 dev signers.

SignSpeak keeps the **Experimental** badge until `asl-static-v4` (or a future model) is evaluated **once** on **at least 6 fresh, untouched unseen signers** across diverse hands, phones, camera angles, and everyday rooms.

### Short Consent Note (Read & Confirm with Each Volunteer)

> *“You are recording anonymous 3D hand-landmark coordinates (21 points per hand) for SignSpeak’s offline sign language evaluation. No camera video, photos, names, or audio are saved or uploaded—only numeric hand coordinates tagged with an anonymous volunteer ID (e.g., `volunteer_01`). Participation is voluntary and you may stop or delete your file at any time.”*

### Per-Volunteer Recording Target (5–8 minutes in Teach Tab)

- **Volunteers needed:** At least **6 distinct people** (`role: fresh-untouched-test-only` — do NOT train or tune on them). Additional volunteers in a separate training pool are needed specifically for **`P`** (frontal + downward-pointing angles, not only side profile), **`T`** (natural tucked thumb), and **`R`** (varied distances & room lighting).
- **Coverage:** Full **A–Z** (`>= 10` samples per letter per volunteer; `15–20` for confusable letters `A, C, E, M, N, O, P, Q, R, S, T, U`).
- **Variation:** Vary hand distance (keep full wrist inside frame), natural wrist/camera angles (`±25°`), left- and right-handed signers, different phones/laptops, and everyday lighting.
- **Export:** Tag `Signer ID` as `volunteer_01`, `volunteer_02`, ..., tap **Export Dataset**, and tap **Clear all data** before the next volunteer.

### Importing & Evaluating `asl-static-v4` Once

Place all downloaded files into `python_pipeline/data/volunteer_exports/` and run:

```bash
cd python_pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Validate signerId/sessionId and build fresh untouched test NPZ
python import_volunteer_exports.py \
  --exports-dir ./data/volunteer_exports \
  --out-dir ./data/fresh_volunteer_test_by_signer \
  --out-npz ./data/fresh_volunteer_test.npz \
  --language ASL \
  --min-per-letter 10

# 2. Evaluate bundled asl-static-v4 ONCE without tuning
python -c '
import json, numpy as np
from pathlib import Path
from pipeline_utils import append_engineered_hand_features

d = np.load("./data/fresh_volunteer_test.npz", allow_pickle=True)
X164 = np.asarray([append_engineered_hand_features(x.tolist()) for x in d["X"]], dtype=np.float32)
y, signers = d["y"], d["signer_ids"]

meta = json.loads(Path("../public/models/asl-static-v4/metadata.json").read_text())
mj = json.loads(Path("../public/models/asl-static-v4/model.json").read_text())
wb = Path("../public/models/asl-static-v4/weights.bin").read_bytes()
weights, off = {}, 0
for m in mj["weightsManifest"]:
    for spec in m["weights"]:
        n = int(np.prod(spec["shape"]))
        weights[spec["name"]] = np.frombuffer(wb, dtype=np.float32, count=n, offset=off).reshape(spec["shape"])
        off += n * 4

labels = meta["labels"]
mask = np.isin(y, labels)
h = X164[mask]
for layer in mj["modelTopology"]["config"]["layers"]:
    cls, name = layer["class_name"], layer["config"]["name"]
    if cls == "Dense":
        h = h @ weights[f"{name}/kernel"] + weights[f"{name}/bias"]
        if layer["config"].get("activation") == "relu": h = np.maximum(h, 0)
    elif cls == "BatchNormalization":
        g, b = weights[f"{name}/gamma"], weights[f"{name}/beta"]
        mu, var = weights[f"{name}/moving_mean"], weights[f"{name}/moving_variance"]
        h = g * (h - mu) / np.sqrt(var + layer["config"].get("epsilon", 1e-3)) + b

preds = np.array([labels[i] for i in h.argmax(axis=1)])
y_v, s_v = y[mask], signers[mask]
print(f"Fresh untouched volunteer test: {np.mean(preds == y_v)*100:.1f}% across {len(set(s_v))} unseen signers ({len(y_v)} samples)")
for s in sorted(set(s_v)):
    m = s_v == s
    print(f"  {s}: {np.mean(preds[m] == y_v[m])*100:.1f}% ({int(m.sum())} samples)")
'
```

---

## 3. Indian Sign Language (ISL) Evaluation, Deaf Signer Review & Pending Institutional Replies

1. **Signer-held-out ISL evaluation (currently `heldOutBySigner: false` on both models):**
   - `isl-dynamic-v1` (INCLUDE-50, `CC-BY-4.0`, 50 words, 7 signers) does not publish per-video signer IDs, so the published INCLUDE-50 train/test split is not signer-held-out.
   - `isl-static-v1` (Mendeley Multimodal ISL, `CC-BY-4.0`, 4 participants, 25 static letters) scored only **16.2%** on an independent CC0 cross-dataset check (`soumyakushwaha/indian-sign-language-dataset`) due to small size and 1-hand vs 2-hand regional differences. It is **disabled by default** behind Settings → **"Experimental ISL fingerspelling (very low accuracy)"**.
   - **Needed:** Multi-signer ISL recordings with explicit signer IDs (at least **6 unseen fluent ISL signers** across multiple regions of India and phones) to independently evaluate both the 50-word dynamic model and static fingerspelling.
2. **Fluent Deaf ISL signer review (`ISL_WALKTHROUGH_REVIEW.md` + `python_pipeline/apply_signer_review.py`):**
   - **All 90 entries** in `src/config/islVocabulary.json` (50 with `isl-dynamic-v1` support + 40 reference-only words) and **all 32 of 32** draft ISL walkthroughs start **`reviewStatus: "unreviewed"`**.
   - All unreviewed walkthroughs are hidden by default behind **"Show unreviewed ISL guidance"** (with the **"Not reviewed by an ISL signer. May be incorrect."** warning banner). Recognized ISL outputs carry a small **`unreviewed`** tag, and reference-only vocabulary words appear only in the ISL Vocabulary List labeled **`"No recognition yet, not reviewed."`**.
   - **How to apply signer review results once collected:**
     1. Share **`ISL_WALKTHROUGH_REVIEW.md`** and **`python_pipeline/signer_review_template.csv`** (`word,status,reviewer,date,notes`) with a fluent Deaf ISL signer or educator, starting with **Priority 1 (`Yes`, `Help`)**.
     2. Record each reviewed word's `status` as `correct`, `regional variant`, or `incorrect`, along with `reviewer` name, ISO `date` (`YYYY-MM-DD`), and regional/correction `notes`.
     3. Run the import script to validate and update `src/config/islVocabulary.json` (words marked `incorrect` are automatically flagged and hidden):
        ```bash
        python3 python_pipeline/apply_signer_review.py \
          --csv python_pipeline/signer_review_template.csv \
          --config src/config/islVocabulary.json \
          --in-place
        ```
     4. Re-run `npx tsx --test src/ml/ml.test.ts` and `python3 -m unittest discover -s python_pipeline -p "test_*.py" -v` to confirm every `"reviewed"` entry has valid reviewer provenance.
3. **Pending ISLRTC and RKMVERI (`indiansignlanguage.org`) replies:**
   - **RKMVERI (`indiansignlanguage.org`, Coimbatore):** Permission and licensing have been requested for referencing the Ramakrishna Mission ISL dictionary portal. Currently SignSpeak includes **English word names only** (no images, videos, or sign descriptions) as an unreviewed vocabulary reference, and explicitly notes it is **NOT the government ISLRTC dictionary**.
   - **ISLRTC (Indian Sign Language Research and Training Centre):** Pending reply/confirmation for licensing and verification of core everyday entries **`Hello`**, **`Please`**, **`Yes`**, and **`No`**, which were not found in the portal index and are explicitly marked `"not found in portal index: needs ISLRTC or signer confirmation"` in `src/config/islVocabulary.json`.
4. **Missing verified ISL alphabet source:**
   - All 26 draft ISL alphabet walkthroughs (`A–Z`, including `C`) remain unreviewed because there is currently no signer-verified, permissively licensed multi-signer two-hand ISL alphabet reference dataset bundled. The Mendeley static dataset (4 participants, Maharashtra) mixes 1-handed regional variants (`I`, `L`, `O`, `V`) with 2-handed signs and failed cross-dataset testing (16.2%).
   - **Needed:** A verified multi-signer ISL alphabet source (with explicit license, signer IDs, and regional variant documentation) reviewed by fluent Deaf ISL signers before enabling ISL fingerspelling or alphabet walkthroughs by default.

---

## 4. Dataset License Caveats to Confirm Before Commercial Redistribution

During license verification, three upstream caveats were found and are also surfaced inside the app's **Credits & Data Sources** modal and `README.md`:

1. **Massey University ASL (`ayuraj/asl-dataset`):**
   - The Kaggle mirror (`https://www.kaggle.com/datasets/ayuraj/asl-dataset`) is tagged **`CC0: Public Domain`**, **however** the original 2011 Massey University academic publication (*Barczak et al., 2011, "A new 2D static hand gesture colour image dataset for ASL gestures"*) does not publish an explicit CC0 waiver and conventionally expects academic citation.
   - **Action needed if shipping commercially:** Confirm permission directly with the Massey University authors or replace Massey training/test signers with explicitly CC0/CC-BY/Apache-2.0 multi-signer volunteer recordings.
2. **INCLUDE-50 Pre-Extracted Landmarks Mirror (`danielelvs/include50_mediapipe`):**
   - The original INCLUDE-50 dataset on Zenodo (`https://zenodo.org/records/4010759`, DOI `10.5281/zenodo.4010759`) is verified **`CC-BY-4.0`** (with required attribution to Sridhar et al., ACM MM 2020, now included in the app and `README.md`).
   - However, the Hugging Face pre-extracted MediaPipe mirror (`https://huggingface.co/datasets/danielelvs/include50_mediapipe`) has **no dataset card and `license: None`**.
   - **Action needed for strictest provenance:** Download the original `CC-BY-4.0` INCLUDE-50 videos directly from Zenodo `4010759` and re-run MediaPipe hand landmark extraction locally before retraining `python_pipeline/train_isl_dynamic.py`.
3. **Ramakrishna Mission / RKMVERI ISL Dictionary Portal (`indiansignlanguage.org`):**
   - Vocabulary reference only (English word names only in `src/config/islVocabulary.json`; zero portal media or sign descriptions included). Permission and licensing have been requested from RKMVERI; do not bundle any portal media or text descriptions without written permission.

---

## 5. Real-Device Testing Needed (Live ASL Spurious Output, Thumb Tracking & `A` vs `Y`)

Because the live reviewer notes did not record device/environment details and MediaPipe `HandLandmarker` does not populate per-landmark `visibility` scores on standard hand models, please capture the following on real phones and laptops to verify the live fixes and investigate any remaining thumb-tracking or `A`/`Y` issues:

1. **Test setup metadata to record alongside each run:**
   - **Device & OS:** e.g., iPhone 15 / iOS 18, Pixel 8 / Android 15, MacBook Air M2.
   - **Browser & version:** e.g., Safari, Chrome Mobile, Firefox.
   - **Camera & orientation:** Front vs Back camera, Portrait vs Landscape.
   - **Signer hand:** Left hand vs Right hand (and whether front-camera mirroring is ON/OFF).
   - **Lighting & distance:** Overhead/window/backlit, approximate hand-to-camera distance, and whether wrist + all fingertips remain inside the frame.
2. **Four-run Live Comparison Test (A/B) in Self-Test (once Stage 1 model files are restored):**
   - SignSpeak's default Reading speed is now **Balanced** (~0.7s hold, 75% agreement). **Careful** is labeled `"slower, steadier"` (~1.0s hold, 80% agreement), and **Fast** is labeled `"may misfire between letters"` (~0.4s hold, 65% agreement).
   - Open **Self-Test → Live Comparison Test (A/B)** (unlocked once `public/models/asl-static-v4/*` hashes verify). Fill in the editable device/browser/camera/orientation/hand/lighting form once, then run all 4 configurations in order signing **A–Z** once each (holding each letter until the progress ring fills):
     - **Run A:** Live aspect correction **On** + **Balanced**
     - **Run B:** Live aspect correction **On** + **Careful**
     - **Run C:** Live aspect correction **Off** + **Balanced**
     - **Run D:** Live aspect correction **Off** + **Careful**
   - Export each run as JSON or CSV (saved locally in IndexedDB with zero video or images), then summarize all 4 runs with:
     ```bash
     python3 python_pipeline/summarize_ab_runs.py run_a.json run_b.json run_c.json run_d.json
     ```
     All summary tables are labeled *"One person's check, not an accuracy measurement."*
   - Optionally press `D` in **Interpret**, toggle **Trace: ON** and **Thumb Overlay: ON (raw/smooth)**, and tap **Export JSON** to inspect per-frame `liveAspectCorrection`, velocity, thumb/pinky landmarks, top-3 scores, and commits (zero video or images).
3. **Specific reviewer notes to write down (Aspect Correction, Reading Speed, Thumb Tracking & `A` vs `Y`):**
   - Compare **On vs Off** (Runs A/B vs C/D) on portrait phones (`9:16`) and widescreen webcams (`16:9` / `4:3`) to see whether aspect correction helps or hurts your specific camera.
   - Compare **Balanced vs Careful** (Runs A/C vs B/D): which letters fail, time out, or show top-3 chips instead of committing?
   - Does the skeleton thumb stay aligned on top of your real thumb on portrait phones and 16:9 webcams? If it still looks "off," note *which* letters (`A/S/T/M/N` vs `Y/L`) and whether it drifts, lags, or jumps when occluded.
   - Note whether `A` still triggers `Y` or surfaces the `A/Y` disambiguation chips.

---

## 6. Why Camera Shape (Aspect Ratio) Mismatches Happen — And How SignSpeak Handles Them Without Retraining

MediaPipe outputs hand landmarks as normalized `x` and `y` coordinates between `0` and `1` across the image width and height. When a camera frame is not square (for example, a `16:9` laptop webcam or a `9:16` portrait phone), `1.0` in `x` covers a different physical distance than `1.0` in `y`. If landmarks are normalized without correcting for the frame's width-to-height ratio, a hand appears stretched horizontally on widescreen cameras and stretched vertically on portrait phones.

Each of SignSpeak's three bundled models was trained on slightly different source frames (recorded in `src/config/modelInputAspect.json`, keyed by model id, version, and hash without altering model metadata):

- **`isl-dynamic-v1` (INCLUDE-50, 50 ISL words):** Trained on `16:9` (`1920×1080`) videos whose pre-extracted landmarks were not aspect-corrected. Without retraining, SignSpeak uses **Option B (target-aspect adaptation)**: live landmarks from any camera shape (`1:1`, `4:3`, `16:9`, or `9:16`) are first converted to physically isotropic `1:1` coordinates and then mapped to the model's known `16:9` training aspect ratio before normalization. That way, a phone held vertically (`9:16`) and a laptop webcam (`16:9`) produce the **same** 126-dimensional input vector for `isl-dynamic-v1`.
- **`asl-static-v4` (ASL alphabet):** Trained on a **mixed** pool — mostly square `1:1` datasets (`Massey`, `danrasband`, `grassknoted`, `lexset`, `sign_mnist`, etc.) plus webcam landmarks from `sid220/aslnow` whose original frame aspect ratio was not recorded in the upstream landmark export (`mixed-or-unknown`). Because we cannot know whether `On` (isotropic correction) or `Off` (raw MediaPipe `1:1` scaling) performs better on every real phone and laptop without measuring it, SignSpeak exposes **Settings → Live aspect correction** (**On** by default, **Off** optional), logs it in every debug trace and A/B export, and provides the 4-run **Live Comparison Test (A/B)** in **Self-Test** to compare both directly on real devices.
- **`isl-static-v1` (Mendeley Multimodal ISL, 25 letters):** Recorded on square `1:1` frames (currently marked **unavailable** until its model files are restored, with the ISL fingerspelling toggle locked off).

---

## 7. Future Retraining Plan: ASL `v5` (Document Only — Do NOT Start Training Yet)

Do **not** start retraining until `asl-static-v4` is restored, live A/B comparison data is collected, and fresh multi-signer training data is ready. When building a future `asl-static-v5`:

1. **Handle `sid220/aslnow` unknown frame aspect ratio cleanly:**
   - Either recover the exact capture resolution / aspect ratio per video from upstream `ASLNow` source metadata and apply true isotropic correction, **or** drop (or heavily down-weight) `ASLNow` webcam landmark rows whose original frame aspect ratio cannot be verified so the training distribution is not polluted by unrecoverable aspect stretch.
2. **Regenerate all non-square training datasets with isotropic aspect correction:**
   - Re-extract landmarks from all image/video sources using the exact same isotropic frame-aspect correction (`y *= height / width`, centered on wrist and scaled by `computeHandScale`) shared by `src/ml/normalization.ts` and `python_pipeline/pipeline_utils.py`.
   - Record `trainingFrameAspectRatio: "isotropic-1:1"` in the new model's metadata and `src/config/modelInputAspect.json`.
3. **Add random aspect-stretch augmentation during training:**
   - Apply modest random horizontal/vertical scale jitter (e.g., `±12–15%` aspect ratio stretch) alongside existing rotation/scale/translation augmentation on training signers only, making the classifier resilient to small camera lens distortion, slight tilt, and edge-of-frame crops across phones and webcams.
4. **Keep strict signer-held-out splits and untouched test sets:**
   - Preserve the 3-way **signer-held-out** split (`train / val / test` disjoint by `signerId`), tuning only on dev signers (`danrasband_01`, `massey_hand2`, `massey_hand4`, `massey_hand5` plus any new dedicated training/dev volunteers).
   - Keep existing test sets (`massey_hand1`, `massey_hand3`, and `dorukdemirci/asl-alphabet-dataset`) **strictly untouched** for training/tuning, and evaluate the final candidate **once** on a fresh untouched volunteer test set (`>= 6` unseen signers) before considering removal of the **Experimental** badge.

