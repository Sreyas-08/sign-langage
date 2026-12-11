# External Data, Evaluation & Signer-Review Needs (`NEEDS_FROM_USER.md`)

SignSpeak currently ships two verified real-data bundled TF.js models — **`asl-static-v5`** (`v5.0.0`, `geom-v1`, isotropic 1:1) and **`isl-dynamic-v2`** (`v2.0.0`, INCLUDE-50 50 ISL words, `landmarks-v1` 30×126, 16:9 target-aspect adapted, `heldOutBySigner: false`). Optional static ISL fingerspelling (**`isl-static-v1`**) remains missing and disabled by default, while **`asl-static-v4`** and **`isl-dynamic-v1`** are kept as **retired** historical records only (never loaded at runtime). All bundled models keep the **Experimental** badge until the data, evaluation, and fluent Deaf signer review items below are completed.

> **Important Backup Reminder:** Keep an external copy of `public/models/` (including `asl-static-v5/` and `isl-dynamic-v2/`) outside this sandbox/tool so trained binary weights (`model.json` + `weights.bin`) cannot be lost on future sandbox resets.

---

## 0. Current Model File Status, Retired Records & Inspected-Dataset Log

### Per-File Verification Status

| Model Directory | Files Present | Files Missing | SHA-256 Status | Runtime Behavior |
|---|---|---|---|---|
| `public/models/asl-static-v5/` | `model.json`, `metadata.json`, `weights.bin`, `evaluation.json` | None | **VERIFIED** (`62a3e698294a8d90e66cb153648a890d8b1440cf35d0128f7f9b08293060de1f`) | Active bundled ASL model (`"Bundled model v5.0.0"`) |
| `public/models/isl-dynamic-v2/` | `model.json`, `metadata.json`, `weights.bin`, `evaluation.json` | None | **VERIFIED** (`d11ccdbbe888e8ecfb6762fe49d6863be22d0ffeb3f263dc51b8ec47aea8e96a`) | Active bundled ISL word model (`"Bundled model v2.0.0"`, displays `"Not independently evaluated"`, zero accuracy figures) |
| `public/models/asl-static-v4/` | `evaluation.json` (untouched retired record) | `model.json`, `metadata.json`, `weights.bin` | Retired (replaced by `asl-static-v5`) | Unused at runtime |
| `public/models/isl-dynamic-v1/` | `evaluation.json`, `metadata.json` (untouched retired record) | `model.json`, `weights.bin` | Retired (replaced by `isl-dynamic-v2`) | Unused at runtime |
| `public/models/isl-static-v1/` | None (**entire directory missing**) | `model.json`, `metadata.json`, `weights.bin`, `evaluation.json` | Cannot verify (missing) | Marked unavailable; ISL fingerspelling toggle locked off |

### Inspected Evaluation Sets (Do NOT Tune On These)

From now on, treat **all four** of the following evaluation sets as **previously inspected** — do **not** use any of them to choose features, hyperparameters, augmentation, thresholds, or models:
1. **`massey_hand1` & `massey_hand3`** (2 unseen signers, 711 samples; `testSetPreviouslyInspected: true` in `evaluation.json`).
2. **`dorukdemirci/asl-alphabet-dataset`** (1,789 samples, signer count unknown; `testSetPreviouslyInspected: true` in `evaluation.json`).
3. **`juanjodurillo/asl-hg` (official test split `P9–P10`, 2 documented unseen signers, 4,591 samples):** Untouched at the time `asl-static-v5` was evaluated (**85.97%** overall: `P9` 87.86%, `P10` 83.99%), and **must be treated as inspected from now on** (do not edit `public/models/asl-static-v5/evaluation.json` to change its historical record, and do not tune on `P9–P10`).

Make all future tuning decisions strictly on the **4 dev signers** (`danrasband_01`, `massey_hand2`, `massey_hand4`, `massey_hand5`) plus any new dedicated training/dev volunteer signers, and reserve a fresh untouched volunteer test set (`>= 6` signers) for one-time final evaluation.

### Model Test & Verification Status (`asl-static-v5`, `isl-dynamic-v2`, Retired `v4`/`v1`, Absent `isl-static-v1`)

- All active `asl-static-v5` and `isl-dynamic-v2` tests verify SHA-256 hashes, TF.js loading, label parity, and provenance rules directly (and `npm run verify:models` confirms retired `asl-static-v4` and `isl-dynamic-v1` ship no active weights). The two TypeScript tests and one Python test covering absent `public/models/isl-static-v1/` skip explicitly with the stated reason `"isl-static-v1 model files are absent (optional ISL fingerspelling disabled by default)"` until real ISL fingerspelling files are provided.

### Rebuilding `public/models/isl-dynamic-v2/` Directly from Zenodo 4010759 (Optional Strictest Provenance)

`isl-dynamic-v2` was trained on INCLUDE-50 MediaPipe hand landmarks from `danielelvs/include50_mediapipe` (derived from Zenodo 4010759, `CC-BY-4.0`, 958 clips: 689 train / 77 val / 192 test across 50 words). For strictest upstream provenance (re-extracting directly from Zenodo raw videos instead of the Hugging Face landmark mirror):
1. Download the `CC-BY-4.0` INCLUDE-50 videos from Zenodo (`https://zenodo.org/records/4010759`, DOI `10.5281/zenodo.4010759`).
2. Extract 30-frame 126-dimensional MediaPipe hand landmarks into `python_pipeline/data/include50_raw_hands.npz` (keys `sequences`, `signs`, `splits`).
3. Run:
   ```bash
   cd python_pipeline
   python3 train_isl_dynamic.py \
     --input ./data/include50_raw_hands.npz \
     --export-dir ../public/models/isl-dynamic-v3 \
     --model-version 3.0.0 \
     --seed 42
   ```

---

## 1. Software License Choice Needed for SignSpeak's Own Code

SignSpeak's Credits modal and `README.md` document the licenses of the **training datasets**, **not** the license of SignSpeak's own source code. Before publishing or redistributing the repository:
- **Action needed from repository owner:** Choose a software license for SignSpeak's code (for example, MIT, Apache-2.0, or GPL-3.0) and add a root `LICENSE` file plus `"license"` field in `package.json`. No software license has been chosen automatically.

---

## 2. Dynamic ASL Model Blocker (Public Datasets Requiring Manual Download / Rule Acceptance)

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

## 3. Weak-Letter Volunteer Collection Protocol (`A, T, S, N, M, X, Q, P, R, D`) & Fresh Untouched Test Set

Current `asl-static-v5` (`v5.0.0`, isotropic 1:1, `geom-v1`) evaluation summary:
- **88.92% ± 2.95% mean across 4 unseen dev signers** (leave-one-dev-signer-out CV on `danrasband_01`, `massey_hand2`, `massey_hand4`, `massey_hand5`; pooled **89.00%**).
- **93.95% on 2 unseen held-out test signers** (`massey_hand1`, `massey_hand3`, 711 samples, `testSetPreviouslyInspected: true`).
- **85.35% on `dorukdemirci/asl-alphabet-dataset`** (1,789 samples, signer count unknown, `testSetPreviouslyInspected: true`).
- **85.97% on `juanjodurillo/asl-hg` (`P9–P10`)** (2 unseen signers, 4,591 samples, untouched at evaluation time; **now treated as inspected**).
- **Priority weak letters to improve:** **`A, T, S, N, M, X, Q, P, R, D`** (dev-CV lowest: `T` 25.0%, `M` 62.9%, `N` 65.2%, `S` 77.0%; `asl-hg` P9–P10 worst confusions: `T→N` 52.5%, `A→S` 48.7%, `X→P` 48.0%, `D→X` 32.5%, `T→S` 29.1%, `M→N` 22.5%, `Q→L` 18.6%).

SignSpeak keeps the **Experimental** badge until evaluated **once** on **at least 6 fresh, untouched unseen signers** across diverse hands, phones, camera angles, and everyday rooms.

### Short Landmarks-Only Consent Note (Read & Confirm with Each Volunteer)

> *“You are recording anonymous 3D hand-landmark coordinates (21 points per hand) using SignSpeak’s offline Teach tab. No camera video, photos, names, or audio are saved or uploaded—only numeric hand coordinates tagged with an anonymous volunteer ID (e.g., `volunteer_01`) and session ID. Participation is voluntary and you may stop or delete your file at any time.”*

### Recommended Volunteer Pool & Target Counts (Do NOT Mix Test & Training Volunteers)

- **Pool 1 — Fresh Untouched Test Set (strictly held out; NEVER used for training or tuning in the first evaluation):**
  - **Volunteers:** At least **6–8 distinct people** (`volunteer_test_01` through `volunteer_test_08`).
  - **Samples per volunteer:** Full **A–Z** (`>= 10` samples per letter; **`15–20` samples per letter** for the 10 weak letters `A, T, S, N, M, X, Q, P, R, D`), split across **at least 2 sessions** (click **New Session** in Teach between sessions).
- **Pool 2 — Future Training/Dev Expansion Pool (kept in a separate folder from Pool 1):**
  - **Volunteers:** **10–15 additional distinct people** (`volunteer_train_01` ...) focusing especially on the 10 weak letters (`20–30` samples per weak letter per volunteer, `10+` for other letters).

### Per-Volunteer Recording Protocol in the **Teach** Tab (6–10 minutes)

1. Open **Teach** in ASL mode and set a unique **Signer ID** (e.g., `volunteer_test_01`) and **Session ID** (`session_1`).
2. **Re-form the hand between every capture:** Lower/relax your hand completely between shots so consecutive samples are not near-identical burst frames.
3. **Vary distance & framing:** Record close (~35 cm), medium (~55 cm), and arm's-length (~80 cm) while keeping the full wrist and all fingertips inside the frame.
4. **Vary camera angles & orientation:** Capture straight-on, slight left/right yaw (`±25°`), and natural downward tilt—especially for **`P`** and **`Q`** (frontal + angled, not only side-profile) and **`A / S / T / N / M`** (clear thumb position across angles).
5. **Include both hands & varied devices/lighting:** Encourage both left-handed and right-handed signers (and both hands if comfortable), across different phones (`9:16` portrait) and laptops (`16:9` / `4:3`), in everyday rooms (window light, overhead indoor light, slightly warm/cool rooms—avoid pitch dark).
6. Tap **New Session** halfway through, record the second round, tap **Export Dataset** (`signspeak-dataset-asl.json`), rename it to `<signerId>.json`, and tap **Clear all data** before the next volunteer.

### Importing into a Fresh Untouched Test Set & Evaluating `asl-static-v5` Once

Place **only Pool 1** (`volunteer_test_*.json` — never training volunteers) into `python_pipeline/data/volunteer_exports/` and run:

```bash
cd python_pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Validate signerId/sessionId, audit per-signer coverage, and build the fresh untouched test NPZ
#    (Strictly untouched — do NOT mix this file into training for the first evaluation!)
python3 import_volunteer_exports.py \
  --exports-dir ./data/volunteer_exports \
  --out-dir ./data/fresh_volunteer_test_by_signer \
  --out-npz ./data/fresh_volunteer_test.npz \
  --language ASL \
  --min-per-letter 10

# 2. Evaluate bundled asl-static-v5 ONCE without tuning (reporting overall + weak-letter accuracy)
python3 -c '
import json, numpy as np
from pathlib import Path
from pipeline_utils import append_engineered_hand_features

WEAK = ["A", "T", "S", "N", "M", "X", "Q", "P", "R", "D"]
d = np.load("./data/fresh_volunteer_test.npz", allow_pickle=True)
X164 = np.asarray([append_engineered_hand_features(x.tolist()) for x in d["X"]], dtype=np.float32)
y, signers = d["y"], d["signer_ids"]

meta = json.loads(Path("../public/models/asl-static-v5/metadata.json").read_text())
mj = json.loads(Path("../public/models/asl-static-v5/model.json").read_text())
wb = Path("../public/models/asl-static-v5/weights.bin").read_bytes()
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
print(f"Fresh untouched volunteer test (asl-static-v5): {np.mean(preds == y_v)*100:.1f}% across {len(set(s_v))} unseen signers ({len(y_v)} samples)")
for s in sorted(set(s_v)):
    m = s_v == s
    print(f"  {s}: {np.mean(preds[m] == y_v[m])*100:.1f}% ({int(m.sum())} samples)")
print("Weak-letter breakdown:")
for ch in WEAK:
    m = y_v == ch
    if m.sum():
        print(f"  {ch}: {np.mean(preds[m] == y_v[m])*100:.1f}% ({int((preds[m]==y_v[m]).sum())}/{int(m.sum())})")
'
```

You can also use the **Self-Test** tab on your own device to view the **Known Weak Letters (`A, T, S, N, M, X, Q, P, R, D`)** table — always labeled *"Personal check from one person, not an accuracy measurement."*

---

## 4. Indian Sign Language (ISL) Evaluation, Deaf Signer Review & Pending Institutional Replies

1. **Signer-held-out ISL evaluation (currently `heldOutBySigner: false`):**
   - `isl-dynamic-v2` (INCLUDE-50, `CC-BY-4.0`, 50 words, 7 signers, active and SHA-256 verified) does not publish per-video signer IDs, so the published INCLUDE-50 train/val/test split is not signer-held-out. SignSpeak therefore displays `"Not independently evaluated"` with zero ISL accuracy numbers. (`isl-dynamic-v1` is retired and unused at runtime.)
   - `isl-static-v1` (Mendeley Multimodal ISL, `CC-BY-4.0`, 4 participants, 25 static letters) scored only **16.2%** on an independent CC0 cross-dataset check (`soumyakushwaha/indian-sign-language-dataset`) due to small size and 1-hand vs 2-hand regional differences. Its directory is currently missing and the toggle is locked off.
   - **Needed:** Multi-signer ISL recordings with explicit signer IDs (at least **6 unseen fluent ISL signers** across multiple regions of India and phones) to independently evaluate both the 50-word dynamic model and static fingerspelling.
2. **Fluent Deaf ISL signer review (`ISL_WALKTHROUGH_REVIEW.md` + `python_pipeline/apply_signer_review.py`):**
   - **All 90 entries** in `src/config/islVocabulary.json` (50 with `isl-dynamic-v2` vocabulary entries + 40 reference-only words) and **all 32 of 32** draft ISL walkthroughs start **`reviewStatus: "unreviewed"`**.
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
3. **ISLRTC and RKMVERI (`indiansignlanguage.org`) follow-ups:**
   - **RKMVERI (`indiansignlanguage.org`, Coimbatore):** Permission and licensing are **to be requested** for referencing the Ramakrishna Mission ISL dictionary portal. Currently SignSpeak includes **English word names only** (no images, videos, or sign descriptions) as an unreviewed vocabulary reference, and explicitly notes it is **NOT the government ISLRTC dictionary**.
   - **ISLRTC (Indian Sign Language Research and Training Centre):** Confirmation and licensing are needed for verification of core everyday entries **`Hello`**, **`Please`**, **`Yes`**, and **`No`** (marked `"not found in portal index: needs ISLRTC or signer confirmation"` in `src/config/islVocabulary.json`) and for verifying ISL alphabet hand-count claims (two-handed letters, `C`, `Z` — currently **unverified, pending ISLRTC or signer confirmation**).
4. **Missing verified ISL alphabet source:**
   - All 26 draft ISL alphabet walkthroughs (`A–Z`, including `C`) remain unreviewed because there is currently no signer-verified, permissively licensed multi-signer two-hand ISL alphabet reference dataset bundled.
   - **Needed:** A verified multi-signer ISL alphabet source (with explicit license, signer IDs, and regional variant documentation) reviewed by fluent Deaf ISL signers before enabling ISL fingerspelling or alphabet walkthroughs by default.

---

## 5. Dataset License Caveats to Confirm Before Commercial Redistribution

During license verification, three upstream caveats were found and are also surfaced inside the app's **Credits & Data Sources** modal and `README.md`:

1. **Massey University ASL (`ayuraj/asl-dataset`):**
   - The Kaggle mirror (`https://www.kaggle.com/datasets/ayuraj/asl-dataset`) is tagged **`CC0: Public Domain`**, **however** the original 2011 Massey University academic publication (*Barczak et al., 2011, "A new 2D static hand gesture colour image dataset for ASL gestures"*) does not publish an explicit CC0 waiver and conventionally expects academic citation.
   - **Action needed if shipping commercially:** Confirm permission directly with the Massey University authors or replace Massey training/test signers with explicitly CC0/CC-BY/Apache-2.0 multi-signer volunteer recordings.
2. **INCLUDE-50 Pre-Extracted Landmarks Mirror (`danielelvs/include50_mediapipe`):**
   - The original INCLUDE-50 dataset on Zenodo (`https://zenodo.org/records/4010759`, DOI `10.5281/zenodo.4010759`) is verified **`CC-BY-4.0`** (with required attribution to Sridhar et al., ACM MM 2020, now included in the app and `README.md`).
   - However, the Hugging Face pre-extracted MediaPipe mirror (`https://huggingface.co/datasets/danielelvs/include50_mediapipe`) has **no dataset card and `license: None`**.
   - **Action needed for strictest provenance:** Download the original `CC-BY-4.0` INCLUDE-50 videos directly from Zenodo `4010759` and re-run MediaPipe hand landmark extraction locally before retraining `python_pipeline/train_isl_dynamic.py`.
3. **Ramakrishna Mission / RKMVERI ISL Dictionary Portal (`indiansignlanguage.org`):**
   - Vocabulary reference only (English word names only in `src/config/islVocabulary.json`; zero portal media or sign descriptions included). Permission and licensing are **to be requested** from RKMVERI; do not bundle any portal media or text descriptions without written permission.

---

## 6. Real-Device Testing Needed (Live ASL Jitter, Aspect Ratio, Thumb Tracking & `A` vs `Y`)

Please capture the following on real phones and laptops to verify `asl-static-v5` and the updated jitter-tolerant velocity gate in live use:

1. **Test setup metadata to record alongside each run:**
   - **Device & OS:** e.g., iPhone 15 / iOS 18, Pixel 8 / Android 15, MacBook Air M2.
   - **Browser & version:** e.g., Safari, Chrome Mobile, Firefox.
   - **Camera & orientation:** Front vs Back camera, Portrait vs Landscape.
   - **Signer hand:** Left hand vs Right hand (and whether front-camera mirroring is ON/OFF).
   - **Lighting & distance:** Overhead/window/backlit, approximate hand-to-camera distance, and whether wrist + all fingertips remain inside the frame.
2. **Four-run Live Comparison Test (A/B) in Self-Test:**
   - SignSpeak's default Reading speed is **Balanced** (~0.7s hold, 75% agreement, 200ms jitter spike tolerance). **Careful** is `"slower, steadier"` (~1.0s hold, 80% agreement, 220ms jitter spike tolerance), and **Fast** is `"may misfire between letters"` (~0.4s hold, 65% agreement, 160ms jitter spike tolerance).
   - Open **Self-Test → Live Comparison Test (A/B)**, fill in the editable device/browser/camera/orientation/hand/lighting form once, and run all 4 configurations signing **A–Z** once each:
     - **Run A:** Live aspect correction **On** + **Balanced**
     - **Run B:** Live aspect correction **On** + **Careful**
     - **Run C:** Live aspect correction **Off** + **Balanced**
     - **Run D:** Live aspect correction **Off** + **Careful**
   - Export each run as JSON or CSV (saved locally in IndexedDB with zero video or images), then summarize all 4 runs with:
     ```bash
     python3 python_pipeline/summarize_ab_runs.py run_a.json run_b.json run_c.json run_d.json
     ```
     All summary tables are labeled *"One person's check, not an accuracy measurement."*
   - Optionally press `D` in **Interpret**, toggle **Trace: ON** and **Thumb Overlay: ON (raw/smooth)**, and tap **Export JSON** to inspect per-frame `classifierSource`, `predictError`, `liveAspectCorrection`, velocity, thumb/pinky landmarks, top-3 scores, and commits (zero video or images).
3. **Specific reviewer notes to write down:**
   - Confirm the active classifier readout next to live letters and in the status bar shows `"Bundled model v5.0.0"` (or `"Your calibration"` / `"Your Teach model"` when intentionally enabled).
   - Check whether brief hand tremor / webcam jitter no longer resets the hold ring or flashes `"Adjusting, hold steady"`, while moving between two letters still avoids accidental transition commits.
   - Review the **Known Weak Letters (`A, T, S, N, M, X, Q, P, R, D`)** table in the Self-Test summary to see which confusions appear on your camera and lighting.

---

## 7. Why Camera Shape (Aspect Ratio) Mismatches Happen

MediaPipe outputs hand landmarks as normalized `x` and `y` coordinates between `0` and `1` across the image width and height. When a camera frame is not square (for example, a `16:9` laptop webcam or a `9:16` portrait phone), `1.0` in `x` covers a different physical distance than `1.0` in `y`.

Each bundled model's training aspect ratio is recorded in `src/config/modelInputAspect.json` (keyed by model id, version, and hash without altering model metadata):
- **`asl-static-v5` (ASL alphabet, active):** Trained on isotropic `1:1` aspect-corrected landmarks (`strategy: "isotropic-1-to-1"`). With **Settings → Live aspect correction** enabled (default **On**), `1:1`, `4:3`, `16:9`, and `9:16` frames produce identical normalized landmark vectors (`< 1e-5` diff).
- **`isl-dynamic-v2` (INCLUDE-50, 50 ISL words, active):** Trained on uncorrected `16:9` (`1920×1080`) videos; live landmarks from `1:1`, `4:3`, `16:9`, and `9:16` cameras are converted to isotropic `1:1` and re-expressed in `16:9` via `src/config/modelInputAspect.json`. (`isl-dynamic-v1` is retired.)
- **`isl-static-v1` (Mendeley Multimodal ISL — model files currently missing):** Recorded on square `1:1` frames; currently marked unavailable with the ISL fingerspelling toggle locked off.
