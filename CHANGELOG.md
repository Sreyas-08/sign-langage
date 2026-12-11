# Changelog

All notable changes to SignSpeak are documented in this file.

## 0.5.0-beta.1 (Experimental Beta Hardening)

### Camera Safety & Lifecycle
- Added monotonic camera request tokens so rapid start/stop or front/back toggles never leave orphaned `MediaStream` tracks active.
- Added track `ended`/`mute`/`unmute` recovery handling, automatic background pause on `visibilitychange`/`pagehide`, and stream release after 30 seconds in the background with a one-tap `"Camera paused, tap to resume"` banner.
- Relaxed camera `frameRate` to a soft preference and preserved `facingMode` during `OverconstrainedError` fallback; separated `video.play()` `AbortError` from fatal camera failures.
- Added `"On-device only"` privacy indicator alongside the active camera state.

### Local Data, Storage & Privacy
- Moved Teach sample datasets and personal calibration samples to IndexedDB (`signspeak-user-data-v1`) with verified read-back migration from `localStorage` and visible save-failure banners.
- Added **"Your data on this device"** inventory in Settings showing approximate sizes, per-category JSON export, per-category delete, and two-step **"Delete everything on this device"**.
- Added plain-language **Privacy** modal explaining what stays on-device and what is never stored or uploaded.

### Offline, PWA & Hosting
- Reduced PWA precache size from 41.33 MB unique (78.20 MB raw manifest) to **27.01 MB** (~35% smaller) by removing duplicate manifest entries, retired model folders, and the unused ES-module MediaPipe WASM binary.
- Switched service worker updates to user-prompted reload (`registerType: 'prompt'`) with `"Ready to work offline"` and `"A new version is available, reload to update"` notices.
- Added `public/_headers` (Netlify/Cloudflare) and `vercel.json` with `Permissions-Policy`, `Referrer-Policy`, cache headers, and `Content-Security-Policy-Report-Only`.
- Added `<noscript>` fallback and top-level React `AppErrorBoundary`.

### Recognition Pipeline, Timing, Speech & ISL Honesty
- Enforced strictly monotonic MediaPipe `detectForVideo` timestamps with session resets on camera switch/restart.
- Added frame-rate-independent timestamp resampling (`toTimeNormalizedFeatureMatrix`) for 30-frame dynamic sign windows across 15–30 fps cameras.
- Expanded missing-model warning banner to cover load errors, SHA-256 hash mismatches, predict errors, and geometric fallback output, plus a one-tap `"Use the bundled model"` reset when a personal override is active.
- Added Safari/iOS-safe `SpeechController` with user-gesture audio unlock, serialized `cancel()`/`speak()` race protection, and visible voice status notices.
- Added explicit `"ISL: vocabulary and review only (recognition unavailable)"` fallback wording when `isl-dynamic-v2` is unavailable, and added font & library attributions in Credits.

### Repository Hygiene
- Split `src/ml/ml.test.ts` into focused test modules (`normalization`, `smoother`, `models`, `isl`, `diagnostics`), added `scripts/verify_models.mjs`, CI workflow, `python_pipeline/constraints.txt`, and `CONTRIBUTING.md`.
- Removed unused packages (`motion`, `autoprefixer`, `esbuild`) and deprecated `scripts/train_bundled_asl_model.ts`.

## 0.4.0 (Bundled Models v5 / v2 & Classifier Clarity)
- Built and verified isotropic 1:1 `asl-static-v5` (`v5.0.0`, 164-dim `geom-v1`, 88.92% 4-dev-signer CV) and `isl-dynamic-v2` (`v2.0.0`, INCLUDE-50 50 words, 30×126 `landmarks-v1`, 16:9 adapted).
- Added explicit active classifier source indicator, jitter-tolerant velocity gate, and weak-letter Self-Test reporting.
