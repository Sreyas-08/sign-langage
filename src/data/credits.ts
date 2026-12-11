export interface DatasetCreditEntry {
  id: string;
  name: string;
  language: 'ASL' | 'ISL';
  authors: string;
  sourceUrl: string;
  sourceLabel: string;
  license: string;
  licenseUrl: string;
  usedFor: string;
  signerCountNote: string;
  attributionText: string;
  licenseNote?: string;
}

export const DATASET_CREDITS: ReadonlyArray<DatasetCreditEntry> = [
  {
    id: 'massey-asl',
    name: 'Massey University ASL Hand Gesture Dataset (via ayuraj/asl-dataset)',
    language: 'ASL',
    authors:
      'Andre L. C. Barczak, Napoleon H. Reyes, Mary E. Abastillas, A. Piccio, & Teo Sušnjak (2011); Kaggle mirror by Ayush Thakur',
    sourceUrl: 'https://www.kaggle.com/datasets/ayuraj/asl-dataset',
    sourceLabel: 'kaggle.com/datasets/ayuraj/asl-dataset',
    license: 'Academic Research (Kaggle mirror tagged CC0-1.0)',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    usedFor:
      'Static ASL alphabet training, dev-signer cross-validation (hand2, hand4, hand5), and previously inspected 2-signer test split (hand1, hand3). Only MediaPipe hand landmarks were extracted.',
    signerCountNote: '5 documented signers (hand1–hand5)',
    attributionText:
      'Barczak, A. L. C., Reyes, N. H., Abastillas, M. E., Piccio, A., & Sušnjak, T. (2011). "A New 2D Static Hand Gesture Colour Image Dataset for ASL Gestures." Research Letters in the Information and Mathematical Sciences, 15, 12–20. Massey University.',
    licenseNote:
      'Important license note: The Kaggle mirror lists CC0-1.0, but the original 2011 Massey University academic release has no explicit CC0 waiver from the original authors and requests academic citation. Treat commercial redistribution cautiously until verified or replaced with explicitly permissive multi-signer ASL data.',
  },
  {
    id: 'danrasband-asl',
    name: 'ASL Alphabet Test (Dan Rasband)',
    language: 'ASL',
    authors: 'Dan Rasband',
    sourceUrl: 'https://www.kaggle.com/datasets/danrasband/asl-alphabet-test',
    sourceLabel: 'kaggle.com/datasets/danrasband/asl-alphabet-test',
    license: 'CC0-1.0 (Public Domain)',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    usedFor:
      'Real-room static ASL alphabet dev signer (danrasband_hand1) in training and 4-fold dev-signer cross-validation. Landmarks only.',
    signerCountNote: '1 documented signer (danrasband_hand1)',
    attributionText: 'Dan Rasband, "ASL Alphabet Test" (Kaggle, CC0-1.0 Public Domain).',
  },
  {
    id: 'sid220-asl-now',
    name: 'ASLNow! Fingerspelling Landmark Dataset',
    language: 'ASL',
    authors: 'sid220 (ASLNow!)',
    sourceUrl: 'https://huggingface.co/datasets/sid220/asl-now-fingerspelling',
    sourceLabel: 'huggingface.co/datasets/sid220/asl-now-fingerspelling',
    license: 'MIT License',
    licenseUrl: 'https://opensource.org/licenses/MIT',
    usedFor:
      'Webcam MediaPipe hand-landmark frames used strictly in training folds only (never in validation or test splits because signer IDs are not published).',
    signerCountNote: 'Multiple participants, signer IDs undocumented (train-only)',
    attributionText:
      'sid220, "ASLNow! Fingerspelling Dataset" (Hugging Face, MIT License).',
  },
  {
    id: 'dorukdemirci-asl',
    name: 'ASL Alphabet Dataset (Doruk Demirci)',
    language: 'ASL',
    authors: 'Doruk Demirci',
    sourceUrl: 'https://www.kaggle.com/datasets/dorukdemirci/asl-alphabet-dataset',
    sourceLabel: 'kaggle.com/datasets/dorukdemirci/asl-alphabet-dataset',
    license: 'Apache-2.0',
    licenseUrl: 'https://www.apache.org/licenses/LICENSE-2.0',
    usedFor:
      'Cross-dataset check only (never used for training). Marked testSetPreviouslyInspected: true after inspecting P/T/R errors.',
    signerCountNote: 'Signer count undocumented (not signer-held-out)',
    attributionText:
      'Doruk Demirci, "ASL Alphabet Dataset" (Kaggle, Apache License 2.0).',
  },
  {
    id: 'include-50-isl',
    name: 'INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition (INCLUDE-50)',
    language: 'ISL',
    authors:
      'Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, & Mitesh M. Khapra (AI4Bharat, IIT Madras)',
    sourceUrl: 'https://zenodo.org/records/4010759',
    sourceLabel: 'zenodo.org/records/4010759 (DOI: 10.5281/zenodo.4010759)',
    license: 'CC-BY-4.0',
    licenseUrl: 'https://creativecommons.org/licenses/by/4.0/',
    usedFor:
      'Bundled 50-word dynamic ISL 30-frame temporal model (public/models/isl-dynamic-v2/; supersedes retired isl-dynamic-v1). Hand landmarks only; not signer-held-out because per-video signer IDs are not published.',
    signerCountNote: '7 documented signers (per-video signer IDs unpublished; not signer-held-out)',
    attributionText:
      'Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. M. (2020). "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition." Proceedings of the 28th ACM International Conference on Multimedia (ACM MM 2020), pp. 1366–1375. Dataset DOI: 10.5281/zenodo.4010759. Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Changes made: extracted 30-frame wrist-centered, palm-scaled MediaPipe hand landmarks to train an on-device TF.js classifier.',
    licenseNote:
      'Mirror note: Pre-extracted MediaPipe sequences were downloaded via Hugging Face mirror danielelvs/include50_mediapipe, which does not include its own dataset card license header even though it derives from CC-BY-4.0 INCLUDE-50. Re-extracting directly from Zenodo 4010759 videos is documented in NEEDS_FROM_USER.md.',
  },
  {
    id: 'mendeley-isl',
    name: 'A Multimodal Indian Sign Language Dataset for English and Marathi Alphabet Signs and Numerical Digits',
    language: 'ISL',
    authors:
      'Sarthak Hambir, Atharva Khandagale, Joel Santosh, Varad Gaikwad, Rutuja Rajendra Patil, Ved Mishra, Gagandeep Kaur, Grishma Y. Bobhate, David Bassir, & Ghanshyam Tejani',
    sourceUrl: 'https://data.mendeley.com/datasets/2tj6c7pzfk/3',
    sourceLabel: 'data.mendeley.com/datasets/2tj6c7pzfk/3 (DOI: 10.17632/2tj6c7pzfk.3)',
    license: 'CC-BY-4.0',
    licenseUrl: 'https://creativecommons.org/licenses/by/4.0/',
    usedFor:
      'Optional off-by-default experimental ISL static fingerspelling model (public/models/isl-static-v1/, 25 static letters, very limited). Landmarks only.',
    signerCountNote: '4 participants (per-image signer IDs unpublished; not signer-held-out)',
    attributionText:
      'Hambir, S., Khandagale, A., Santosh, J., Gaikwad, V., Patil, R. R., Mishra, V., Kaur, G., Bobhate, G. Y., Bassir, D., & Tejani, G. "A Multimodal Indian Sign Language Dataset for English and Marathi Alphabet Signs and Numerical Digits with Pose and Skin Segmentation Representations," Mendeley Data, V3, DOI: 10.17632/2tj6c7pzfk.3. Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Changes made: extracted wrist-centered, palm-scaled MediaPipe hand landmarks for experimental static alphabet classification.',
  },
  {
    id: 'soumyakushwaha-isl',
    name: 'Indian Sign Language Dataset (Soumya Kushwaha)',
    language: 'ISL',
    authors: 'Soumya Kushwaha',
    sourceUrl: 'https://www.kaggle.com/datasets/soumyakushwaha/indian-sign-language-dataset',
    sourceLabel: 'kaggle.com/datasets/soumyakushwaha/indian-sign-language-dataset',
    license: 'CC0-1.0 (Public Domain)',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    usedFor:
      'Cross-dataset check only on isl-static-v1 (never used for training); revealed severe cross-dataset failure (16.2%) due to 1-hand vs 2-hand regional differences.',
    signerCountNote: 'Signer count undocumented (not signer-held-out)',
    attributionText:
      'Soumya Kushwaha, "Indian Sign Language Dataset" (Kaggle, CC0-1.0 Public Domain).',
  },
  {
    id: 'rkmveri-isl-portal',
    name: 'Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI, Coimbatore) — Indian Sign Language Dictionary Portal',
    language: 'ISL',
    authors:
      'Faculty of Disability Management and Special Education (FDMSE), Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI), Coimbatore',
    sourceUrl: 'https://indiansignlanguage.org/',
    sourceLabel: 'indiansignlanguage.org',
    license: 'Permission & licensing to be requested (vocabulary names only; no media included)',
    licenseUrl: 'https://indiansignlanguage.org/',
    usedFor:
      'Vocabulary reference only (English word names only, no media used) for the unreviewed starter ISL vocabulary list in src/config/islVocabulary.json. Vocabulary drawn from the Ramakrishna Mission ISL dictionary portal, not yet reviewed by an ISL signer.',
    signerCountNote: 'Vocabulary index reference only (not a training dataset; no videos, images, or sign descriptions used)',
    attributionText:
      'Ramakrishna Mission Vivekananda Educational and Research Institute (RKMVERI, Coimbatore), Indian Sign Language Dictionary Portal (https://indiansignlanguage.org/). Referenced for English vocabulary word names only; no media or descriptions copied.',
    licenseNote:
      'Permission and licensing are to be requested from RKMVERI (indiansignlanguage.org). No images, videos, or sign descriptions from the portal are included in SignSpeak. This portal is an institutional vocabulary reference and is NOT the government ISLRTC dictionary.',
  },
];

export interface FontCreditEntry {
  id: string;
  name: string;
  authors: string;
  license: string;
  licenseUrl: string;
  sourceUrl: string;
  usedFor: string;
}

export const FONT_CREDITS: ReadonlyArray<FontCreditEntry> = [
  {
    id: 'plus-jakarta-sans',
    name: 'Plus Jakarta Sans',
    authors: 'Tokotype Foundry',
    license: 'SIL Open Font License 1.1 (OFL-1.1)',
    licenseUrl: 'https://openfontlicense.org/',
    sourceUrl: 'https://github.com/tokotype/PlusJakartaSans',
    usedFor: 'Self-hosted primary UI typography (public/fonts/plus-jakarta-sans-*.woff2).',
  },
  {
    id: 'jetbrains-mono',
    name: 'JetBrains Mono',
    authors: 'JetBrains s.r.o.',
    license: 'SIL Open Font License 1.1 (OFL-1.1)',
    licenseUrl: 'https://openfontlicense.org/',
    sourceUrl: 'https://github.com/JetBrains/JetBrainsMono',
    usedFor: 'Self-hosted monospace metrics, letter badges, and debug readouts (public/fonts/jetbrains-mono-*.woff2).',
  },
];

export interface LibraryCreditEntry {
  id: string;
  name: string;
  license: string;
  licenseUrl: string;
  usedFor: string;
}

export const LIBRARY_CREDITS: ReadonlyArray<LibraryCreditEntry> = [
  {
    id: 'mediapipe-tasks-vision',
    name: 'MediaPipe Tasks Vision (@mediapipe/tasks-vision)',
    license: 'Apache-2.0',
    licenseUrl: 'https://www.apache.org/licenses/LICENSE-2.0',
    usedFor: 'Self-hosted on-device 21-point hand landmark tracking (WASM + hand_landmarker.task).',
  },
  {
    id: 'tensorflow-js',
    name: 'TensorFlow.js (@tensorflow/tfjs)',
    license: 'Apache-2.0',
    licenseUrl: 'https://www.apache.org/licenses/LICENSE-2.0',
    usedFor: 'On-device sign classification, personal calibration, and Teach-tab training.',
  },
  {
    id: 'react',
    name: 'React & React DOM',
    license: 'MIT',
    licenseUrl: 'https://opensource.org/licenses/MIT',
    usedFor: 'Application user interface.',
  },
  {
    id: 'lucide-react',
    name: 'Lucide Icons (lucide-react)',
    license: 'ISC',
    licenseUrl: 'https://opensource.org/licenses/ISC',
    usedFor: 'User interface icons.',
  },
  {
    id: 'tailwindcss',
    name: 'Tailwind CSS',
    license: 'MIT',
    licenseUrl: 'https://opensource.org/licenses/MIT',
    usedFor: 'Design tokens and responsive styling.',
  },
  {
    id: 'vite-pwa',
    name: 'Vite, vite-plugin-pwa & Workbox',
    license: 'MIT',
    licenseUrl: 'https://opensource.org/licenses/MIT',
    usedFor: 'Static build tooling and offline service-worker precaching.',
  },
];

