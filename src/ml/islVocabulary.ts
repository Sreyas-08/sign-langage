import rawIslVocabulary from '../config/islVocabulary.json';

export type IslReviewStatus = 'unreviewed' | 'reviewed';

export interface IslVocabularyEntry {
  id: string;
  english: string;
  category: string;
  source: string;
  hasModelSupport: boolean;
  reviewStatus: IslReviewStatus;
  reviewedBy: string | null;
  reviewedDate: string | null;
  notes: string;
  flaggedIncorrect?: boolean;
  hidden?: boolean;
}

export interface IslVocabularyConfig {
  schemaVersion: 'signspeak-isl-vocabulary-v1';
  vocabularyNote: string;
  entries: IslVocabularyEntry[];
}

export interface IslVocabularyValidationResult {
  valid: boolean;
  errors: string[];
}

export interface IslVocabularyStatusCounts {
  total: number;
  reviewed: number;
  unreviewed: number;
  flaggedIncorrect: number;
  hidden: number;
  withModelSupport: number;
  withoutModelSupport: number;
}

export const ISL_NO_RECOGNITION_LABEL = 'No recognition yet, not reviewed.';
export const ISL_UNREVIEWED_TAG = 'unreviewed';
export const ISL_UNREVIEWED_GUIDANCE_BANNER = 'Not reviewed by an ISL signer. May be incorrect.';

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function isNonEmptyString(v: unknown): v is string {
  return typeof v === 'string' && v.trim().length > 0;
}

/**
 * Validates an ISL vocabulary config object against the strict SignSpeak schema.
 * Rejects any entry marked `reviewStatus: "reviewed"` without a non-empty `reviewedBy`
 * and valid YYYY-MM-DD `reviewedDate`.
 */
export function validateIslVocabularyConfig(
  raw: unknown,
  bundledModelLabels?: ReadonlyArray<string>,
): IslVocabularyValidationResult {
  const errors: string[] = [];

  if (!raw || typeof raw !== 'object') {
    return { valid: false, errors: ['ISL vocabulary config must be a JSON object.'] };
  }

  const obj = raw as Record<string, unknown>;
  if (obj.schemaVersion !== 'signspeak-isl-vocabulary-v1') {
    errors.push(`Invalid schemaVersion: expected "signspeak-isl-vocabulary-v1", got ${String(obj.schemaVersion)}.`);
  }
  if (!isNonEmptyString(obj.vocabularyNote)) {
    errors.push('vocabularyNote must be a non-empty string.');
  }
  if (!Array.isArray(obj.entries) || obj.entries.length === 0) {
    errors.push('entries must be a non-empty array.');
    return { valid: false, errors };
  }

  const seenIds = new Set<string>();
  const seenEnglish = new Set<string>();
  const modelLabelSet = bundledModelLabels
    ? new Set(bundledModelLabels.map((l) => l.trim().toLowerCase()))
    : null;
  const supportedEntriesLower = new Set<string>();

  obj.entries.forEach((item, idx) => {
    const prefix = `entries[${idx}]`;
    if (!item || typeof item !== 'object') {
      errors.push(`${prefix} must be an object.`);
      return;
    }
    const e = item as Record<string, unknown>;

    if (!isNonEmptyString(e.id)) {
      errors.push(`${prefix}.id must be a non-empty string.`);
    } else if (seenIds.has(e.id)) {
      errors.push(`${prefix}.id "${e.id}" is duplicated.`);
    } else {
      seenIds.add(e.id);
    }

    if (!isNonEmptyString(e.english)) {
      errors.push(`${prefix}.english must be a non-empty string.`);
    } else {
      const key = e.english.trim().toLowerCase();
      if (seenEnglish.has(key)) {
        errors.push(`${prefix}.english "${e.english}" is duplicated (case-insensitive).`);
      } else {
        seenEnglish.add(key);
      }
      if (e.hasModelSupport === true) {
        supportedEntriesLower.add(key);
      }
    }

    if (!isNonEmptyString(e.category)) {
      errors.push(`${prefix}.category must be a non-empty string.`);
    }
    if (!isNonEmptyString(e.source)) {
      errors.push(`${prefix}.source must be a non-empty string.`);
    }
    if (typeof e.hasModelSupport !== 'boolean') {
      errors.push(`${prefix}.hasModelSupport must be a boolean.`);
    }
    if (e.reviewStatus !== 'unreviewed' && e.reviewStatus !== 'reviewed') {
      errors.push(`${prefix}.reviewStatus must be "unreviewed" or "reviewed".`);
    }
    if (e.reviewedBy !== null && typeof e.reviewedBy !== 'string') {
      errors.push(`${prefix}.reviewedBy must be a string or null.`);
    }
    if (e.reviewedDate !== null && typeof e.reviewedDate !== 'string') {
      errors.push(`${prefix}.reviewedDate must be a string or null.`);
    }
    if (typeof e.notes !== 'string') {
      errors.push(`${prefix}.notes must be a string.`);
    }
    if (e.flaggedIncorrect !== undefined && typeof e.flaggedIncorrect !== 'boolean') {
      errors.push(`${prefix}.flaggedIncorrect must be a boolean when present.`);
    }
    if (e.hidden !== undefined && typeof e.hidden !== 'boolean') {
      errors.push(`${prefix}.hidden must be a boolean when present.`);
    }

    // Strict provenance rule: reviewed entries MUST have reviewer name and valid ISO date
    if (e.reviewStatus === 'reviewed') {
      if (!isNonEmptyString(e.reviewedBy)) {
        errors.push(
          `${prefix} ("${String(e.english)}") has reviewStatus "reviewed" without a reviewedBy signer name.`,
        );
      }
      if (!isNonEmptyString(e.reviewedDate) || !ISO_DATE_RE.test(e.reviewedDate.trim())) {
        errors.push(
          `${prefix} ("${String(e.english)}") has reviewStatus "reviewed" without a valid YYYY-MM-DD reviewedDate.`,
        );
      }
      if (e.flaggedIncorrect === true) {
        errors.push(
          `${prefix} ("${String(e.english)}") cannot be both reviewStatus "reviewed" and flaggedIncorrect.`,
        );
      }
    }

    if (modelLabelSet && e.hasModelSupport === true && isNonEmptyString(e.english)) {
      if (!modelLabelSet.has(e.english.trim().toLowerCase())) {
        errors.push(
          `${prefix} ("${e.english}") sets hasModelSupport: true, but is not in bundled isl-dynamic-v1 model labels.`,
        );
      }
    }
  });

  if (modelLabelSet) {
    for (const modelLabel of bundledModelLabels ?? []) {
      if (!supportedEntriesLower.has(modelLabel.trim().toLowerCase())) {
        errors.push(
          `Bundled isl-dynamic-v1 label "${modelLabel}" is missing or has hasModelSupport: false in islVocabulary.json.`,
        );
      }
    }
  }

  return { valid: errors.length === 0, errors };
}

export const ISL_VOCABULARY_CONFIG: IslVocabularyConfig =
  rawIslVocabulary as IslVocabularyConfig;

export const ISL_VOCABULARY_ENTRIES: ReadonlyArray<IslVocabularyEntry> =
  ISL_VOCABULARY_CONFIG.entries;

export function normalizeIslWordKey(label: string | null | undefined): string {
  return (label ?? '').trim().toLowerCase();
}

export function findIslVocabularyEntry(
  label: string | null | undefined,
  entries: ReadonlyArray<IslVocabularyEntry> = ISL_VOCABULARY_ENTRIES,
): IslVocabularyEntry | undefined {
  const key = normalizeIslWordKey(label);
  if (!key) return undefined;
  return entries.find((e) => normalizeIslWordKey(e.english) === key || e.id === key);
}

/**
 * Returns true ONLY when an ISL entry has been explicitly confirmed by a signer
 * with a non-empty reviewer name and valid ISO date, and is not flagged incorrect or hidden.
 */
export function isIslWordReviewed(
  label: string | null | undefined,
  entries: ReadonlyArray<IslVocabularyEntry> = ISL_VOCABULARY_ENTRIES,
): boolean {
  const entry = findIslVocabularyEntry(label, entries);
  if (!entry) return false;
  if (entry.flaggedIncorrect || entry.hidden) return false;
  return (
    entry.reviewStatus === 'reviewed' &&
    isNonEmptyString(entry.reviewedBy) &&
    isNonEmptyString(entry.reviewedDate) &&
    ISO_DATE_RE.test(entry.reviewedDate.trim())
  );
}

/**
 * Any recognized ISL output whose entry is not confirmed "reviewed" (including unreviewed
 * INCLUDE-50 words and unreviewed static letters) MUST carry the small "unreviewed" tag.
 */
export function isIslOutputUnreviewed(
  label: string | null | undefined,
  entries: ReadonlyArray<IslVocabularyEntry> = ISL_VOCABULARY_ENTRIES,
): boolean {
  if (!label || !label.trim()) return false;
  return !isIslWordReviewed(label, entries);
}

/**
 * Determines whether walkthrough/guidance content may be displayed for an ISL sign label:
 * - Flagged incorrect / hidden entries are NEVER shown.
 * - Signer-reviewed entries (with reviewer name & date) are shown by default.
 * - Unreviewed entries are hidden unless `showUnreviewedIslGuidance` is explicitly enabled.
 */
export function canShowIslGuidanceForLabel(
  label: string,
  showUnreviewedIslGuidance: boolean,
  entries: ReadonlyArray<IslVocabularyEntry> = ISL_VOCABULARY_ENTRIES,
): boolean {
  const entry = findIslVocabularyEntry(label, entries);
  if (entry && (entry.flaggedIncorrect || entry.hidden)) {
    return false;
  }
  if (isIslWordReviewed(label, entries)) {
    return true;
  }
  return showUnreviewedIslGuidance;
}

/**
 * Returns vocabulary entries visible in the ISL vocabulary list (excludes entries flagged
 * incorrect / hidden by a signer).
 */
export function getVisibleIslVocabularyEntries(
  entries: ReadonlyArray<IslVocabularyEntry> = ISL_VOCABULARY_ENTRIES,
): IslVocabularyEntry[] {
  return entries.filter((e) => !e.flaggedIncorrect && !e.hidden);
}

export function getIslVocabularyStatusCounts(
  entries: ReadonlyArray<IslVocabularyEntry> = ISL_VOCABULARY_ENTRIES,
): IslVocabularyStatusCounts {
  let reviewed = 0;
  let unreviewed = 0;
  let flaggedIncorrect = 0;
  let hidden = 0;
  let withModelSupport = 0;
  let withoutModelSupport = 0;

  for (const e of entries) {
    if (e.flaggedIncorrect) flaggedIncorrect += 1;
    if (e.hidden) hidden += 1;
    if (e.reviewStatus === 'reviewed') reviewed += 1;
    else unreviewed += 1;
    if (e.hasModelSupport) withModelSupport += 1;
    else withoutModelSupport += 1;
  }

  return {
    total: entries.length,
    reviewed,
    unreviewed,
    flaggedIncorrect,
    hidden,
    withModelSupport,
    withoutModelSupport,
  };
}
