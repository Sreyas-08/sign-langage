import rawSpellCorrectionConfig from '../config/spellCorrection.json';

export type WordListLang = 'en';

export interface SpellCorrectionPair {
  letters: readonly [string, string];
  note: string;
}

export interface SpellCorrectionConfig {
  defaultSubstitutionCost: number;
  confusableSubstitutionCost: number;
  transpositionCost: number;
  pairs: readonly SpellCorrectionPair[];
}

export interface WordSuggestion {
  word: string;
  kind: 'prefix' | 'correction';
  score: number;
}

const SPELL_CORRECTION_CONFIG: SpellCorrectionConfig = {
  defaultSubstitutionCost: rawSpellCorrectionConfig.defaultSubstitutionCost,
  confusableSubstitutionCost: rawSpellCorrectionConfig.confusableSubstitutionCost,
  transpositionCost: rawSpellCorrectionConfig.transpositionCost,
  pairs: rawSpellCorrectionConfig.pairs.map((p) => ({
    letters: [p.letters[0].toUpperCase(), p.letters[1].toUpperCase()] as const,
    note: p.note,
  })),
};

const CONFUSABLE_PAIR_KEYS = new Set<string>();
for (const entry of SPELL_CORRECTION_CONFIG.pairs) {
  const [a, b] = entry.letters;
  CONFUSABLE_PAIR_KEYS.add(`${a}:${b}`);
  CONFUSABLE_PAIR_KEYS.add(`${b}:${a}`);
}

export function getSpellCorrectionConfig(): SpellCorrectionConfig {
  return SPELL_CORRECTION_CONFIG;
}

export function isConfiguredConfusionPair(a: string, b: string): boolean {
  const ua = a.trim().toUpperCase();
  const ub = b.trim().toUpperCase();
  if (!ua || !ub || ua === ub) return false;
  return CONFUSABLE_PAIR_KEYS.has(`${ua}:${ub}`);
}

const dictionaryCache = new Map<string, readonly string[]>();

/**
 * Lazy-loads the offline word list for a language code (default 'en').
 * Structured so additional languages (e.g. 'es', 'hi', 'fr') can be added
 * by dropping a new module under src/data/words/<lang>.ts and registering a loader.
 */
export async function loadWordList(lang: string = 'en'): Promise<readonly string[]> {
  const normalized = (lang.split('-')[0] || 'en').toLowerCase();
  const cached = dictionaryCache.get(normalized);
  if (cached) return cached;

  let words: readonly string[];
  switch (normalized) {
    case 'en':
    default: {
      const mod = await import('../data/words/en');
      words = mod.EN_WORDS;
      break;
    }
  }

  // Deduplicate while preserving frequency ordering
  const seen = new Set<string>();
  const unique: string[] = [];
  for (const w of words) {
    const up = w.toUpperCase();
    if (!seen.has(up)) {
      seen.add(up);
      unique.push(up);
    }
  }

  dictionaryCache.set(normalized, unique);
  return unique;
}

function substitutionCost(a: string, b: string): number {
  if (a === b) return 0;
  if (CONFUSABLE_PAIR_KEYS.has(`${a}:${b}`)) {
    return SPELL_CORRECTION_CONFIG.confusableSubstitutionCost;
  }
  return SPELL_CORRECTION_CONFIG.defaultSubstitutionCost;
}

/**
 * Weighted Damerau-Levenshtein edit distance accounting for:
 *  - Configured ASL confusion pairs from src/config/spellCorrection.json (default 0.55)
 *  - Adjacent letter transpositions (default 0.85)
 *  - Standard insertions/deletions/substitutions (default 1.0)
 */
export function weightedEditDistance(source: string, target: string): number {
  const a = source.toUpperCase();
  const b = target.toUpperCase();
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;

  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));

  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const subCost = substitutionCost(a[i - 1], b[j - 1]);
      let best = Math.min(
        dp[i - 1][j] + 1.0, // deletion
        dp[i][j - 1] + 1.0, // insertion
        dp[i - 1][j - 1] + subCost, // substitution
      );
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        best = Math.min(best, dp[i - 2][j - 2] + SPELL_CORRECTION_CONFIG.transpositionCost); // transposition
      }
      dp[i][j] = best;
    }
  }

  return dp[m][n];
}

/**
 * Generates ranked prefix autocomplete and spell-correction suggestions
 * for the currently spelled word buffer.
 *
 * Examples:
 *  - "TH"    -> ["THE", "THANK", "THANKS", "THIS"] (prefix)
 *  - "HELLP" -> ["HELLO", "HELP"] (edit-distance correction)
 *  - "THSNK" -> ["THANK", "THANKS"] (ASL A/S fist-confusion correction)
 */
export function getWordSuggestions(
  input: string,
  wordList: readonly string[],
  limit = 4,
): WordSuggestion[] {
  const clean = input.trim().toUpperCase().replace(/[^A-Z]/g, '');
  if (!clean || wordList.length === 0) return [];

  const results: WordSuggestion[] = [];
  const added = new Set<string>();

  // 1. Prefix matches (preserving frequency rank, favoring concise completions)
  const prefixMatches: Array<{ word: string; score: number }> = [];
  for (let i = 0; i < wordList.length; i++) {
    const w = wordList[i];
    if (w.startsWith(clean) && w !== clean) {
      const freqPenalty = i * 0.002;
      const lenPenalty = (w.length - clean.length) * 0.08;
      prefixMatches.push({ word: w, score: freqPenalty + lenPenalty });
    }
  }
  prefixMatches.sort((a, b) => a.score - b.score);

  for (const m of prefixMatches.slice(0, limit)) {
    results.push({ word: m.word, kind: 'prefix', score: m.score });
    added.add(m.word);
  }

  // 2. Edit-distance spell corrections (for >= 3 chars, or when fewer than `limit` prefix matches exist)
  if (clean.length >= 3 && results.length < limit) {
    const maxDist = clean.length <= 4 ? 1.55 : 2.1;
    const corrections: Array<{ word: string; score: number }> = [];

    for (let i = 0; i < wordList.length; i++) {
      const w = wordList[i];
      if (added.has(w) || w === clean) continue;
      if (Math.abs(w.length - clean.length) > 2) continue;

      const dist = weightedEditDistance(clean, w);
      if (dist <= maxDist) {
        // Prefer same first letter slightly and higher-frequency words
        const firstLetterBonus = w[0] === clean[0] ? -0.25 : 0;
        const score = dist + firstLetterBonus + i * 0.0015;
        corrections.push({ word: w, score });
      }
    }

    corrections.sort((a, b) => a.score - b.score);
    for (const c of corrections) {
      if (results.length >= limit) break;
      results.push({ word: c.word, kind: 'correction', score: c.score });
      added.add(c.word);
    }
  }

  return results.slice(0, limit);
}

export interface CandidateChipWithWordHint {
  label: string;
  confidence: number;
  /** Best matching known or custom-vocabulary word starting with (currentWord + label), if any */
  suggestedWord: string | null;
  /** True when the matched word comes from the user's custom Teach vocabulary */
  matchesCustomVocab: boolean;
  /** Combined confidence + vocabulary preference score used to rank chips */
  vocabAdjustedScore: number;
}

function normalizeCustomVocab(customVocabWords?: readonly string[]): string[] {
  if (!customVocabWords || customVocabWords.length === 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of customVocabWords) {
    const clean = raw.trim().toUpperCase().replace(/[^A-Z]/g, '');
    if (clean.length >= 2 && !seen.has(clean)) {
      seen.add(clean);
      out.push(clean);
    }
  }
  return out;
}

/**
 * Ranks live candidate chips (e.g. E, M, N) using both model probability AND whether
 * appending the candidate letter to `currentWord` completes or prefixes a known dictionary
 * or user custom-vocabulary word.
 */
export function rankCandidateChipsByVocabulary(
  currentWord: string,
  candidates: ReadonlyArray<{ label: string; confidence: number }>,
  wordList: readonly string[],
  customVocabWords: readonly string[] = [],
): CandidateChipWithWordHint[] {
  const prefix = currentWord.trim().toUpperCase().replace(/[^A-Z]/g, '');
  const customList = normalizeCustomVocab(customVocabWords);
  const customSet = new Set(customList);

  const scored: CandidateChipWithWordHint[] = candidates.map((cand) => {
    const letter = cand.label.trim().toUpperCase();
    if (!prefix || letter.length !== 1 || !/^[A-Z]$/.test(letter)) {
      return {
        label: cand.label,
        confidence: cand.confidence,
        suggestedWord: null,
        matchesCustomVocab: false,
        vocabAdjustedScore: cand.confidence,
      };
    }

    const nextPrefix = `${prefix}${letter}`;
    let bestWord: string | null = null;
    let bestBonus = 0;
    let matchedCustom = false;

    // 1. Prefer user's custom vocabulary first (exact match > prefix match)
    for (const cw of customList) {
      if (cw === nextPrefix) {
        bestWord = cw;
        bestBonus = 0.35;
        matchedCustom = true;
        break;
      }
      if (cw.startsWith(nextPrefix) && !bestWord) {
        bestWord = cw;
        bestBonus = 0.24;
        matchedCustom = true;
      }
    }

    // 2. Check known dictionary words if no exact custom-vocab match was found
    if (bestBonus < 0.35) {
      for (let i = 0; i < wordList.length; i++) {
        const w = wordList[i];
        if (w === nextPrefix) {
          const bonus = customSet.has(w) ? 0.35 : 0.28;
          if (bonus > bestBonus) {
            bestWord = w;
            bestBonus = bonus;
            matchedCustom = customSet.has(w);
          }
          break;
        }
        if (w.startsWith(nextPrefix) && !bestWord) {
          bestWord = w;
          bestBonus = 0.16;
          matchedCustom = customSet.has(w);
        }
      }
    }

    return {
      label: cand.label,
      confidence: cand.confidence,
      suggestedWord: bestWord,
      matchesCustomVocab: matchedCustom,
      vocabAdjustedScore: cand.confidence + bestBonus,
    };
  });

  return scored.sort((a, b) => b.vocabAdjustedScore - a.vocabAdjustedScore);
}

/**
 * Generates word autocomplete suggestions combining `currentWord` with active top candidate chips
 * (e.g., when choosing among E, M, and N) and both known dictionary + custom Teach vocabulary.
 */
export function getWordSuggestionsWithCandidates(
  currentWord: string,
  wordList: readonly string[],
  candidates: ReadonlyArray<{ label: string; confidence: number }> = [],
  customVocabWords: readonly string[] = [],
  limit = 4,
): WordSuggestion[] {
  const clean = currentWord.trim().toUpperCase().replace(/[^A-Z]/g, '');
  const customList = normalizeCustomVocab(customVocabWords);
  const mergedDict = customList.length > 0
    ? [...customList, ...wordList.filter((w) => !customList.includes(w))]
    : wordList;

  if (!clean) return [];

  const letterCandidates = candidates.filter((c) => /^[A-Za-z]$/.test(c.label.trim()));
  if (letterCandidates.length === 0) {
    return getWordSuggestions(clean, mergedDict, limit);
  }

  const customSet = new Set(customList);
  const scored = new Map<string, WordSuggestion>();

  // Score candidate-extended prefixes (currentWord + candidate letter)
  for (const cand of letterCandidates.slice(0, 3)) {
    const letter = cand.label.trim().toUpperCase();
    const ext = `${clean}${letter}`;
    const confPenalty = (1 - Math.max(0, Math.min(1, cand.confidence))) * 0.45;

    for (let i = 0; i < mergedDict.length; i++) {
      const w = mergedDict[i];
      if (!w.startsWith(ext)) continue;
      const isExact = w === ext;
      const customBonus = customSet.has(w) ? -0.35 : 0;
      const exactBonus = isExact ? -0.25 : 0;
      const freqPenalty = i * 0.0015;
      const lenPenalty = (w.length - ext.length) * 0.06;
      const score = confPenalty + freqPenalty + lenPenalty + exactBonus + customBonus;

      const prev = scored.get(w);
      if (!prev || score < prev.score) {
        scored.set(w, { word: w, kind: 'prefix', score });
      }
    }
  }

  const ranked = Array.from(scored.values()).sort((a, b) => a.score - b.score);
  const results = ranked.slice(0, limit);

  if (results.length < limit) {
    const added = new Set(results.map((r) => r.word));
    for (const fallback of getWordSuggestions(clean, mergedDict, limit)) {
      if (results.length >= limit) break;
      if (!added.has(fallback.word)) {
        results.push(fallback);
        added.add(fallback.word);
      }
    }
  }

  return results.slice(0, limit);
}
