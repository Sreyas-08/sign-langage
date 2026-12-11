import rawPresets from '../config/readingSpeedPresets.json';
import type { AppSettings, ReadingSpeedPresetId } from './types';

export type NamedReadingSpeedPresetId = 'fast' | 'balanced' | 'careful';

export interface ReadingSpeedPresetConfig {
  id: NamedReadingSpeedPresetId;
  label: string;
  shortHint: string;
  description: string;
  holdDurationMs: number;
  stabilityFrames: number;
  averagedConfidenceThreshold: number;
  topOneAgreementFraction: number;
  holdVelocityThreshold: number;
  velocitySpikeToleranceMs: number;
  velocitySpikeMinFrames: number;
  velocityMedianWindowSize: number;
  confusableHoldMultiplier: number;
  confusableMarginThreshold: number;
}

export interface ReadingSpeedConfigFile {
  defaultPreset: NamedReadingSpeedPresetId;
  presets: Record<NamedReadingSpeedPresetId, ReadingSpeedPresetConfig>;
}

export const READING_SPEED_PRESET_ORDER: readonly NamedReadingSpeedPresetId[] = [
  'fast',
  'balanced',
  'careful',
];

export const READING_SPEED_CONFIG: ReadingSpeedConfigFile = rawPresets as ReadingSpeedConfigFile;

export const DEFAULT_READING_SPEED_PRESET: NamedReadingSpeedPresetId =
  READING_SPEED_CONFIG.defaultPreset;

export function getReadingSpeedPreset(
  presetId: NamedReadingSpeedPresetId,
): ReadingSpeedPresetConfig {
  return (
    READING_SPEED_CONFIG.presets[presetId] ??
    READING_SPEED_CONFIG.presets[DEFAULT_READING_SPEED_PRESET]
  );
}

export function applyReadingSpeedPreset(
  settings: AppSettings,
  presetId: NamedReadingSpeedPresetId,
): AppSettings {
  const preset = getReadingSpeedPreset(presetId);
  return {
    ...settings,
    readingSpeedPreset: preset.id,
    holdDurationMs: preset.holdDurationMs,
    stabilityFrames: preset.stabilityFrames,
    confidenceThreshold: preset.averagedConfidenceThreshold,
    topOneAgreementFraction: preset.topOneAgreementFraction,
    holdVelocityThreshold: preset.holdVelocityThreshold,
    velocitySpikeToleranceMs: preset.velocitySpikeToleranceMs,
    velocitySpikeMinFrames: preset.velocitySpikeMinFrames,
    velocityMedianWindowSize: preset.velocityMedianWindowSize,
    confusableHoldMultiplier: preset.confusableHoldMultiplier,
    confusableMarginThreshold: preset.confusableMarginThreshold,
  };
}

function approxEq(a: number, b: number, eps = 0.005): boolean {
  return Math.abs(a - b) <= eps;
}

export function detectReadingSpeedPreset(
  settings: Pick<
    AppSettings,
    | 'holdDurationMs'
    | 'stabilityFrames'
    | 'confidenceThreshold'
    | 'topOneAgreementFraction'
    | 'holdVelocityThreshold'
    | 'confusableHoldMultiplier'
    | 'confusableMarginThreshold'
  > &
    Partial<Pick<AppSettings, 'velocitySpikeToleranceMs'>>,
): ReadingSpeedPresetId {
  for (const id of READING_SPEED_PRESET_ORDER) {
    const p = READING_SPEED_CONFIG.presets[id];
    const toleranceMatches =
      settings.velocitySpikeToleranceMs === undefined ||
      settings.velocitySpikeToleranceMs === p.velocitySpikeToleranceMs;
    if (
      settings.holdDurationMs === p.holdDurationMs &&
      settings.stabilityFrames === p.stabilityFrames &&
      approxEq(settings.confidenceThreshold, p.averagedConfidenceThreshold) &&
      approxEq(settings.topOneAgreementFraction, p.topOneAgreementFraction) &&
      approxEq(settings.holdVelocityThreshold, p.holdVelocityThreshold) &&
      toleranceMatches &&
      approxEq(settings.confusableHoldMultiplier, p.confusableHoldMultiplier) &&
      approxEq(settings.confusableMarginThreshold, p.confusableMarginThreshold)
    ) {
      return id;
    }
  }
  return 'custom';
}
