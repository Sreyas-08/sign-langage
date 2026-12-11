import React, { useEffect, useRef } from 'react';
import { Database, ShieldCheck, VideoOff, X } from 'lucide-react';

interface PrivacyModalProps {
  onClose: () => void;
  onOpenManageData?: () => void;
}

export const PrivacyModal: React.FC<PrivacyModalProps> = ({
  onClose,
  onOpenManageData,
}) => {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    closeBtnRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 bg-[var(--ss-backdrop)] backdrop-blur-sm flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="privacy-modal-title"
      data-testid="privacy-modal"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="bg-ss-raised border border-ss-border rounded-2xl max-w-xl w-full max-h-[88vh] flex flex-col shadow-[var(--ss-shadow-modal)] overflow-hidden text-ss-ink">
        <div className="flex items-center justify-between px-5 py-4 border-b border-ss-border bg-ss-subtle">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-ss-accent-text" aria-hidden="true" />
            <h2 id="privacy-modal-title" className="text-lg font-bold">
              Privacy &amp; On-Device Data
            </h2>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close privacy notice"
            className="min-w-[44px] min-h-[44px] inline-flex items-center justify-center rounded-xl text-ss-ink-muted hover:text-ss-ink hover:bg-ss-hover transition-colors"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto space-y-4 text-sm leading-relaxed">
          <div className="rounded-xl border border-ss-accent-border bg-ss-accent-subtle p-4 space-y-1.5">
            <div className="font-bold text-ss-accent-text flex items-center gap-2">
              <VideoOff className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Your camera video never leaves this device</span>
            </div>
            <p className="text-xs text-ss-ink-secondary">
              Hand tracking (MediaPipe), sign classification (TensorFlow.js), speech playback,
              and optional personal training all run inside your browser. SignSpeak has no backend
              server, no analytics, no ad trackers, and makes zero network requests to third-party
              services.
            </p>
          </div>

          <section className="space-y-2">
            <h3 className="text-sm font-bold text-ss-ink">What is NEVER stored or sent</h3>
            <ul className="list-disc pl-5 space-y-1 text-xs text-ss-ink-secondary">
              <li>
                <strong>No video or photos:</strong> Live camera frames are processed in temporary
                memory (RAM) and discarded immediately. No video frames or snapshots are saved to
                disk or uploaded.
              </li>
              <li>
                <strong>No microphone audio:</strong> SignSpeak does not request microphone access
                and never records audio.
              </li>
              <li>
                <strong>No accounts or cloud sync:</strong> Nothing you type, sign, or export is
                sent anywhere unless you manually save a JSON/CSV file and share it yourself.
              </li>
            </ul>
          </section>

          <section className="space-y-2">
            <h3 className="text-sm font-bold text-ss-ink flex items-center gap-1.5">
              <Database className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
              <span>What is stored locally on this device (browser storage)</span>
            </h3>
            <ul className="list-disc pl-5 space-y-1 text-xs text-ss-ink-secondary">
              <li>
                <strong>Settings:</strong> Language (ASL/ISL), theme, reading speed, voice choice,
                and display preferences in browser <code className="font-mono">localStorage</code>.
              </li>
              <li>
                <strong>Teach samples (optional):</strong> If you record examples in the Teach tab,
                only normalized 3D hand-point numbers (never video or images) are stored in browser{' '}
                <code className="font-mono">IndexedDB</code>.
              </li>
              <li>
                <strong>Personal calibration &amp; trained models (optional):</strong> If you run
                personal calibration or train a Teach model, the small model weights and landmark
                samples are stored locally in <code className="font-mono">IndexedDB</code>.
              </li>
              <li>
                <strong>Self-Test &amp; A/B comparison runs (optional):</strong> Numeric scores,
                timings, and letter labels are stored locally in{' '}
                <code className="font-mono">IndexedDB</code>.
              </li>
              <li>
                <strong>Anonymous local signer ID:</strong> A random ID generated on your device
                used only to label exported landmark files.
              </li>
            </ul>
          </section>

          <p className="text-xs text-ss-ink-muted">
            You can inspect sizes, export any category, or delete everything stored on this device
            at any time in <strong>Settings &rarr; Your data on this device</strong>.
          </p>
        </div>

        <div className="px-5 py-3.5 border-t border-ss-border bg-ss-subtle flex flex-wrap items-center justify-end gap-2.5">
          {onOpenManageData && (
            <button
              type="button"
              data-testid="privacy-manage-data-btn"
              onClick={() => {
                onClose();
                onOpenManageData();
              }}
              className="min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-surface hover:bg-ss-hover text-xs font-semibold text-ss-ink transition-colors"
            >
              Manage my device data
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="min-h-[44px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover text-ss-on-accent text-xs font-semibold transition-colors"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
};
