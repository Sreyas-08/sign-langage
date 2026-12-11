import React from 'react';
import { AlertTriangle, BookOpen, ExternalLink, ShieldCheck, X } from 'lucide-react';
import { DATASET_CREDITS, FONT_CREDITS, LIBRARY_CREDITS } from '../data/credits';

interface CreditsModalProps {
  onClose: () => void;
}

export const CreditsModal: React.FC<CreditsModalProps> = ({ onClose }) => {
  const aslCredits = DATASET_CREDITS.filter((d) => d.language === 'ASL');
  const islCredits = DATASET_CREDITS.filter((d) => d.language === 'ISL');

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="credits-modal-title"
      data-testid="credits-modal"
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-[var(--ss-backdrop)] backdrop-blur-sm sm:p-4"
    >
      <div
        data-surface="card"
        className="w-full sm:max-w-3xl max-h-[90vh] overflow-y-auto rounded-t-3xl sm:rounded-2xl border border-ss-border bg-ss-raised shadow-[var(--ss-shadow-modal)]"
      >
        <div className="sticky top-0 z-10 flex items-center justify-between gap-4 px-6 py-4 border-b border-ss-border bg-ss-raised">
          <div className="flex items-center gap-2.5">
            <BookOpen className="w-5 h-5 text-ss-accent-text" aria-hidden="true" />
            <h2 id="credits-modal-title" className="text-lg font-bold text-ss-ink">
              Credits &amp; Data Sources
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close credits and data sources"
            className="min-h-[44px] min-w-[44px] flex items-center justify-center rounded-xl text-ss-ink-muted hover:text-ss-ink hover:bg-ss-hover"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 space-y-6 text-sm">
          <div className="rounded-xl bg-ss-subtle border border-ss-border p-4 flex items-start gap-3">
            <ShieldCheck className="w-5 h-5 text-ss-accent-text shrink-0 mt-0.5" aria-hidden="true" />
            <div className="text-xs leading-relaxed text-ss-ink-secondary space-y-1">
              <p>
                <strong className="text-ss-ink">Landmarks-only &amp; on-device:</strong>{' '}
                No raw dataset photos or videos are bundled in SignSpeak. Only numeric MediaPipe
                hand-landmark coordinates were extracted offline to train the compact TensorFlow.js
                models shipped with the app.
              </p>
              <p>
                CC-BY-4.0 datasets below are credited with their original authors, titles, DOIs,
                licenses, and a summary of modifications made.
              </p>
            </div>
          </div>

          {/* ASL Datasets */}
          <section className="space-y-3">
            <h3 className="text-sm font-bold text-ss-ink uppercase tracking-wide">
              American Sign Language (ASL) Datasets
            </h3>
            <div className="space-y-3">
              {aslCredits.map((entry) => (
                <article
                  key={entry.id}
                  data-testid={`credit-entry-${entry.id}`}
                  className="rounded-xl border border-ss-border bg-ss-surface p-4 space-y-2 text-xs"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <h4 className="text-sm font-bold text-ss-ink">
                      {entry.name}
                    </h4>
                    <a
                      href={entry.licenseUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
                    >
                      <span>{entry.license}</span>
                      <ExternalLink className="w-3 h-3" aria-hidden="true" />
                    </a>
                  </div>

                  <div className="text-ss-ink-secondary space-y-1 leading-relaxed">
                    <div>
                      <strong className="text-ss-ink">Authors:</strong>{' '}
                      {entry.authors}
                    </div>
                    <div>
                      <strong className="text-ss-ink">Source:</strong>{' '}
                      <a
                        href={entry.sourceUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-ss-accent-text hover:underline break-all"
                      >
                        {entry.sourceLabel}
                      </a>
                    </div>
                    <div>
                      <strong className="text-ss-ink">Used for:</strong>{' '}
                      {entry.usedFor}
                    </div>
                    <div>
                      <strong className="text-ss-ink">Signers:</strong>{' '}
                      {entry.signerCountNote}
                    </div>
                    <div className="pt-1 text-ss-ink-muted">
                      <strong className="text-ss-ink-secondary">Attribution:</strong>{' '}
                      {entry.attributionText}
                    </div>
                  </div>

                  {entry.licenseNote && (
                    <div className="rounded-lg border border-ss-warning-border bg-ss-warning-bg px-3 py-2 text-ss-warning-text flex items-start gap-2">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-ss-warning" aria-hidden="true" />
                      <span className="leading-relaxed">{entry.licenseNote}</span>
                    </div>
                  )}
                </article>
              ))}
            </div>
          </section>

          {/* ISL Datasets & Vocabulary References */}
          <section className="space-y-3 pt-2 border-t border-ss-border">
            <h3 className="text-sm font-bold text-ss-ink uppercase tracking-wide">
              Indian Sign Language (ISL) Datasets &amp; Vocabulary References
            </h3>
            <div className="space-y-3">
              {islCredits.map((entry) => (
                <article
                  key={entry.id}
                  data-testid={`credit-entry-${entry.id}`}
                  className="rounded-xl border border-ss-border bg-ss-surface p-4 space-y-2 text-xs"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <h4 className="text-sm font-bold text-ss-ink">
                      {entry.name}
                    </h4>
                    <a
                      href={entry.licenseUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
                    >
                      <span>{entry.license}</span>
                      <ExternalLink className="w-3 h-3" aria-hidden="true" />
                    </a>
                  </div>

                  <div className="text-ss-ink-secondary space-y-1 leading-relaxed">
                    <div>
                      <strong className="text-ss-ink">Authors:</strong>{' '}
                      {entry.authors}
                    </div>
                    <div>
                      <strong className="text-ss-ink">Source:</strong>{' '}
                      <a
                        href={entry.sourceUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-ss-accent-text hover:underline break-all"
                      >
                        {entry.sourceLabel}
                      </a>
                    </div>
                    <div>
                      <strong className="text-ss-ink">Used for:</strong>{' '}
                      {entry.usedFor}
                    </div>
                    <div>
                      <strong className="text-ss-ink">Signers:</strong>{' '}
                      {entry.signerCountNote}
                    </div>
                    <div className="pt-1 text-ss-ink-muted">
                      <strong className="text-ss-ink-secondary">Attribution:</strong>{' '}
                      {entry.attributionText}
                    </div>
                  </div>

                  {entry.licenseNote && (
                    <div className="rounded-lg border border-ss-warning-border bg-ss-warning-bg px-3 py-2 text-ss-warning-text flex items-start gap-2">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-ss-warning" aria-hidden="true" />
                      <span className="leading-relaxed">{entry.licenseNote}</span>
                    </div>
                  )}
                </article>
              ))}
            </div>
          </section>

          {/* Self-Hosted Fonts */}
          <section className="pt-2 border-t border-ss-border space-y-2.5">
            <h3 className="text-sm font-bold text-ss-ink uppercase tracking-wide">
              Self-Hosted Fonts
            </h3>
            <div className="space-y-2">
              {FONT_CREDITS.map((font) => (
                <article
                  key={font.id}
                  data-testid={`font-credit-${font.id}`}
                  className="rounded-xl border border-ss-border bg-ss-surface px-3.5 py-2.5 text-xs space-y-1"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-ss-ink">
                      {font.name} · <span className="font-normal text-ss-ink-muted">{font.authors}</span>
                    </span>
                    <a
                      href={font.licenseUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-ss-accent-text hover:underline"
                    >
                      <span>{font.license}</span>
                      <ExternalLink className="w-3 h-3" aria-hidden="true" />
                    </a>
                  </div>
                  <p className="text-ss-ink-secondary">{font.usedFor}</p>
                </article>
              ))}
            </div>
          </section>

          {/* Runtime Libraries */}
          <section className="pt-2 border-t border-ss-border space-y-2.5">
            <h3 className="text-sm font-bold text-ss-ink uppercase tracking-wide">
              On-Device Libraries &amp; Build Tools
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {LIBRARY_CREDITS.map((lib) => (
                <article
                  key={lib.id}
                  data-testid={`library-credit-${lib.id}`}
                  className="rounded-xl border border-ss-border bg-ss-surface px-3.5 py-2.5 text-xs space-y-1"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-ss-ink">{lib.name}</span>
                    <a
                      href={lib.licenseUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-ss-accent-text hover:underline whitespace-nowrap"
                    >
                      <span>{lib.license}</span>
                      <ExternalLink className="w-3 h-3" aria-hidden="true" />
                    </a>
                  </div>
                  <p className="text-ss-ink-secondary">{lib.usedFor}</p>
                </article>
              ))}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
