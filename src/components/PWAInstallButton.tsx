import React, { useState } from 'react';
import { Download, Share, X } from 'lucide-react';
import { usePWAInstall } from '../hooks/usePWAInstall';

interface PWAInstallButtonProps {
  variant?: 'compact' | 'full';
}

export const PWAInstallButton: React.FC<PWAInstallButtonProps> = ({ variant = 'compact' }) => {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showGuide, setShowGuide] = useState(false);

  if (isInstalled) {
    return null;
  }

  if (isInstallable) {
    return (
      <button
        type="button"
        onClick={install}
        className={`inline-flex items-center justify-center gap-2 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed font-semibold text-ss-on-accent transition-colors min-h-[44px] whitespace-nowrap shrink-0 ${
          variant === 'full' ? 'w-full px-4 py-2.5 text-sm' : 'px-3.5 py-2 text-xs'
        }`}
      >
        <Download className="w-4 h-4 shrink-0" aria-hidden="true" />
        Install SignSpeak
      </button>
    );
  }

  // Always offer guided install button on iOS or inside full Settings view
  if (isIOS || variant === 'full') {
    return (
      <>
        <button
          type="button"
          onClick={() => setShowGuide(true)}
          className={`inline-flex items-center justify-center gap-2 rounded-xl border border-ss-control bg-ss-raised font-semibold text-ss-ink hover:bg-ss-hover transition-colors min-h-[44px] whitespace-nowrap shrink-0 ${
            variant === 'full' ? 'w-full px-4 py-2.5 text-sm' : 'px-3.5 py-2 text-xs'
          }`}
        >
          <Download className="w-4 h-4 shrink-0 text-ss-accent-text" aria-hidden="true" />
          {isIOS ? 'Install on iOS' : 'Install Offline App'}
        </button>

        {showGuide && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--ss-backdrop)] p-4 backdrop-blur-sm"
            role="dialog"
            aria-modal="true"
            aria-labelledby="pwa-install-guide-title"
          >
            <div
              data-surface="card"
              className="w-full max-w-sm rounded-2xl border border-ss-border bg-ss-raised p-6 shadow-[var(--ss-shadow-modal)]"
            >
              <div className="flex items-start justify-between gap-4">
                <h3
                  id="pwa-install-guide-title"
                  className="text-lg font-bold text-ss-ink"
                >
                  Install SignSpeak for Offline Use
                </h3>
                <button
                  type="button"
                  onClick={() => setShowGuide(false)}
                  aria-label="Close install instructions"
                  className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-ss-ink-muted hover:text-ss-ink hover:bg-ss-hover"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
              {isIOS ? (
                <ol className="mt-4 space-y-2.5 text-sm text-ss-ink-secondary list-decimal pl-5">
                  <li>
                    Tap the <span className="inline-flex items-center gap-1 font-semibold text-ss-ink"><Share className="w-3.5 h-3.5" /> Share</span> button in Safari.
                  </li>
                  <li>
                    Scroll down and select <strong className="text-ss-ink">Add to Home Screen</strong>.
                  </li>
                  <li>
                    Launch SignSpeak from your home screen anytime, even without internet.
                  </li>
                </ol>
              ) : (
                <p className="mt-4 text-sm leading-relaxed text-ss-ink-secondary">
                  Open your browser menu and choose <strong className="text-ss-ink">Install app</strong> or <strong className="text-ss-ink">Add to Home screen</strong>. Once cached, SignSpeak works completely offline on-device.
                </p>
              )}
              <button
                type="button"
                onClick={() => setShowGuide(false)}
                className="mt-5 w-full min-h-[44px] rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed text-ss-on-accent font-semibold text-sm transition-colors"
              >
                Got it
              </button>
            </div>
          </div>
        )}
      </>
    );
  }

  return null;
};
