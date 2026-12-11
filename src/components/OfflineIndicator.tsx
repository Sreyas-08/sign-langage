import React from 'react';
import { AlertTriangle, CheckCircle2, RefreshCw, WifiOff, X } from 'lucide-react';
import { useOnlineStatus } from '../hooks/usePWAInstall';
import {
  dismissPwaOfflineReady,
  dismissPwaRegisterError,
  triggerPwaUpdate,
  usePwaStatus,
} from '../utils/pwaStatus';

export const OfflineIndicator: React.FC = () => {
  const isOnline = useOnlineStatus();
  const { offlineReady, needRefresh, registerError } = usePwaStatus();

  if (isOnline && !offlineReady && !needRefresh && !registerError) {
    return null;
  }

  return (
    <div className="fixed bottom-20 md:bottom-5 left-4 right-4 sm:right-auto z-40 flex flex-col items-start gap-2 max-w-md">
      {!isOnline && (
        <div
          role="status"
          aria-live="polite"
          data-testid="offline-mode-banner"
          className="flex items-center gap-2.5 rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3.5 py-2 text-xs font-semibold text-ss-warning-text shadow-md"
        >
          <WifiOff className="w-4 h-4 text-ss-warning shrink-0" aria-hidden="true" />
          <span>Offline mode — running locally from cache</span>
        </div>
      )}

      {needRefresh && (
        <div
          role="status"
          aria-live="polite"
          data-testid="pwa-update-prompt"
          className="flex flex-wrap items-center gap-2.5 rounded-xl border border-ss-accent-border bg-ss-raised px-3.5 py-2.5 text-xs font-semibold text-ss-ink shadow-md"
        >
          <RefreshCw className="w-4 h-4 text-ss-accent-text shrink-0" aria-hidden="true" />
          <span>A new version is available, reload to update</span>
          <button
            type="button"
            data-testid="pwa-reload-update-btn"
            onClick={() => void triggerPwaUpdate()}
            className="min-h-[36px] px-3 rounded-lg bg-ss-accent hover:bg-ss-accent-hover text-ss-on-accent text-xs font-bold transition-colors"
          >
            Reload
          </button>
        </div>
      )}

      {offlineReady && !needRefresh && (
        <div
          role="status"
          aria-live="polite"
          data-testid="pwa-offline-ready-notice"
          className="flex items-center gap-2.5 rounded-xl border border-ss-success-border bg-ss-success-bg px-3.5 py-2 text-xs font-semibold text-ss-success-text shadow-md"
        >
          <CheckCircle2 className="w-4 h-4 text-ss-success shrink-0" aria-hidden="true" />
          <span>Ready to work offline</span>
          <button
            type="button"
            aria-label="Dismiss offline ready message"
            onClick={dismissPwaOfflineReady}
            className="min-w-[32px] min-h-[32px] inline-flex items-center justify-center rounded-lg hover:bg-ss-hover text-ss-success-text"
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {registerError && (
        <div
          role="alert"
          data-testid="pwa-register-error-notice"
          className="flex items-center gap-2.5 rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3.5 py-2 text-xs font-medium text-ss-warning-text shadow-md"
        >
          <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{registerError}</span>
          <button
            type="button"
            aria-label="Dismiss offline install error"
            onClick={dismissPwaRegisterError}
            className="min-w-[32px] min-h-[32px] inline-flex items-center justify-center rounded-lg hover:bg-ss-hover text-ss-warning-text shrink-0"
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  );
};
