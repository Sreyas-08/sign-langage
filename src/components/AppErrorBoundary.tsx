import React from 'react';
import { AlertTriangle, RefreshCw, Trash2 } from 'lucide-react';
import { deleteAllLocalDeviceData } from '../utils/localDataStore';

interface AppErrorBoundaryProps {
  children: React.ReactNode;
  onClearLocalData?: () => Promise<void>;
  onReload?: () => void;
}

interface AppErrorBoundaryState {
  hasError: boolean;
  confirmClear: boolean;
  clearing: boolean;
  clearedNotice: boolean;
}

export function getInitialErrorBoundaryState(): AppErrorBoundaryState {
  return {
    hasError: false,
    confirmClear: false,
    clearing: false,
    clearedNotice: false,
  };
}

export class AppErrorBoundary extends React.Component<
  AppErrorBoundaryProps,
  AppErrorBoundaryState
> {
  constructor(props: AppErrorBoundaryProps) {
    super(props);
    this.state = getInitialErrorBoundaryState();
  }

  static getDerivedStateFromError(): Partial<AppErrorBoundaryState> {
    return { hasError: true };
  }

  componentDidCatch(): void {
    // Intentionally do not log or transmit anything off-device.
  }

  private handleReload = () => {
    if (this.props.onReload) {
      this.props.onReload();
      return;
    }
    if (typeof window !== 'undefined') {
      window.location.reload();
    }
  };

  private handleClearLocalData = async () => {
    this.setState({ clearing: true });
    try {
      if (this.props.onClearLocalData) {
        await this.props.onClearLocalData();
      } else {
        await deleteAllLocalDeviceData();
      }
      this.setState({ clearing: false, confirmClear: false, clearedNotice: true });
    } catch {
      this.setState({ clearing: false, confirmClear: false });
    }
  };

  render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div
        role="alert"
        data-testid="app-error-boundary"
        className="min-h-screen flex items-center justify-center bg-ss-bg text-ss-ink p-6"
      >
        <div className="w-full max-w-md rounded-2xl border border-ss-border bg-ss-raised p-6 space-y-4 shadow-[var(--ss-shadow-modal)]">
          <div className="flex items-start gap-3">
            <AlertTriangle
              className="w-6 h-6 text-ss-error-text shrink-0 mt-0.5"
              aria-hidden="true"
            />
            <div className="space-y-1">
              <h1 className="text-lg font-bold text-ss-ink">Something went wrong</h1>
              <p className="text-sm text-ss-ink-secondary leading-relaxed">
                SignSpeak hit an unexpected error in this browser tab. Nothing was sent off your
                device. Try reloading first, or clear local browser data if the problem keeps
                happening.
              </p>
            </div>
          </div>

          {this.state.clearedNotice && (
            <div
              role="status"
              className="rounded-xl border border-ss-accent-border bg-ss-accent-subtle px-3.5 py-2.5 text-xs font-medium text-ss-ink"
            >
              Local SignSpeak data on this device has been cleared. Tap Reload to start fresh.
            </div>
          )}

          <div className="flex flex-col gap-2.5 pt-1">
            <button
              type="button"
              data-testid="error-boundary-reload-btn"
              onClick={this.handleReload}
              className="w-full min-h-[44px] px-4 rounded-xl bg-ss-accent hover:bg-ss-accent-hover text-ss-on-accent text-sm font-semibold inline-flex items-center justify-center gap-2 transition-colors"
            >
              <RefreshCw className="w-4 h-4" aria-hidden="true" />
              <span>Reload SignSpeak</span>
            </button>

            {!this.state.confirmClear ? (
              <button
                type="button"
                data-testid="error-boundary-clear-btn"
                disabled={this.state.clearing}
                onClick={() => this.setState({ confirmClear: true })}
                className="w-full min-h-[44px] px-4 rounded-xl border border-ss-error-border bg-ss-error-bg text-ss-error-text text-sm font-semibold inline-flex items-center justify-center gap-2 hover:opacity-90 transition-opacity"
              >
                <Trash2 className="w-4 h-4" aria-hidden="true" />
                <span>Clear local data</span>
              </button>
            ) : (
              <div className="rounded-xl border border-ss-error-border bg-ss-error-bg p-3.5 space-y-2.5">
                <p className="text-xs font-semibold text-ss-error-text leading-relaxed">
                  Delete saved settings, Teach samples, personal calibration, personal models, and
                  Self-Test runs on this device?
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    data-testid="error-boundary-confirm-clear-btn"
                    disabled={this.state.clearing}
                    onClick={() => void this.handleClearLocalData()}
                    className="min-h-[44px] px-4 rounded-xl bg-ss-error-solid text-ss-on-error text-xs font-bold hover:opacity-90"
                  >
                    {this.state.clearing ? 'Clearing…' : 'Yes, clear local data'}
                  </button>
                  <button
                    type="button"
                    disabled={this.state.clearing}
                    onClick={() => this.setState({ confirmClear: false })}
                    className="min-h-[44px] px-4 rounded-xl border border-ss-control bg-ss-surface text-ss-ink text-xs font-semibold"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    );
  }
}
