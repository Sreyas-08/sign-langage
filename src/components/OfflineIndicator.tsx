import React from 'react';
import { WifiOff } from 'lucide-react';
import { useOnlineStatus } from '../hooks/usePWAInstall';

export const OfflineIndicator: React.FC = () => {
  const isOnline = useOnlineStatus();

  if (isOnline) return null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed bottom-20 md:bottom-5 left-4 z-40 flex items-center gap-2.5 rounded-xl border border-ss-warning-border bg-ss-warning-bg px-3.5 py-2 text-xs font-semibold text-ss-warning-text shadow-md"
    >
      <WifiOff className="w-4 h-4 text-ss-warning shrink-0" aria-hidden="true" />
      <span>Offline mode — running locally from cache</span>
    </div>
  );
};
