import React, { useState } from 'react';
import { RotateCw, Volume2, X } from 'lucide-react';

interface FullscreenCaptionModalProps {
  text: string;
  onSpeak: () => void;
  onClose: () => void;
}

export const FullscreenCaptionModal: React.FC<FullscreenCaptionModalProps> = ({
  text,
  onSpeak,
  onClose,
}) => {
  const [flipped, setFlipped] = useState(false);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Fullscreen caption display"
      className="fixed inset-0 z-50 flex flex-col justify-between bg-ss-camera text-ss-camera-ink p-6 sm:p-10"
    >
      <div className="flex items-center justify-between gap-4">
        <span className="text-sm font-semibold text-ss-camera-muted">
          SignSpeak · Fullscreen Caption
        </span>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setFlipped((f) => !f)}
            aria-pressed={flipped}
            className="min-h-[44px] px-4 rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera-panel-hover text-sm font-semibold text-ss-camera-ink inline-flex items-center gap-2 transition-colors whitespace-nowrap"
          >
            <RotateCw className="w-4 h-4" />
            <span>Flip 180°</span>
          </button>
          <button
            type="button"
            onClick={onSpeak}
            className="min-h-[44px] px-4 rounded-xl bg-ss-camera-accent hover:bg-ss-camera-accent-hover active:bg-ss-camera-accent-pressed text-sm font-semibold text-ss-camera-on-accent inline-flex items-center gap-2 transition-colors whitespace-nowrap"
          >
            <Volume2 className="w-4 h-4" />
            <span>Speak</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close fullscreen caption"
            className="min-h-[44px] min-w-[44px] rounded-xl border border-ss-camera-border bg-ss-camera-panel hover:bg-ss-camera-panel-hover flex items-center justify-center text-ss-camera-ink"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      <div
        className={`flex-1 flex items-center justify-center text-center px-4 transition-transform duration-200 ${
          flipped ? 'rotate-180' : ''
        }`}
      >
        <p className="text-5xl sm:text-7xl lg:text-8xl font-extrabold leading-tight tracking-tight text-ss-camera-ink break-words max-w-5xl">
          {text.trim() || 'No caption yet'}
        </p>
      </div>

      <div className="text-center text-xs text-ss-camera-muted">
        Hold your screen toward the person you are speaking with, or tap Flip 180° to lay flat across a table.
      </div>
    </div>
  );
};
