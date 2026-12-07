import React, { useState } from 'react';
import {
  Maximize2,
  MessageSquare,
  RotateCw,
  Send,
  Trash2,
  Volume2,
} from 'lucide-react';

export interface ConversationEntry {
  id: string;
  sender: 'signer' | 'reply';
  text: string;
  timestamp: number;
}

interface TwoWayModeProps {
  signerTranscript: string;
  history: ConversationEntry[];
  onSendReply: (text: string) => void;
  onClearHistory: () => void;
  onSpeakText: (text: string) => void;
  onOpenFullscreen: (text: string) => void;
}

const QUICK_REPLIES = [
  'Nice to meet you!',
  'Could you repeat that slowly?',
  'Yes, I understand.',
  'One moment please.',
  'How can I help you?',
  'Thank you!',
];

export const TwoWayMode: React.FC<TwoWayModeProps> = ({
  signerTranscript,
  history,
  onSendReply,
  onClearHistory,
  onSpeakText,
  onOpenFullscreen,
}) => {
  const [draft, setDraft] = useState('');
  const [activeDisplay, setActiveDisplay] = useState('');
  const [flipped, setFlipped] = useState(false);

  const displayText = draft.trim() || activeDisplay;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = draft.trim();
    if (!clean) return;
    setActiveDisplay(clean);
    onSendReply(clean);
    setDraft('');
  };

  const handleQuickReply = (phrase: string) => {
    setActiveDisplay(phrase);
    onSendReply(phrase);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left / Main giant reply billboard */}
      <section
        data-surface="card"
        aria-label="Large reply display for two-way communication"
        className="lg:col-span-7 rounded-2xl border border-ss-border bg-ss-surface p-5 sm:p-6 flex flex-col gap-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-ss-border">
          <div>
            <h1 className="text-xl font-bold text-ss-ink">
              Two-Way Conversation
            </h1>
            <p className="text-xs sm:text-sm text-ss-ink-muted">
              Type a reply below to display it in giant high-contrast text.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setFlipped((f) => !f)}
              aria-pressed={flipped}
              className={`min-h-[40px] px-3 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                flipped
                  ? 'border-ss-accent-border bg-ss-accent-subtle text-ss-accent-text'
                  : 'border-ss-control bg-ss-raised text-ss-ink hover:bg-ss-hover'
              }`}
            >
              <RotateCw className="w-4 h-4" />
              <span>Flip 180°</span>
            </button>
            <button
              type="button"
              onClick={() => displayText && onOpenFullscreen(displayText)}
              disabled={!displayText}
              className="min-h-[40px] px-3 rounded-xl border border-ss-control bg-ss-raised text-xs font-semibold text-ss-ink hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed inline-flex items-center gap-1.5 transition-colors whitespace-nowrap"
            >
              <Maximize2 className="w-4 h-4" />
              <span>Fullscreen</span>
            </button>
          </div>
        </div>

        {/* Giant display surface */}
        <div
          data-testid="twoway-big-display"
          className="min-h-[200px] sm:min-h-[240px] rounded-2xl bg-ss-camera text-ss-camera-ink p-6 sm:p-8 flex items-center justify-center text-center border border-ss-camera-border"
        >
          <p
            className={`text-4xl sm:text-5xl lg:text-6xl font-extrabold leading-tight tracking-tight break-words transition-transform duration-200 ${
              flipped ? 'rotate-180' : ''
            } ${displayText ? 'text-ss-camera-ink' : 'text-ss-camera-muted text-2xl sm:text-3xl font-semibold'}`}
          >
            {displayText || 'Your reply will appear here in giant text'}
          </p>
        </div>

        {/* Reply form */}
        <form onSubmit={handleSubmit} className="space-y-3">
          <label
            htmlFor="twoway-reply-input"
            className="block text-sm font-semibold text-ss-ink"
          >
            Type your message
          </label>
          <div className="flex flex-col sm:flex-row gap-2.5">
            <input
              id="twoway-reply-input"
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="Type a reply for the signer to read..."
              className="flex-1 min-h-[48px] px-4 rounded-xl border border-ss-control bg-ss-raised text-base text-ss-ink placeholder:text-ss-ink-muted"
            />
            <div className="flex gap-2">
              <button
                type="submit"
                disabled={!draft.trim()}
                className="flex-1 sm:flex-none min-h-[48px] px-5 rounded-xl bg-ss-accent hover:bg-ss-accent-hover active:bg-ss-accent-pressed disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:cursor-not-allowed text-ss-on-accent font-semibold text-sm inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
              >
                <Send className="w-4 h-4" />
                <span>Show Reply</span>
              </button>
              <button
                type="button"
                onClick={() => displayText && onSpeakText(displayText)}
                disabled={!displayText}
                aria-label="Speak reply aloud"
                className="min-h-[48px] min-w-[48px] px-3.5 rounded-xl border border-ss-control bg-ss-raised hover:bg-ss-hover disabled:bg-ss-disabled-bg disabled:text-ss-disabled-text disabled:border-ss-border disabled:cursor-not-allowed text-ss-ink inline-flex items-center justify-center transition-colors"
              >
                <Volume2 className="w-5 h-5" />
              </button>
            </div>
          </div>

          <div className="pt-2">
            <div className="text-xs font-medium text-ss-ink-muted mb-2">
              Quick replies
            </div>
            <div className="flex flex-wrap gap-2">
              {QUICK_REPLIES.map((phrase) => (
                <button
                  key={phrase}
                  type="button"
                  onClick={() => handleQuickReply(phrase)}
                  className="min-h-[40px] px-3.5 rounded-xl border border-ss-border bg-ss-subtle hover:bg-ss-hover text-sm font-medium text-ss-ink transition-colors"
                >
                  {phrase}
                </button>
              ))}
            </div>
          </div>
        </form>
      </section>

      {/* Right column: Recent signed transcript + conversation thread */}
      <aside
        data-surface="card"
        aria-label="Conversation history"
        className="lg:col-span-5 rounded-2xl border border-ss-border bg-ss-surface p-5 sm:p-6 flex flex-col gap-4"
      >
        <div className="flex items-center justify-between gap-3 pb-3 border-b border-ss-border">
          <div className="flex items-center gap-2">
            <MessageSquare className="w-4 h-4 text-ss-accent-text" aria-hidden="true" />
            <h2 className="text-base font-bold text-ss-ink">
              Conversation Log
            </h2>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClearHistory}
              className="min-h-[36px] px-3 rounded-lg text-xs font-semibold text-ss-ink-muted hover:text-ss-ink hover:bg-ss-hover inline-flex items-center gap-1.5"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Clear log</span>
            </button>
          )}
        </div>

        {/* Current live signed message snapshot */}
        <div className="rounded-xl bg-ss-subtle border border-ss-border p-4">
          <div className="text-xs font-semibold text-ss-ink-muted">
            Current Signed Caption
          </div>
          <p className="mt-1.5 text-lg font-bold text-ss-ink break-words">
            {signerTranscript.trim() || 'No live signs captured yet.'}
          </p>
        </div>

        {/* Thread list */}
        <div className="space-y-3 max-h-[360px] overflow-y-auto pr-1">
          {history.length === 0 ? (
            <p className="py-8 text-center text-sm text-ss-ink-muted">
              Replies and signed phrases will appear here during your conversation.
            </p>
          ) : (
            history.map((item) => (
              <div
                key={item.id}
                className={`rounded-xl p-3.5 border ${
                  item.sender === 'reply'
                    ? 'bg-ss-accent-subtle border-ss-accent-border ml-4'
                    : 'bg-ss-subtle border-ss-border mr-4'
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-xs text-ss-ink-muted">
                  <span className="font-semibold text-ss-ink-secondary">
                    {item.sender === 'reply' ? 'Typed Reply' : 'Signed'}
                  </span>
                  <span className="tabular-nums">
                    {new Date(item.timestamp).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </span>
                </div>
                <p className="mt-1 text-base font-semibold text-ss-ink break-words">
                  {item.text}
                </p>
              </div>
            ))
          )}
        </div>
      </aside>
    </div>
  );
};
