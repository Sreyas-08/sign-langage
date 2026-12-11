import { useEffect, useState } from 'react';

export const APPROX_OFFLINE_DOWNLOAD_MB = 27;
export const APPROX_OFFLINE_DOWNLOAD_LABEL = `~${APPROX_OFFLINE_DOWNLOAD_MB} MB`;

export interface PwaStatusSnapshot {
  offlineReady: boolean;
  needRefresh: boolean;
  installingOffline: boolean;
  registerError: string | null;
}

type Listener = (snapshot: PwaStatusSnapshot) => void;

let state: PwaStatusSnapshot = {
  offlineReady: false,
  needRefresh: false,
  installingOffline: false,
  registerError: null,
};

let applyUpdateHandler: (() => Promise<void>) | null = null;
const listeners = new Set<Listener>();

function emit(): void {
  const copy = { ...state };
  for (const listener of listeners) {
    listener(copy);
  }
}

export function getPwaStatus(): PwaStatusSnapshot {
  return { ...state };
}

export function subscribePwaStatus(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function setPwaUpdateHandler(handler: () => Promise<void>): void {
  applyUpdateHandler = handler;
}

export function reportPwaInstalling(installing: boolean): void {
  if (state.installingOffline === installing) return;
  state = { ...state, installingOffline: installing };
  emit();
}

export function reportPwaOfflineReady(): void {
  state = {
    ...state,
    offlineReady: true,
    installingOffline: false,
    registerError: null,
  };
  emit();
}

export function reportPwaNeedRefresh(): void {
  state = {
    ...state,
    needRefresh: true,
    installingOffline: false,
  };
  emit();
}

export function reportPwaRegisterError(message?: string): void {
  state = {
    ...state,
    installingOffline: false,
    registerError:
      message ??
      'Offline install could not be completed in this browser window. Online use still works.',
  };
  emit();
}

export function dismissPwaOfflineReady(): void {
  state = { ...state, offlineReady: false };
  emit();
}

export function dismissPwaRegisterError(): void {
  state = { ...state, registerError: null };
  emit();
}

export async function triggerPwaUpdate(): Promise<void> {
  if (applyUpdateHandler) {
    await applyUpdateHandler();
  } else if (typeof window !== 'undefined') {
    window.location.reload();
  }
}

export function usePwaStatus(): PwaStatusSnapshot {
  const [snapshot, setSnapshot] = useState<PwaStatusSnapshot>(() => getPwaStatus());
  useEffect(() => {
    setSnapshot(getPwaStatus());
    return subscribePwaStatus(setSnapshot);
  }, []);
  return snapshot;
}
