import { createRoot } from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import App from './App.tsx';
import { AppErrorBoundary } from './components/AppErrorBoundary';
import {
  reportPwaInstalling,
  reportPwaNeedRefresh,
  reportPwaOfflineReady,
  reportPwaRegisterError,
  setPwaUpdateHandler,
} from './utils/pwaStatus';
import './index.css';

// Register offline service worker with user-controlled updates (never forces mid-session reloads)
try {
  const updateSW = registerSW({
    immediate: true,
    onOfflineReady() {
      reportPwaOfflineReady();
    },
    onNeedRefresh() {
      reportPwaNeedRefresh();
    },
    onRegisteredSW(_swUrl, registration) {
      if (!registration) return;
      if (registration.installing) {
        reportPwaInstalling(true);
        registration.installing.addEventListener('statechange', () => {
          if (registration.installing?.state === 'installed') {
            reportPwaInstalling(false);
          }
        });
      }
    },
    onRegisterError() {
      reportPwaRegisterError();
    },
  });
  setPwaUpdateHandler(() => updateSW(true));
} catch {
  // Ignore SW registration failure in restricted iframe contexts
}

createRoot(document.getElementById('root')!).render(
  <AppErrorBoundary>
    <App />
  </AppErrorBoundary>,
);
