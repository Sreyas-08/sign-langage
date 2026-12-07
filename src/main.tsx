import { createRoot } from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import App from './App.tsx';
import './index.css';

// Register offline service worker cleanly in supported browsers
try {
  registerSW({ immediate: true });
} catch {
  // Ignore SW registration failure in restricted iframe contexts
}

createRoot(document.getElementById('root')!).render(<App />);
