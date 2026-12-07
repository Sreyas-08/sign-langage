import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';
import {VitePWA} from 'vite-plugin-pwa';

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      VitePWA({
        registerType: 'autoUpdate',
        includeAssets: [
          'icon.svg',
          'apple-touch-icon.png',
          'pwa-192x192.png',
          'pwa-512x512.png',
          'pwa-maskable-512x512.png',
          'fonts/plus-jakarta-sans-latin.woff2',
          'fonts/plus-jakarta-sans-latin-ext.woff2',
          'fonts/jetbrains-mono-latin.woff2',
          'fonts/jetbrains-mono-latin-ext.woff2',
          'mediapipe/hand_landmarker.task',
          'mediapipe/vision_wasm_internal.js',
          'mediapipe/vision_wasm_internal.wasm',
          'mediapipe/vision_wasm_module_internal.js',
          'mediapipe/vision_wasm_module_internal.wasm',
          'models/asl-static-v5/model.json',
          'models/asl-static-v5/weights.bin',
          'models/asl-static-v5/metadata.json',
          'models/asl-static-v5/evaluation.json',
          'models/asl-static-v4/evaluation.json',
          'models/isl-static-v1/evaluation.json',
          'models/isl-dynamic-v1/model.json',
          'models/isl-dynamic-v1/weights.bin',
          'models/isl-dynamic-v1/metadata.json',
          'models/isl-dynamic-v1/evaluation.json',
        ],
        manifest: {
          id: '/',
          name: 'SignSpeak — Experimental ASL Fingerspelling Recognizer',
          short_name: 'SignSpeak',
          description:
            'Experimental ASL fingerspelling recognizer with a small experimental ISL word set, not a substitute for an interpreter.',
          theme_color: '#0B1F3A',
          background_color: '#0B1F3A',
          display: 'standalone',
          orientation: 'portrait-primary',
          start_url: '/',
          scope: '/',
          categories: ['accessibility', 'communication', 'utilities'],
          icons: [
            {
              src: '/pwa-192x192.png',
              sizes: '192x192',
              type: 'image/png',
              purpose: 'any',
            },
            {
              src: '/pwa-512x512.png',
              sizes: '512x512',
              type: 'image/png',
              purpose: 'any',
            },
            {
              src: '/pwa-maskable-512x512.png',
              sizes: '512x512',
              type: 'image/png',
              purpose: 'maskable',
            },
          ],
        },
        workbox: {
          // Precache app shell, self-hosted fonts, MediaPipe WASM/task files, and bundled TF.js models
          globPatterns: ['**/*.{js,css,html,ico,png,svg,woff,woff2,wasm,task,json,bin}'],
          maximumFileSizeToCacheInBytes: 20 * 1024 * 1024,
        },
        devOptions: {
          enabled: true,
          type: 'module',
        },
      }),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
