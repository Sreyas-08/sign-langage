import { useCallback, useEffect, useRef, useState } from 'react';
import {
  CameraErrorCode,
  CameraErrorInfo,
  CameraLifecycleController,
  CameraLifecycleSnapshot,
  CameraState,
  DEFAULT_BACKGROUND_RELEASE_DELAY_MS,
  mapCameraError,
} from './cameraLifecycle';

export type { CameraErrorCode, CameraErrorInfo, CameraState };
export { mapCameraError };

export interface UseSignCameraOptions {
  backgroundReleaseDelayMs?: number;
}

export function useSignCamera(options?: UseSignCameraOptions) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const controllerRef = useRef<CameraLifecycleController | null>(null);

  if (!controllerRef.current) {
    controllerRef.current = new CameraLifecycleController({
      backgroundReleaseDelayMs:
        options?.backgroundReleaseDelayMs ?? DEFAULT_BACKGROUND_RELEASE_DELAY_MS,
      getUserMedia:
        typeof navigator !== 'undefined' && navigator.mediaDevices?.getUserMedia
          ? (constraints) => navigator.mediaDevices.getUserMedia(constraints)
          : undefined,
      enumerateDevices:
        typeof navigator !== 'undefined' && navigator.mediaDevices?.enumerateDevices
          ? () => navigator.mediaDevices.enumerateDevices()
          : undefined,
      isSecureContext: () =>
        typeof window === 'undefined' ||
        window.isSecureContext ||
        window.location.hostname === 'localhost' ||
        window.location.hostname === '127.0.0.1',
      attachAndPlay: async (stream) => {
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream as unknown as MediaStream;
        await video.play();
      },
      detachVideo: () => {
        if (videoRef.current) {
          videoRef.current.srcObject = null;
        }
      },
    });
  }

  const [snapshot, setSnapshot] = useState<CameraLifecycleSnapshot>(() =>
    controllerRef.current!.getSnapshot(),
  );

  useEffect(() => {
    const controller = controllerRef.current!;
    setSnapshot(controller.getSnapshot());
    const unsubscribe = controller.subscribe(setSnapshot);

    const handleVisibility = () => {
      controller.handleVisibilityChange(document.visibilityState === 'hidden');
    };
    const handlePageHide = () => {
      controller.handleVisibilityChange(true);
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleVisibility);
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('pagehide', handlePageHide);
    }

    return () => {
      unsubscribe();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleVisibility);
      }
      if (typeof window !== 'undefined') {
        window.removeEventListener('pagehide', handlePageHide);
      }
      controller.dispose();
    };
  }, []);

  const startCamera = useCallback(async (requestedFacing?: 'user' | 'environment') => {
    await controllerRef.current?.startCamera(requestedFacing);
  }, []);

  const stopCamera = useCallback(() => {
    controllerRef.current?.stopCamera();
  }, []);

  const cancelPendingStart = useCallback(() => {
    controllerRef.current?.cancelPendingStart();
  }, []);

  const switchCamera = useCallback(() => {
    controllerRef.current?.switchCamera();
  }, []);

  const startSimulatedMode = useCallback(() => {
    controllerRef.current?.startSimulatedMode();
  }, []);

  const setResolution = useCallback(async (width: number, height: number): Promise<boolean> => {
    return (await controllerRef.current?.setResolution(width, height)) ?? false;
  }, []);

  return {
    videoRef,
    mediaStream: snapshot.mediaStream as MediaStream | null,
    cameraState: snapshot.cameraState,
    hasLiveStream: snapshot.hasLiveStream,
    isDetectionPaused: snapshot.isDetectionPaused,
    streamSessionId: snapshot.streamSessionId,
    facingMode: snapshot.facingMode,
    errorInfo: snapshot.errorInfo,
    hasMultipleCameras: snapshot.hasMultipleCameras,
    startCamera,
    stopCamera,
    cancelPendingStart,
    switchCamera,
    startSimulatedMode,
    setResolution,
  };
}
