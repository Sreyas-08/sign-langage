import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CameraLifecycleController,
  CameraStreamLike,
  CameraTrackLike,
  buildOverconstrainedFallbackConstraints,
  buildPrimaryCameraConstraints,
  mapCameraError,
} from './cameraLifecycle';

interface MockTrack extends CameraTrackLike {
  stopCount: number;
  emit: (event: 'ended' | 'mute' | 'unmute') => void;
}

interface MockStream extends CameraStreamLike {
  track: MockTrack;
}

function createMockStream(): MockStream {
  const listeners = new Map<string, Set<() => void>>();
  const track: MockTrack = {
    kind: 'video',
    readyState: 'live',
    muted: false,
    stopCount: 0,
    stop() {
      track.stopCount += 1;
      track.readyState = 'ended';
    },
    addEventListener(type: string, fn: () => void) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(fn);
    },
    removeEventListener(type: string, fn: () => void) {
      listeners.get(type)?.delete(fn);
    },
    emit(event: 'ended' | 'mute' | 'unmute') {
      if (event === 'ended') track.readyState = 'ended';
      if (event === 'mute') track.muted = true;
      if (event === 'unmute') track.muted = false;
      for (const fn of [...(listeners.get(event) ?? [])]) {
        fn();
      }
    },
  };
  return {
    track,
    getTracks: () => [track],
    getVideoTracks: () => [track],
  };
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (err: unknown) => void;
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test('Phase 1.1a: stop during starting immediately stops late-resolving stream', async () => {
  const pending = createDeferred<CameraStreamLike>();
  const controller = new CameraLifecycleController({
    getUserMedia: () => pending.promise,
  });

  const startPromise = controller.startCamera('user');
  assert.equal(controller.getSnapshot().cameraState, 'starting');

  controller.stopCamera();
  assert.equal(controller.getSnapshot().cameraState, 'consent');
  assert.equal(controller.getSnapshot().hasLiveStream, false);

  const lateStream = createMockStream();
  pending.resolve(lateStream);
  await startPromise;

  assert.equal(lateStream.track.stopCount, 1, 'Late-resolving stream must be stopped immediately');
  assert.equal(controller.getSnapshot().cameraState, 'consent');
  assert.equal(controller.getSnapshot().hasLiveStream, false);
  assert.equal(controller.getSnapshot().mediaStream, null);
});

test('Phase 1.1b: unmount (dispose) during starting stops late-resolving stream with no leaked state updates', async () => {
  const pending = createDeferred<CameraStreamLike>();
  const controller = new CameraLifecycleController({
    getUserMedia: () => pending.promise,
  });

  let notificationsAfterDispose = 0;
  let disposed = false;
  controller.subscribe(() => {
    if (disposed) notificationsAfterDispose += 1;
  });

  const startPromise = controller.startCamera('user');
  disposed = true;
  controller.dispose();

  const lateStream = createMockStream();
  pending.resolve(lateStream);
  await startPromise;

  assert.equal(lateStream.track.stopCount, 1, 'Unmounted controller must stop late stream');
  assert.equal(notificationsAfterDispose, 0);
});

test('Phase 1.1c: rapid start -> stop -> start stops first stream and activates second cleanly', async () => {
  const firstPending = createDeferred<CameraStreamLike>();
  const secondPending = createDeferred<CameraStreamLike>();
  let callIndex = 0;

  const controller = new CameraLifecycleController({
    getUserMedia: () => {
      callIndex += 1;
      return callIndex === 1 ? firstPending.promise : secondPending.promise;
    },
  });

  const p1 = controller.startCamera('user');
  controller.stopCamera();
  const p2 = controller.startCamera('user');

  const s1 = createMockStream();
  const s2 = createMockStream();

  // Resolve second first, then first resolves late
  secondPending.resolve(s2);
  await p2;
  assert.equal(controller.getSnapshot().cameraState, 'active');
  assert.equal(controller.getSnapshot().hasLiveStream, true);
  assert.equal(s2.track.stopCount, 0);

  firstPending.resolve(s1);
  await p1;

  assert.equal(s1.track.stopCount, 1, 'Stale first stream must be stopped immediately');
  assert.equal(s2.track.stopCount, 0, 'Active second stream must remain live');
  assert.equal(controller.getSnapshot().cameraState, 'active');
  assert.equal(controller.getSnapshot().mediaStream, s2);
});

test('Phase 1.1d: switchCamera during starting cancels first stream and starts flipped facingMode', async () => {
  const calls: MediaStreamConstraints[] = [];
  const d1 = createDeferred<CameraStreamLike>();
  const d2 = createDeferred<CameraStreamLike>();

  const controller = new CameraLifecycleController({
    getUserMedia: (constraints) => {
      calls.push(constraints);
      return calls.length === 1 ? d1.promise : d2.promise;
    },
  });

  const p1 = controller.startCamera('user');
  assert.equal(controller.getSnapshot().cameraState, 'starting');

  controller.switchCamera();
  assert.equal(calls.length, 2);
  assert.deepEqual(
    (calls[0].video as MediaTrackConstraints).facingMode,
    { ideal: 'user' },
  );
  assert.deepEqual(
    (calls[1].video as MediaTrackConstraints).facingMode,
    { ideal: 'environment' },
  );

  const s1 = createMockStream();
  const s2 = createMockStream();
  d1.resolve(s1);
  await p1;
  d2.resolve(s2);
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(s1.track.stopCount, 1, 'Superseded front stream must be stopped immediately');
  assert.equal(s2.track.stopCount, 0);
  assert.equal(controller.getSnapshot().cameraState, 'active');
  assert.equal(controller.getSnapshot().facingMode, 'environment');
  assert.equal(controller.getSnapshot().hasLiveStream, true);
});

test('Phase 1.1e: cancelPendingStart stops pending stream on tab/language switch without disturbing active camera', async () => {
  const pending = createDeferred<CameraStreamLike>();
  const controller = new CameraLifecycleController({
    getUserMedia: () => pending.promise,
  });

  const p = controller.startCamera('user');
  controller.cancelPendingStart();
  const lateStream = createMockStream();
  pending.resolve(lateStream);
  await p;

  assert.equal(lateStream.track.stopCount, 1);
  assert.equal(controller.getSnapshot().cameraState, 'consent');
});

test('Phase 1.2: lost camera via track ended or sustained mute stops cleanly and shows Retry error', async () => {
  const stream = createMockStream();
  const scheduled: Array<{ fn: () => void; ms: number; cleared: boolean }> = [];

  const controller = new CameraLifecycleController({
    getUserMedia: async () => stream,
    muteGraceDelayMs: 2000,
    setTimer: (fn, ms) => {
      const entry = { fn, ms, cleared: false };
      scheduled.push(entry);
      return entry as unknown as ReturnType<typeof setTimeout>;
    },
    clearTimer: (id) => {
      const entry = id as unknown as { cleared: boolean };
      entry.cleared = true;
    },
  });

  await controller.startCamera('user');
  assert.equal(controller.getSnapshot().cameraState, 'active');
  assert.equal(controller.getSnapshot().hasLiveStream, true);

  // Transient mute pauses detection, unmute recovers cleanly
  stream.track.emit('mute');
  assert.equal(controller.getSnapshot().isDetectionPaused, true);
  assert.equal(scheduled.length, 1);
  stream.track.emit('unmute');
  assert.equal(scheduled[0].cleared, true);
  assert.equal(controller.getSnapshot().isDetectionPaused, false);
  assert.equal(controller.getSnapshot().cameraState, 'active');

  // Sustained mute triggers clean stop and camera-lost error
  stream.track.emit('mute');
  scheduled[1].fn();
  assert.equal(controller.getSnapshot().cameraState, 'error');
  assert.equal(controller.getSnapshot().hasLiveStream, false);
  assert.equal(controller.getSnapshot().errorInfo?.code, 'camera-lost');
  assert.equal(stream.track.stopCount, 1);

  // Track ended immediately transitions to camera-lost error
  const stream2 = createMockStream();
  const c2 = new CameraLifecycleController({ getUserMedia: async () => stream2 });
  await c2.startCamera('user');
  stream2.track.emit('ended');
  assert.equal(c2.getSnapshot().cameraState, 'error');
  assert.equal(c2.getSnapshot().hasLiveStream, false);
  assert.equal(c2.getSnapshot().errorInfo?.code, 'camera-lost');
});

test('Phase 1.3: page visibility pauses detection immediately, releases stream after delay, and shows paused state on return', async () => {
  const stream = createMockStream();
  const timers: Array<{ fn: () => void; ms: number; cleared: boolean }> = [];

  const controller = new CameraLifecycleController({
    getUserMedia: async () => stream,
    backgroundReleaseDelayMs: 30_000,
    setTimer: (fn, ms) => {
      const entry = { fn, ms, cleared: false };
      timers.push(entry);
      return entry as unknown as ReturnType<typeof setTimeout>;
    },
    clearTimer: (id) => {
      (id as unknown as { cleared: boolean }).cleared = true;
    },
  });

  await controller.startCamera('user');
  assert.equal(controller.getSnapshot().isDetectionPaused, false);

  // Tab hidden -> immediate detection pause + 30s release timer scheduled
  controller.handleVisibilityChange(true);
  assert.equal(controller.getSnapshot().isDetectionPaused, true);
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 30_000);

  // Return before 30s -> timer cleared, resumes seamlessly
  controller.handleVisibilityChange(false);
  assert.equal(timers[0].cleared, true);
  assert.equal(controller.getSnapshot().cameraState, 'active');
  assert.equal(controller.getSnapshot().isDetectionPaused, false);
  assert.equal(stream.track.stopCount, 0);

  // Hide again and let 30s elapse -> stream released, cameraState becomes 'paused', hasLiveStream false
  controller.handleVisibilityChange(true);
  timers[1].fn();
  assert.equal(stream.track.stopCount, 1);
  assert.equal(controller.getSnapshot().cameraState, 'paused');
  assert.equal(controller.getSnapshot().hasLiveStream, false);
  assert.equal(controller.getSnapshot().mediaStream, null);

  // Return after release -> stays 'paused' so UI shows "Camera paused, tap to resume"
  controller.handleVisibilityChange(false);
  assert.equal(controller.getSnapshot().cameraState, 'paused');
  assert.equal(controller.getSnapshot().hasLiveStream, false);
});

test('Phase 1.4 & 1.5: constraints have non-mandatory frameRate, OverconstrainedError keeps facingMode, and play AbortError is not in-use', async () => {
  const primary = buildPrimaryCameraConstraints('environment');
  const video = primary.video as MediaTrackConstraints;
  assert.deepEqual(video.width, { ideal: 640 });
  assert.deepEqual(video.height, { ideal: 480 });
  assert.deepEqual(video.frameRate, { ideal: 30 });
  assert.equal((video.frameRate as ConstrainDoubleRange).min, undefined);

  const fallback = buildOverconstrainedFallbackConstraints('environment');
  assert.deepEqual((fallback.video as MediaTrackConstraints).facingMode, { ideal: 'environment' });

  // Verify OverconstrainedError triggers fallback preserving requested facingMode
  const seenConstraints: MediaStreamConstraints[] = [];
  const stream = createMockStream();
  const controller = new CameraLifecycleController({
    getUserMedia: async (c) => {
      seenConstraints.push(c);
      if (seenConstraints.length === 1) {
        const err = new Error('Overconstrained');
        err.name = 'OverconstrainedError';
        throw err;
      }
      return stream;
    },
    attachAndPlay: async () => {
      const err = new Error('The play() request was interrupted');
      err.name = 'AbortError';
      throw err;
    },
  });

  await controller.startCamera('environment');
  assert.equal(seenConstraints.length, 2);
  assert.deepEqual(
    (seenConstraints[1].video as MediaTrackConstraints).facingMode,
    { ideal: 'environment' },
  );
  // play() AbortError while stream track is live must NOT show "Camera is currently in use"
  assert.notEqual(controller.getSnapshot().errorInfo?.code, 'in-use');
  assert.equal(controller.getSnapshot().cameraState, 'active');

  // Even direct mapCameraError(AbortError) must never report 'in-use'
  const abortErr = new Error('Interrupted');
  abortErr.name = 'AbortError';
  const mapped = mapCameraError(abortErr, { isSecureContext: true });
  assert.notEqual(mapped.code, 'in-use');
});
