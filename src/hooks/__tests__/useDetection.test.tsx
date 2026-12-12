import React from 'react';
import { act, create, ReactTestRenderer } from 'react-test-renderer';
import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { useDetection } from '../useDetection';
import { detectObjects } from '../../ml/ObjectDetector';
import { detectFaces } from '../../ml/FaceDetector';
import { recognizeText } from '../../ml/TextRecognizer';
import { deleteTempPhoto } from '../../utils/CacheManager';
import { DetectedObject } from '../../types/detection';

const mockAddEntry = jest.fn();
jest.mock('../../ml/ObjectDetector', () => ({ detectObjects: jest.fn() }));
jest.mock('../../ml/FaceDetector', () => ({ detectFaces: jest.fn() }));
jest.mock('../../ml/TextRecognizer', () => ({ recognizeText: jest.fn() }));
jest.mock('../../ml/FaceMesh3D', () => ({ analyzeFace3D: jest.fn() }));
jest.mock('../../utils/CacheManager', () => ({ deleteTempPhoto: jest.fn() }));
jest.mock('../../context/SettingsContext', () => ({
  useAppSettings: () => ({ confidenceThreshold: 0.5, maxResults: 5 }),
}));
jest.mock('../../context/HistoryContext', () => ({
  useHistory: () => ({ addEntry: mockAddEntry }),
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}
const object = (label: string): DetectedObject => ({
  id: label, label, confidence: 0.9, boundingBox: { x: 10, y: 20, width: 100, height: 100 },
});
const objects = jest.mocked(detectObjects);
const faces = jest.mocked(detectFaces);
const texts = jest.mocked(recognizeText);
const remove = jest.mocked(deleteTempPhoto);
let current: ReturnType<typeof useDetection>;
let root: ReactTestRenderer;
function Harness() {
  current = useDetection();
  return null;
}

beforeEach(async () => {
  objects.mockReset().mockResolvedValue([]);
  faces.mockReset().mockResolvedValue([]);
  texts.mockReset().mockResolvedValue([]);
  remove.mockReset().mockResolvedValue(undefined);
  mockAddEntry.mockClear();
  // react-test-renderer is used only as a hook host; React 19 deprecates its UI API.
  jest.spyOn(console, 'error').mockImplementation((message, ...args) => {
    if (typeof message === 'string' && message.startsWith('react-test-renderer is deprecated')) return;
    throw new Error([message, ...args].join(' '));
  });
  await act(async () => { root = create(<Harness />); });
  act(() => current.setMode('objects'));
});
afterEach(async () => {
  await act(async () => { root.unmount(); });
  jest.restoreAllMocks();
});

describe('frozen-frame inference ownership', () => {
  it('queues a frozen frame behind live inference and never publishes the live result over it', async () => {
    const live = deferred<DetectedObject[]>();
    const frozen = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise).mockReturnValueOnce(frozen.promise);
    let liveTask!: Promise<void>;
    let frozenTask!: Promise<void>;
    await act(async () => { liveTask = current.processImage('live'); });
    await act(async () => { frozenTask = current.processImage('frozen', true); });
    expect(objects).toHaveBeenCalledTimes(1);
    expect(current.isBusy()).toBe(true);
    await act(async () => { live.resolve([object('old')]); await liveTask; });
    expect(current.results).toBeNull();
    expect(objects).toHaveBeenLastCalledWith('frozen', 0.5, 5);
    expect(remove).toHaveBeenCalledWith('live');
    expect(remove).not.toHaveBeenCalledWith('frozen');
    await act(async () => { frozen.resolve([object('new')]); await frozenTask; });
    expect(current.results).toEqual({ mode: 'objects', items: [object('new')] });
    expect(current.isBusy()).toBe(false);
  });

  it('coalesces rapid frozen-mode changes to the newest request', async () => {
    const live = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise);
    let liveTask!: Promise<void>;
    let textTask!: Promise<void>;
    let faceTask!: Promise<void>;
    await act(async () => { liveTask = current.processImage('live'); });
    await act(async () => {
      current.setMode('text');
      textTask = current.processImage('frozen', true);
      current.setMode('faces');
      faceTask = current.processImage('frozen', true);
    });
    await act(async () => { live.resolve([object('old')]); await Promise.all([liveTask, textTask, faceTask]); });
    expect(texts).not.toHaveBeenCalled();
    expect(faces).toHaveBeenCalledTimes(1);
    expect(faces).toHaveBeenCalledWith('frozen');
    expect(current.results).toEqual({ mode: 'faces', items: [] });
  });

  it('invalidates a result even when the user switches away and back to the same mode', async () => {
    const live = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise);
    let task!: Promise<void>;
    await act(async () => { task = current.processImage('live'); });
    act(() => { current.setMode('text'); current.setMode('objects'); });
    await act(async () => { live.resolve([object('stale')]); await task; });
    expect(current.results).toBeNull();
  });

  it('invalidates in-flight results when flipping the camera', async () => {
    const live = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise);
    let task!: Promise<void>;
    await act(async () => { task = current.processImage('rear'); });
    act(() => current.toggleCamera());
    await act(async () => { live.resolve([object('rear')]); await task; });
    expect(current.useBackCamera).toBe(false);
    expect(current.results).toBeNull();
  });

  it('on resume, cancels queued frozen work and waits before deleting the frame', async () => {
    const live = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise);
    let liveTask!: Promise<void>;
    let frozenTask!: Promise<void>;
    let release!: Promise<void>;
    await act(async () => { liveTask = current.processImage('live'); });
    await act(async () => { frozenTask = current.processImage('frozen', true); });
    await act(async () => {
      current.resetDetection();
      release = current.releaseImage('frozen');
    });
    expect(remove).not.toHaveBeenCalledWith('frozen');
    await act(async () => { live.resolve([]); await Promise.all([liveTask, frozenTask, release]); });
    expect(objects).toHaveBeenCalledTimes(1);
    expect(remove).toHaveBeenCalledWith('frozen');
    expect(current.results).toBeNull();
  });

  it('does not delete a frozen frame while inference is still reading it', async () => {
    const frozen = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(frozen.promise);
    let task!: Promise<void>;
    let release!: Promise<void>;
    await act(async () => { task = current.processImage('frozen', true); });
    await act(async () => {
      current.resetDetection();
      release = current.releaseImage('frozen');
    });
    expect(remove).not.toHaveBeenCalled();
    await act(async () => { frozen.resolve([]); await Promise.all([task, release]); });
    expect(remove).toHaveBeenCalledTimes(1);
    expect(current.results).toBeNull();
  });

  it('skips and deletes an extra live frame without cancelling the active request', async () => {
    const live = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise);
    let task!: Promise<void>;
    await act(async () => { task = current.processImage('live'); });
    await act(async () => { await current.processImage('skipped'); });
    expect(remove).toHaveBeenCalledWith('skipped');
    expect(objects).toHaveBeenCalledTimes(1);
    await act(async () => { live.resolve([object('live')]); await task; });
    expect(current.results).toEqual({ mode: 'objects', items: [object('live')] });
  });

  it('processes the frozen request after a live detector failure', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    const live = deferred<DetectedObject[]>();
    objects.mockReturnValueOnce(live.promise).mockResolvedValueOnce([object('frozen')]);
    let liveTask!: Promise<void>;
    let frozenTask!: Promise<void>;
    await act(async () => { liveTask = current.processImage('live'); });
    await act(async () => { frozenTask = current.processImage('frozen', true); });
    await act(async () => {
      live.reject(new Error('Detector failed'));
      await Promise.all([liveTask, frozenTask]);
    });
    expect(current.results).toEqual({ mode: 'objects', items: [object('frozen')] });
    expect(current.isBusy()).toBe(false);
  });

  it('does not publish history or start queued inference after unmount', async () => {
    const pending = deferred<Awaited<ReturnType<typeof recognizeText>>>();
    texts.mockReturnValueOnce(pending.promise);
    act(() => current.setMode('text'));
    let task!: Promise<void>;
    let queued!: Promise<void>;
    await act(async () => { task = current.processImage('live'); });
    await act(async () => { queued = current.processImage('frozen', true); });
    await act(async () => { root.unmount(); });
    await act(async () => {
      pending.resolve([{ id: 'plate', text: 'ABC-123', isLicensePlate: true, boundingBox: { x: 1, y: 1, width: 50, height: 20 } }]);
      await Promise.all([task, queued]);
    });
    expect(mockAddEntry).not.toHaveBeenCalled();
    expect(texts).toHaveBeenCalledTimes(1);
    expect(remove).toHaveBeenCalledWith('live');
  });
});
