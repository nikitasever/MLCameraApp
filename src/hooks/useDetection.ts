import { useState, useCallback, useRef, useEffect } from 'react';
import {
  DetectionMode,
  DetectionResult,
} from '../types/detection';
import { detectObjects } from '../ml/ObjectDetector';
import { recognizeText } from '../ml/TextRecognizer';
import { detectFaces } from '../ml/FaceDetector';
import { analyzeFace3D } from '../ml/FaceMesh3D';
import { deleteTempPhoto } from '../utils/CacheManager';
import { useAppSettings } from '../context/SettingsContext';
import { useHistory } from '../context/HistoryContext';

interface UseDetectionReturn {
  results: DetectionResult | null;
  mode: DetectionMode;
  useBackCamera: boolean;
  inferenceTime: number;
  fps: number;
  setMode: (mode: DetectionMode) => void;
  toggleCamera: () => void;
  /** True while a previous image is still being processed (caller should skip capture). */
  isBusy: () => boolean;
  processImage: (imageUri: string, keepFile?: boolean) => Promise<void>;
  resetDetection: () => void;
  /** Delete an owned frame only after any inference reading it has settled. */
  releaseImage: (imageUri: string) => Promise<void>;
}

export function useDetection(): UseDetectionReturn {
  const { confidenceThreshold, maxResults } = useAppSettings();
  const { addEntry } = useHistory();
  const [results, setResults] = useState<DetectionResult | null>(null);
  const [mode, setModeState] = useState<DetectionMode>('smart');
  const [useBackCamera, setUseBackCamera] = useState(true);
  const [inferenceTime, setInferenceTime] = useState(0);
  const [fps, setFps] = useState(0);

  const lastFrameTimeRef = useRef<number | null>(null);
  const inFlightRef = useRef<Promise<void> | null>(null);
  const requestIdRef = useRef(0);
  const mountedRef = useRef(true);
  const modeRef = useRef<DetectionMode>(mode);
  modeRef.current = mode;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
    };
  }, []);

  const updateFps = useCallback(() => {
    const now = Date.now();
    if (lastFrameTimeRef.current != null) {
      const delta = Math.max(1, now - lastFrameTimeRef.current);
      const instant = 1000 / delta;
      setFps((prev) => {
        const smoothed = prev > 0 ? prev * 0.6 + instant * 0.4 : instant;
        return smoothed < 10 ? Math.round(smoothed * 10) / 10 : Math.round(smoothed);
      });
    }
    lastFrameTimeRef.current = now;
  }, []);

  const processImage = useCallback(
    async (imageUri: string, keepFile = false) => {
      // Live frames may be skipped. Retained (frozen) frames must instead wait
      // for the active inference; only the newest queued request will run.
      if (inFlightRef.current && !keepFile) {
        await deleteTempPhoto(imageUri);
        return;
      }
      const requestId = ++requestIdRef.current;
      const requestedMode = modeRef.current;
      const previous = inFlightRef.current;
      if (keepFile && mountedRef.current) setResults(null);

      const task = Promise.resolve().then(async () => {
        if (previous) await previous;
        const isCurrent = () => mountedRef.current && requestIdRef.current === requestId;
        const start = Date.now();
        try {
          if (!isCurrent()) return;
          let next: DetectionResult | null = null;
          if (requestedMode === 'objects') {
            next = { mode: 'objects', items: await detectObjects(imageUri, confidenceThreshold, maxResults) };
          } else if (requestedMode === 'text') {
            const items = await recognizeText(imageUri);
            next = { mode: 'text', items };
          } else if (requestedMode === 'faces') {
            next = { mode: 'faces', items: await detectFaces(imageUri) };
          } else if (requestedMode === 'mesh3d') {
            next = { mode: 'mesh3d', mesh: await analyzeFace3D(imageUri) };
          } else {
            const [objects, texts, faces] = await Promise.all([
              detectObjects(imageUri, confidenceThreshold, Math.min(3, maxResults))
                .catch((e) => { console.warn('Objects error:', e); return []; }),
              recognizeText(imageUri).catch((e) => { console.warn('Text error:', e); return []; }),
              detectFaces(imageUri).catch((e) => { console.warn('Faces error:', e); return []; }),
            ]);
            const licensePlates = texts.filter((t) => t.isLicensePlate);
            const otherTexts = texts.filter((t) => !t.isLicensePlate).slice(0, 3);
            next = {
              mode: 'smart',
              objects,
              texts: [...licensePlates, ...otherTexts],
              faces: faces.slice(0, 3),
            };
          }
          if (isCurrent()) {
            const texts = next?.mode === 'text' ? next.items : next?.mode === 'smart' ? next.texts : [];
            texts.filter((t) => t.isLicensePlate).forEach((p) => addEntry('plate', p.text, 'camera'));
            setResults(next);
            setInferenceTime(Date.now() - start);
            updateFps();
          }
        } catch (err) {
          console.warn('Detection error:', err);
        } finally {
          if (!keepFile) await deleteTempPhoto(imageUri);
          if (inFlightRef.current === task) inFlightRef.current = null;
        }
      });
      inFlightRef.current = task;
      await task;
    },
    [confidenceThreshold, maxResults, updateFps, addEntry],
  );

  const resetDetection = useCallback(() => {
    requestIdRef.current += 1;
    setResults(null);
  }, []);

  const releaseImage = useCallback(async (uri: string) => {
    await inFlightRef.current;
    await deleteTempPhoto(uri);
  }, []);

  const setMode = useCallback((m: DetectionMode) => {
    modeRef.current = m;
    setModeState(m);
    resetDetection();
  }, [resetDetection]);

  const toggleCamera = useCallback(() => {
    setUseBackCamera((v) => !v);
    resetDetection();
  }, [resetDetection]);

  const isBusy = useCallback(() => inFlightRef.current !== null, []);

  return {
    results,
    mode,
    useBackCamera,
    inferenceTime,
    fps,
    setMode,
    toggleCamera,
    isBusy,
    processImage,
    resetDetection,
    releaseImage,
  };
}
