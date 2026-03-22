import { useState, useCallback, useRef, useEffect } from 'react';
import {
  DetectionMode,
  DetectionResult,
  DetectionSettings,
  DEFAULT_SETTINGS,
} from '../types/detection';
import { detectObjects } from '../ml/ObjectDetector';
import { recognizeText } from '../ml/TextRecognizer';
import { detectFaces } from '../ml/FaceDetector';
import { deleteTempPhoto, startCacheCleanup, stopCacheCleanup } from '../utils/CacheManager';

interface UseDetectionReturn {
  results: DetectionResult | null;
  settings: DetectionSettings;
  isModelLoaded: boolean;
  inferenceTime: number;
  fps: number;
  setMode: (mode: DetectionMode) => void;
  setConfidenceThreshold: (threshold: number) => void;
  setMaxResults: (max: number) => void;
  toggleCamera: () => void;
  processImage: (imageUri: string, imageHeight?: number) => Promise<void>;
}

export function useDetection(): UseDetectionReturn {
  const [results, setResults] = useState<DetectionResult | null>(null);
  const [settings, setSettings] = useState<DetectionSettings>(DEFAULT_SETTINGS);
  const [inferenceTime, setInferenceTime] = useState(0);
  const [fps, setFps] = useState(0);

  const frameCountRef = useRef(0);
  const lastFpsUpdateRef = useRef(Date.now());
  const isProcessingRef = useRef(false);

  // Start/stop cache cleanup
  useEffect(() => {
    startCacheCleanup();
    return () => stopCacheCleanup();
  }, []);

  const updateFps = useCallback(() => {
    frameCountRef.current++;
    const now = Date.now();
    const elapsed = now - lastFpsUpdateRef.current;
    if (elapsed >= 1000) {
      setFps(Math.round((frameCountRef.current * 1000) / elapsed));
      frameCountRef.current = 0;
      lastFpsUpdateRef.current = now;
    }
  }, []);

  const processImage = useCallback(
    async (imageUri: string, imageHeight: number = 1080) => {
      if (isProcessingRef.current) return;
      isProcessingRef.current = true;

      console.log('processImage called, mode:', settings.mode, 'uri:', imageUri.substring(0, 50));
      const start = performance.now();

      try {
        if (settings.mode === 'objects') {
          const items = await detectObjects(
            imageUri,
            settings.confidenceThreshold,
            settings.maxResults,
          );
          setResults({ mode: 'objects', items });
        } else if (settings.mode === 'text') {
          const items = await recognizeText(imageUri);
          setResults({ mode: 'text', items });
        } else if (settings.mode === 'faces') {
          const items = await detectFaces(imageUri, imageHeight);
          setResults({ mode: 'faces', items });
        } else if (settings.mode === 'smart') {
          // Run all detectors in parallel
          const [objects, texts, faces] = await Promise.all([
            detectObjects(imageUri, settings.confidenceThreshold, 3)
              .catch((e) => { console.warn('Objects error:', e); return []; }),
            recognizeText(imageUri).catch((e) => { console.warn('Text error:', e); return []; }),
            detectFaces(imageUri, imageHeight).catch((e) => { console.warn('Faces error:', e); return []; }),
          ]);
          // In smart mode, limit results to avoid clutter
          // Prioritize license plates in text results
          const licensePlates = texts.filter(t => t.isLicensePlate);
          const otherTexts = texts.filter(t => !t.isLicensePlate).slice(0, 3);
          const limitedTexts = [...licensePlates, ...otherTexts];
          const limitedFaces = faces.slice(0, 3);
          setResults({ mode: 'smart', objects, texts: limitedTexts, faces: limitedFaces });
        }
      } catch (err) {
        console.warn('Detection error:', err);
      }

      // Clean up temp photo to free memory
      deleteTempPhoto(imageUri);

      setInferenceTime(Math.round(performance.now() - start));
      updateFps();
      isProcessingRef.current = false;
    },
    [settings.mode, settings.confidenceThreshold, settings.maxResults, updateFps],
  );

  const setMode = useCallback((mode: DetectionMode) => {
    setSettings((s) => ({ ...s, mode }));
    setResults(null);
  }, []);

  const setConfidenceThreshold = useCallback((confidenceThreshold: number) => {
    setSettings((s) => ({ ...s, confidenceThreshold }));
  }, []);

  const setMaxResults = useCallback((maxResults: number) => {
    setSettings((s) => ({ ...s, maxResults }));
  }, []);

  const toggleCamera = useCallback(() => {
    setSettings((s) => ({ ...s, useBackCamera: !s.useBackCamera }));
  }, []);

  return {
    results,
    settings,
    isModelLoaded: true,
    inferenceTime,
    fps,
    setMode,
    setConfidenceThreshold,
    setMaxResults,
    toggleCamera,
    processImage,
  };
}
