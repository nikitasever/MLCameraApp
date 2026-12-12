import React, { createContext, useContext, useMemo, useState } from 'react';
import { DEFAULT_SETTINGS } from '../types/detection';

interface AppSettings {
  confidenceThreshold: number;
  maxResults: number;
  showStats: boolean;
  showFaceMesh: boolean;
  setConfidenceThreshold: (v: number) => void;
  setMaxResults: (v: number) => void;
  setShowStats: (v: boolean) => void;
  setShowFaceMesh: (v: boolean) => void;
}

const SettingsContext = createContext<AppSettings | null>(null);

export const SettingsProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [confidenceThreshold, setConfidenceThreshold] = useState(DEFAULT_SETTINGS.confidenceThreshold);
  const [maxResults, setMaxResults] = useState(DEFAULT_SETTINGS.maxResults);
  const [showStats, setShowStats] = useState(true);
  const [showFaceMesh, setShowFaceMesh] = useState(true);

  const value = useMemo(
    () => ({
      confidenceThreshold,
      maxResults,
      showStats,
      showFaceMesh,
      setConfidenceThreshold,
      setMaxResults,
      setShowStats,
      setShowFaceMesh,
    }),
    [confidenceThreshold, maxResults, showStats, showFaceMesh],
  );
  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
};

export function useAppSettings(): AppSettings {
  const ctx = useContext(SettingsContext);
  if (!ctx) throw new Error('useAppSettings must be used inside SettingsProvider');
  return ctx;
}
