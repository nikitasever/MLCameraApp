import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import RNFS from 'react-native-fs';

export type HistoryItemType = 'plate' | 'text' | 'object';

export interface HistoryEntry {
  id: string;
  type: HistoryItemType;
  value: string;
  source: 'camera' | 'analyze';
  timestamp: number;
}

interface HistoryContextValue {
  entries: HistoryEntry[];
  addEntry: (type: HistoryItemType, value: string, source: 'camera' | 'analyze') => void;
  removeEntry: (id: string) => void;
  clearHistory: () => void;
}

const HISTORY_FILE = `${RNFS.DocumentDirectoryPath}/ml_camera_history.json`;
const MAX_ENTRIES = 150;
const DEDUP_WINDOW_MS = 30_000;

const HistoryContext = createContext<HistoryContextValue | null>(null);

export const HistoryProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const entriesRef = useRef<HistoryEntry[]>([]);
  entriesRef.current = entries;

  useEffect(() => {
    RNFS.exists(HISTORY_FILE)
      .then((exists) => (exists ? RNFS.readFile(HISTORY_FILE, 'utf8') : null))
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          setEntries(parsed);
        }
      })
      .catch(() => {
        // Ignore corrupt or unreadable history file
      });
  }, []);

  const persist = useCallback((next: HistoryEntry[]) => {
    RNFS.writeFile(HISTORY_FILE, JSON.stringify(next), 'utf8').catch(() => {});
  }, []);

  const addEntry = useCallback(
    (type: HistoryItemType, rawValue: string, source: 'camera' | 'analyze') => {
      const value = rawValue.trim();
      if (!value) return;

      const now = Date.now();
      const recent = entriesRef.current.find(
        (e) =>
          e.type === type &&
          e.value.toLowerCase() === value.toLowerCase() &&
          now - e.timestamp < DEDUP_WINDOW_MS,
      );
      if (recent) return;

      const entry: HistoryEntry = {
        id: `${now}_${Math.random().toString(36).slice(2, 7)}`,
        type,
        value,
        source,
        timestamp: now,
      };
      setEntries((prev) => {
        const next = [entry, ...prev].slice(0, MAX_ENTRIES);
        persist(next);
        return next;
      });
    },
    [persist],
  );

  const removeEntry = useCallback(
    (id: string) => {
      setEntries((prev) => {
        const next = prev.filter((e) => e.id !== id);
        persist(next);
        return next;
      });
    },
    [persist],
  );

  const clearHistory = useCallback(() => {
    setEntries([]);
    persist([]);
  }, [persist]);

  const value = useMemo(
    () => ({ entries, addEntry, removeEntry, clearHistory }),
    [entries, addEntry, removeEntry, clearHistory],
  );

  return <HistoryContext.Provider value={value}>{children}</HistoryContext.Provider>;
};

export function useHistory(): HistoryContextValue {
  const ctx = useContext(HistoryContext);
  if (!ctx) throw new Error('useHistory must be used inside HistoryProvider');
  return ctx;
}
