import React, { useMemo, useState } from 'react';
import {
  View,
  Text,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  Alert,
  Linking,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { HistoryEntry, HistoryItemType, useHistory } from '../context/HistoryContext';
import { DETECTION_COLORS } from '../types/detection';
import { copyToClipboard, detectActionableLink } from '../utils/ImageTools';

type Filter = 'all' | HistoryItemType;

const FILTERS: { key: Filter; label: string }[] = [
  { key: 'all', label: 'All' },
  { key: 'plate', label: 'Plates' },
  { key: 'text', label: 'Text' },
  { key: 'object', label: 'Objects' },
];

function badgeMeta(type: HistoryItemType): { label: string; color: string } {
  if (type === 'plate') return { label: 'PLATE', color: DETECTION_COLORS.licensePlate };
  if (type === 'text') return { label: 'TEXT', color: DETECTION_COLORS.text };
  return { label: 'OBJ', color: DETECTION_COLORS.objects };
}

function formatTime(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, '0');
  const today = new Date();
  const sameDay =
    d.getDate() === today.getDate() &&
    d.getMonth() === today.getMonth() &&
    d.getFullYear() === today.getFullYear();
  const time = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  return sameDay ? time : `${pad(d.getDate())}.${pad(d.getMonth() + 1)} ${time}`;
}

const HistoryScreen: React.FC = () => {
  const insets = useSafeAreaInsets();
  const { entries, removeEntry, clearHistory } = useHistory();
  const [filter, setFilter] = useState<Filter>('all');
  const [toast, setToast] = useState<string | null>(null);

  const filtered = useMemo(
    () => (filter === 'all' ? entries : entries.filter((e) => e.type === filter)),
    [entries, filter],
  );

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 1800);
  };

  const handleCopy = (entry: HistoryEntry) => {
    copyToClipboard(entry.value);
    showToast(`Copied: ${entry.value.slice(0, 32)}`);
  };

  const handleClear = () => {
    if (entries.length === 0) return;
    Alert.alert('Clear History', 'Delete all saved detections?', [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Clear', style: 'destructive', onPress: clearHistory },
    ]);
  };

  const renderItem = ({ item }: { item: HistoryEntry }) => {
    const meta = badgeMeta(item.type);
    const link = item.type === 'text' ? detectActionableLink(item.value) : null;

    return (
      <TouchableOpacity
        style={styles.card}
        activeOpacity={0.75}
        onPress={() => handleCopy(item)}
      >
        <View style={styles.cardTop}>
          <View style={[styles.badge, { borderColor: meta.color }]}>
            <Text style={[styles.badgeText, { color: meta.color }]}>{meta.label}</Text>
          </View>
          <Text style={styles.metaText}>
            {item.source === 'camera' ? 'Camera' : 'Analyze'} · {formatTime(item.timestamp)}
          </Text>
          <TouchableOpacity
            onPress={() => removeEntry(item.id)}
            hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
          >
            <Text style={styles.deleteText}>✕</Text>
          </TouchableOpacity>
        </View>

        <Text style={styles.valueText} selectable>
          {item.value}
        </Text>

        <View style={styles.cardActions}>
          <Text style={styles.hintText}>Tap to copy</Text>
          {link && (
            <TouchableOpacity
              style={styles.linkButton}
              onPress={() => Linking.openURL(link.href).catch(() => {})}
            >
              <Text style={styles.linkButtonText}>
                {link.type === 'url' ? 'Open URL' : link.type === 'phone' ? 'Call' : 'Email'}
              </Text>
            </TouchableOpacity>
          )}
        </View>
      </TouchableOpacity>
    );
  };

  return (
    <View style={[styles.container, { paddingTop: insets.top + 16 }]}>
      <View style={styles.headerRow}>
        <View>
          <Text style={styles.title}>History</Text>
          <Text style={styles.subtitle}>
            Saved plates, copied text & analyzed items
          </Text>
        </View>
        {entries.length > 0 && (
          <TouchableOpacity style={styles.clearButton} onPress={handleClear}>
            <Text style={styles.clearText}>Clear</Text>
          </TouchableOpacity>
        )}
      </View>

      <View style={styles.filterRow}>
        {FILTERS.map((f) => {
          const active = filter === f.key;
          return (
            <TouchableOpacity
              key={f.key}
              style={[styles.filterPill, active && styles.filterPillActive]}
              onPress={() => setFilter(f.key)}
            >
              <Text style={[styles.filterText, active && styles.filterTextActive]}>
                {f.label}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>

      {filtered.length === 0 ? (
        <View style={styles.empty}>
          <Text style={styles.emptyTitle}>No saved entries yet</Text>
          <Text style={styles.emptySub}>
            Detected license plates are saved automatically. Tap any text on Camera or Analyze to copy & save it here.
          </Text>
        </View>
      ) : (
        <FlatList
          data={filtered}
          renderItem={renderItem}
          keyExtractor={(item) => item.id}
          contentContainerStyle={styles.listContent}
        />
      )}

      {toast && (
        <View style={styles.toast}>
          <Text style={styles.toastText}>{toast}</Text>
        </View>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#1A1A2E',
    paddingHorizontal: 20,
  },
  headerRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 14,
  },
  title: {
    color: '#FFF',
    fontSize: 28,
    fontWeight: '800',
  },
  subtitle: {
    color: 'rgba(255,255,255,0.6)',
    fontSize: 13,
    marginTop: 4,
  },
  clearButton: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 10,
    backgroundColor: 'rgba(255, 69, 0, 0.18)',
    borderWidth: 1,
    borderColor: 'rgba(255, 69, 0, 0.45)',
  },
  clearText: {
    color: '#FF7043',
    fontSize: 13,
    fontWeight: '700',
  },
  filterRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 16,
  },
  filterPill: {
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 18,
    backgroundColor: 'rgba(255,255,255,0.07)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.12)',
  },
  filterPillActive: {
    backgroundColor: '#00FF88',
    borderColor: '#00FF88',
  },
  filterText: {
    color: 'rgba(255,255,255,0.75)',
    fontSize: 13,
    fontWeight: '700',
  },
  filterTextActive: {
    color: '#000',
  },
  listContent: {
    paddingBottom: 24,
  },
  card: {
    backgroundColor: 'rgba(255,255,255,0.07)',
    borderRadius: 12,
    padding: 14,
    marginBottom: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.08)',
  },
  cardTop: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 8,
  },
  badge: {
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 6,
    borderWidth: 1,
  },
  badgeText: {
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 0.6,
  },
  metaText: {
    color: 'rgba(255,255,255,0.45)',
    fontSize: 12,
    flex: 1,
  },
  deleteText: {
    color: 'rgba(255,255,255,0.45)',
    fontSize: 15,
    paddingHorizontal: 4,
  },
  valueText: {
    color: '#FFF',
    fontSize: 15,
    fontWeight: '600',
    lineHeight: 21,
  },
  cardActions: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 8,
  },
  hintText: {
    color: 'rgba(255,255,255,0.35)',
    fontSize: 11,
  },
  linkButton: {
    backgroundColor: 'rgba(0, 191, 255, 0.2)',
    borderWidth: 1,
    borderColor: '#00BFFF',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
  },
  linkButtonText: {
    color: '#00BFFF',
    fontSize: 12,
    fontWeight: '700',
  },
  empty: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 24,
  },
  emptyTitle: {
    color: '#FFF',
    fontSize: 17,
    fontWeight: '700',
    marginBottom: 8,
  },
  emptySub: {
    color: 'rgba(255,255,255,0.55)',
    fontSize: 13,
    textAlign: 'center',
    lineHeight: 20,
  },
  toast: {
    position: 'absolute',
    bottom: 24,
    alignSelf: 'center',
    backgroundColor: 'rgba(0, 255, 136, 0.92)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 20,
  },
  toastText: {
    color: '#000',
    fontSize: 13,
    fontWeight: '700',
  },
});

export default HistoryScreen;
