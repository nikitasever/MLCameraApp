import React from 'react';
import { Switch, ScrollView, Text, View, StyleSheet } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Slider from '@react-native-community/slider';
import { DETECTION_COLORS } from '../types/detection';
import { useAppSettings } from '../context/SettingsContext';

const SettingsScreen: React.FC = () => {
  const insets = useSafeAreaInsets();
  const {
    confidenceThreshold: confidence,
    maxResults,
    showStats,
    showFaceMesh,
    setConfidenceThreshold: setConfidence,
    setMaxResults,
    setShowStats,
    setShowFaceMesh,
  } = useAppSettings();

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={{ paddingTop: insets.top + 16, paddingBottom: 32 }}
    >
      <Text style={styles.title}>Settings</Text>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Detection</Text>

        <View style={styles.row}>
          <Text style={styles.label}>
            Confidence Threshold: {Math.round(confidence * 100)}%
          </Text>
          <Slider
            style={styles.slider}
            minimumValue={0.1}
            maximumValue={0.95}
            step={0.05}
            value={confidence}
            onValueChange={setConfidence}
            minimumTrackTintColor="#00FF88"
            maximumTrackTintColor="rgba(255,255,255,0.2)"
            thumbTintColor="#00FF88"
          />
        </View>

        <View style={styles.row}>
          <Text style={styles.label}>
            Max Results: {maxResults}
          </Text>
          <Slider
            style={styles.slider}
            minimumValue={1}
            maximumValue={30}
            step={1}
            value={maxResults}
            onValueChange={(v) => setMaxResults(Math.round(v))}
            minimumTrackTintColor="#FFD700"
            maximumTrackTintColor="rgba(255,255,255,0.2)"
            thumbTintColor="#FFD700"
          />
        </View>
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Display</Text>

        <View style={styles.switchRow}>
          <Text style={styles.label}>Show Stats (FPS / time)</Text>
          <Switch
            value={showStats}
            onValueChange={setShowStats}
            trackColor={{ true: '#00FF88', false: 'rgba(255,255,255,0.2)' }}
            thumbColor="#FFF"
          />
        </View>

        <View style={styles.switchRow}>
          <Text style={styles.label}>Face Mesh & Pupil Tracking</Text>
          <Switch
            value={showFaceMesh}
            onValueChange={setShowFaceMesh}
            trackColor={{ true: '#00F0FF', false: 'rgba(255,255,255,0.2)' }}
            thumbColor="#FFF"
          />
        </View>
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Model Info</Text>
        <InfoRow label="Object Detection" value="ML Kit Object Detection + Labeling" />
        <InfoRow label="Text Recognition" value="ML Kit OCR" />
        <InfoRow label="Face & Contours" value="ML Kit Face (Accurate)" />
        <InfoRow label="3D Face Mesh" value="MediaPipe 478 pts + 52 muscles" />
        <InfoRow label="Age & Gender" value="TFLite CNN (UTKFace)" />
        <InfoRow label="Pupils & Gaze" value="On-device Iris CV" />
        <InfoRow label="License Plates" value="Pattern matching" />
        <InfoRow label="Runtime" value="100% On-device (offline)" />
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Detection Modes</Text>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.smart }]} />
          <Text style={styles.label}>Smart — all detectors combined</Text>
        </View>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.objects }]} />
          <Text style={styles.label}>Objects — boxes + labels</Text>
        </View>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.text }]} />
          <Text style={styles.label}>Text — OCR + license plates</Text>
        </View>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.faces }]} />
          <Text style={styles.label}>Faces — smile, eyes, head pose</Text>
        </View>
      </View>
    </ScrollView>
  );
};

const InfoRow: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <View style={styles.infoRow}>
    <Text style={styles.infoLabel}>{label}</Text>
    <Text style={styles.infoValue}>{value}</Text>
  </View>
);

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#1A1A2E',
    paddingHorizontal: 20,
  },
  title: {
    color: '#FFF',
    fontSize: 28,
    fontWeight: '800',
    marginBottom: 24,
  },
  section: {
    marginBottom: 28,
  },
  sectionTitle: {
    color: 'rgba(255,255,255,0.5)',
    fontSize: 13,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 1,
    marginBottom: 12,
  },
  row: {
    marginBottom: 16,
  },
  switchRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 8,
  },
  label: {
    color: '#FFF',
    fontSize: 15,
  },
  slider: {
    width: '100%',
    height: 36,
    marginTop: 4,
  },
  infoRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 10,
    borderBottomWidth: 1,
    borderBottomColor: 'rgba(255,255,255,0.06)',
  },
  infoLabel: {
    color: 'rgba(255,255,255,0.6)',
    fontSize: 14,
  },
  infoValue: {
    color: '#FFF',
    fontSize: 14,
    fontWeight: '600',
  },
  modeInfo: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingVertical: 8,
  },
  dot: {
    width: 10,
    height: 10,
    borderRadius: 5,
  },
});

export default SettingsScreen;
