import React, { useState } from 'react';
import {
  View,
  Text,
  StyleSheet,
  Switch,
  ScrollView,
} from 'react-native';
import Slider from '@react-native-community/slider';
import { DetectionMode, DETECTION_COLORS } from '../types/detection';

interface SettingsScreenProps {
  confidenceThreshold?: number;
  onConfidenceChange?: (value: number) => void;
}

const SettingsScreen: React.FC<SettingsScreenProps> = () => {
  const [confidence, setConfidence] = useState(0.5);
  const [maxResults, setMaxResults] = useState(10);
  const [showFps, setShowFps] = useState(true);
  const [enableTracking, setEnableTracking] = useState(true);

  return (
    <ScrollView style={styles.container}>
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
            onValueChange={setMaxResults}
            minimumTrackTintColor="#FFD700"
            maximumTrackTintColor="rgba(255,255,255,0.2)"
            thumbTintColor="#FFD700"
          />
        </View>
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Display</Text>

        <View style={styles.switchRow}>
          <Text style={styles.label}>Show FPS Counter</Text>
          <Switch
            value={showFps}
            onValueChange={setShowFps}
            trackColor={{ true: '#00FF88', false: 'rgba(255,255,255,0.2)' }}
            thumbColor="#FFF"
          />
        </View>

        <View style={styles.switchRow}>
          <Text style={styles.label}>Object Tracking</Text>
          <Switch
            value={enableTracking}
            onValueChange={setEnableTracking}
            trackColor={{ true: '#00FF88', false: 'rgba(255,255,255,0.2)' }}
            thumbColor="#FFF"
          />
        </View>
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Model Info</Text>
        <InfoRow label="Object Detection" value="ML Kit Image Labeling" />
        <InfoRow label="Text Recognition" value="ML Kit OCR" />
        <InfoRow label="Face Detection" value="ML Kit Face" />
        <InfoRow label="License Plates" value="Pattern matching" />
        <InfoRow label="Age/Gender" value="Heuristic (face geometry)" />
        <InfoRow label="Runtime" value="On-device (no internet)" />
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Detection Modes</Text>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.smart }]} />
          <Text style={styles.label}>Smart — all detectors combined</Text>
        </View>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.objects }]} />
          <Text style={styles.label}>Objects — scene labels</Text>
        </View>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.text }]} />
          <Text style={styles.label}>Text — OCR + license plates</Text>
        </View>
        <View style={styles.modeInfo}>
          <View style={[styles.dot, { backgroundColor: DETECTION_COLORS.faces }]} />
          <Text style={styles.label}>Faces — gender, age, expression</Text>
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
    paddingTop: 60,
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
