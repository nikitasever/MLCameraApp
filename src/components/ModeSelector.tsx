import React from 'react';
import { ScrollView, Text, TouchableOpacity, StyleSheet } from 'react-native';
import { DetectionMode, DETECTION_COLORS } from '../types/detection';

interface ModeSelectorProps {
  currentMode: DetectionMode;
  onModeChange: (mode: DetectionMode) => void;
}

const MODES: { key: DetectionMode; label: string }[] = [
  { key: 'smart', label: 'AI Smart' },
  { key: 'objects', label: 'Objects' },
  { key: 'text', label: 'Text' },
  { key: 'faces', label: 'Faces' },
  { key: 'mesh3d', label: '3D Mesh' },
];

const ModeSelector: React.FC<ModeSelectorProps> = ({
  currentMode,
  onModeChange,
}) => {
  return (
    <ScrollView
      horizontal
      showsHorizontalScrollIndicator={false}
      contentContainerStyle={styles.container}
    >
      {MODES.map(({ key, label }) => {
        const isActive = currentMode === key;
        const color = DETECTION_COLORS[key];

        return (
          <TouchableOpacity
            key={key}
            style={[
              styles.button,
              isActive && { backgroundColor: color, borderColor: color },
            ]}
            onPress={() => onModeChange(key)}
            activeOpacity={0.7}
          >
            <Text
              style={[
                styles.label,
                isActive && styles.activeText,
              ]}
            >
              {label}
            </Text>
          </TouchableOpacity>
        );
      })}
    </ScrollView>
  );
};

const styles = StyleSheet.create({
  container: {
    flexDirection: 'row',
    justifyContent: 'center',
    alignItems: 'center',
    gap: 8,
    paddingVertical: 12,
    paddingHorizontal: 16,
  },
  button: {
    alignItems: 'center',
    paddingHorizontal: 18,
    paddingVertical: 10,
    borderRadius: 24,
    borderWidth: 1.5,
    borderColor: 'rgba(255,255,255,0.3)',
    backgroundColor: 'rgba(0,0,0,0.6)',
  },
  label: {
    color: '#FFF',
    fontSize: 13,
    fontWeight: '700',
  },
  activeText: {
    color: '#000',
  },
});

export default ModeSelector;
