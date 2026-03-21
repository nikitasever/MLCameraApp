import React from 'react';
import { View, Text, StyleSheet } from 'react-native';

interface ObjectLabelProps {
  label: string;
  confidence: number;
  color: string;
}

const ObjectLabel: React.FC<ObjectLabelProps> = ({ label, confidence, color }) => {
  const percent = Math.round(confidence * 100);

  return (
    <View style={[styles.container, { backgroundColor: color }]}>
      <Text style={styles.label}>{label}</Text>
      <Text style={styles.confidence}>{percent}%</Text>
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    position: 'absolute',
    top: -24,
    left: 0,
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 4,
    gap: 4,
  },
  label: {
    color: '#000',
    fontSize: 11,
    fontWeight: '700',
  },
  confidence: {
    color: '#000',
    fontSize: 10,
    fontWeight: '500',
    opacity: 0.7,
  },
});

export default ObjectLabel;
