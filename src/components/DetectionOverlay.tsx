import React from 'react';
import { View, Text, StyleSheet, Dimensions } from 'react-native';
import {
  DetectionResult,
  DETECTION_COLORS,
  DetectedObject,
  DetectedText,
  DetectedFace,
} from '../types/detection';
import { calculateOverlayPosition } from '../utils/boundingBox';

interface DetectionOverlayProps {
  results: DetectionResult | null;
  frameWidth: number;
  frameHeight: number;
  inferenceTime: number;
  fps: number;
}

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get('window');

const DetectionOverlay: React.FC<DetectionOverlayProps> = ({
  results,
  frameWidth,
  frameHeight,
  inferenceTime,
  fps,
}) => {
  if (!results) return null;

  // ── Object labels (no bounding boxes from ML Kit) ──
  const renderObjectLabels = (items: DetectedObject[], color: string) => (
    <View style={styles.labelsContainer}>
      {items.map((item) => (
        <View key={item.id} style={[styles.labelPill, { borderColor: color }]}>
          <Text style={[styles.labelText, { color }]}>
            {item.label} {Math.round(item.confidence * 100)}%
          </Text>
        </View>
      ))}
    </View>
  );

  // ── Text box with license plate highlight ──
  const renderTextBox = (item: DetectedText, defaultColor: string) => {
    const pos = calculateOverlayPosition(
      item.boundingBox, frameWidth, frameHeight, SCREEN_WIDTH, SCREEN_HEIGHT,
    );
    const isPlate = item.isLicensePlate;
    const color = isPlate ? DETECTION_COLORS.licensePlate : defaultColor;

    return (
      <View key={item.id} style={[styles.box, { left: pos.x, top: pos.y, width: pos.width, height: pos.height, borderColor: color }]}>
        <View style={[styles.cornerTL, { borderColor: color }]} />
        <View style={[styles.cornerTR, { borderColor: color }]} />
        <View style={[styles.cornerBL, { borderColor: color }]} />
        <View style={[styles.cornerBR, { borderColor: color }]} />

        <View style={[styles.tag, { backgroundColor: isPlate ? color : 'rgba(0,0,0,0.75)' }]}>
          <Text style={[styles.tagText, { color: isPlate ? '#FFF' : color }]} numberOfLines={1}>
            {isPlate ? `LP: ${item.text}` : item.text}
          </Text>
        </View>
      </View>
    );
  };

  // ── Face box with gender, age, smile ──
  const renderFaceBox = (item: DetectedFace, color: string) => {
    const pos = calculateOverlayPosition(
      item.boundingBox, frameWidth, frameHeight, SCREEN_WIDTH, SCREEN_HEIGHT,
    );

    const parts: string[] = [];
    if (item.estimatedGender) parts.push(item.estimatedGender);
    if (item.estimatedAge) parts.push(item.estimatedAge);
    if (item.smilingProbability != null) {
      const pct = Math.round(item.smilingProbability * 100);
      if (pct > 60) parts.push('Smiling');
    }
    if (item.leftEyeOpenProbability != null && item.rightEyeOpenProbability != null) {
      const avg = (item.leftEyeOpenProbability + item.rightEyeOpenProbability) / 2;
      if (avg < 0.3) parts.push('Eyes closed');
    }

    return (
      <View key={item.id} style={[styles.box, { left: pos.x, top: pos.y, width: pos.width, height: pos.height, borderColor: color }]}>
        <View style={[styles.cornerTL, { borderColor: color }]} />
        <View style={[styles.cornerTR, { borderColor: color }]} />
        <View style={[styles.cornerBL, { borderColor: color }]} />
        <View style={[styles.cornerBR, { borderColor: color }]} />

        {parts.length > 0 && (
          <View style={[styles.faceTag, { backgroundColor: 'rgba(0,0,0,0.75)' }]}>
            <Text style={[styles.tagText, { color }]}>{parts.join(' \u00B7 ')}</Text>
          </View>
        )}
      </View>
    );
  };

  // ── Render per mode ──
  const renderContent = () => {
    if (results.mode === 'objects') {
      return renderObjectLabels(results.items, DETECTION_COLORS.objects);
    }

    if (results.mode === 'text') {
      return results.items.map((item) =>
        renderTextBox(item, DETECTION_COLORS.text),
      );
    }

    if (results.mode === 'faces') {
      return results.items.map((item) =>
        renderFaceBox(item, DETECTION_COLORS.faces),
      );
    }

    if (results.mode === 'smart') {
      return (
        <>
          {results.objects.length > 0 &&
            renderObjectLabels(results.objects, DETECTION_COLORS.objects)}
          {results.texts.map((item) =>
            renderTextBox(item, DETECTION_COLORS.text),
          )}
          {results.faces.map((item) =>
            renderFaceBox(item, DETECTION_COLORS.faces),
          )}
        </>
      );
    }

    return null;
  };

  const totalCount =
    results.mode === 'smart'
      ? results.objects.length + results.texts.length + results.faces.length
      : (results as any).items?.length ?? 0;

  return (
    <View style={styles.overlay} pointerEvents="none">
      {renderContent()}

      <View style={styles.statsContainer}>
        <Text style={styles.statsText}>
          {fps} FPS | {inferenceTime}ms | {totalCount} found
        </Text>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  overlay: {
    ...StyleSheet.absoluteFillObject,
  },
  // ── Bounding box ──
  box: {
    position: 'absolute',
    borderWidth: 1.5,
    borderRadius: 4,
  },
  // ── Corner marks ──
  cornerTL: {
    position: 'absolute', top: -2, left: -2,
    width: 12, height: 12,
    borderTopWidth: 3, borderLeftWidth: 3, borderRadius: 2,
  },
  cornerTR: {
    position: 'absolute', top: -2, right: -2,
    width: 12, height: 12,
    borderTopWidth: 3, borderRightWidth: 3, borderRadius: 2,
  },
  cornerBL: {
    position: 'absolute', bottom: -2, left: -2,
    width: 12, height: 12,
    borderBottomWidth: 3, borderLeftWidth: 3, borderRadius: 2,
  },
  cornerBR: {
    position: 'absolute', bottom: -2, right: -2,
    width: 12, height: 12,
    borderBottomWidth: 3, borderRightWidth: 3, borderRadius: 2,
  },
  // ── Tags ──
  tag: {
    position: 'absolute',
    top: -26,
    left: -1,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
  },
  faceTag: {
    position: 'absolute',
    bottom: -26,
    left: -1,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
  },
  tagText: {
    fontSize: 12,
    fontWeight: '700',
  },
  // ── Object label pills ──
  labelsContainer: {
    position: 'absolute',
    top: 100,
    left: 16,
    right: 16,
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  labelPill: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 16,
    borderWidth: 2,
    backgroundColor: 'rgba(0,0,0,0.6)',
  },
  labelText: {
    fontSize: 13,
    fontWeight: '700',
  },
  // ── Stats ──
  statsContainer: {
    position: 'absolute',
    top: 50,
    left: 16,
    backgroundColor: 'rgba(0,0,0,0.7)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
  },
  statsText: {
    color: '#FFF',
    fontSize: 13,
    fontWeight: '600',
  },
});

export default DetectionOverlay;
