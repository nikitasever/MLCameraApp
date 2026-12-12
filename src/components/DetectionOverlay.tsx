import React, { useState } from 'react';
import {
  View,
  Text,
  StyleSheet,
  LayoutChangeEvent,
  TouchableOpacity,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import {
  BoundingBox,
  DetectionResult,
  DETECTION_COLORS,
  DetectedObject,
  DetectedText,
  DetectedFace,
} from '../types/detection';
import { applyTransform, containTransform, coverTransform } from '../utils/boundingBox';

interface DetectionOverlayProps {
  results: DetectionResult | null;
  frameWidth: number;
  frameHeight: number;
  inferenceTime?: number;
  fps?: number;
  mirror?: boolean;
  showStats?: boolean;
  fitMode?: 'cover' | 'contain';
  onTextPress?: (item: DetectedText) => void;
  onObjectPress?: (item: DetectedObject) => void;
}

const DetectionOverlay: React.FC<DetectionOverlayProps> = ({
  results,
  frameWidth,
  frameHeight,
  inferenceTime = 0,
  fps = 0,
  mirror = false,
  showStats = true,
  fitMode = 'cover',
  onTextPress,
  onObjectPress,
}) => {
  const insets = useSafeAreaInsets();
  const [size, setSize] = useState({ width: 0, height: 0 });
  const onLayout = (e: LayoutChangeEvent) => {
    const { width, height } = e.nativeEvent.layout;
    setSize({ width, height });
  };

  if (!results) {
    return <View style={styles.overlay} pointerEvents="none" onLayout={onLayout} />;
  }

  const transform =
    fitMode === 'contain'
      ? containTransform(frameWidth, frameHeight, size.width, size.height)
      : coverTransform(frameWidth, frameHeight, size.width, size.height, mirror);

  const toView = (box: BoundingBox) => applyTransform(box, transform);

  /** Clamp transformed box to viewport; return null if completely outside screen. */
  const visibleBox = (raw: BoundingBox): BoundingBox | null => {
    if (size.width <= 0 || size.height <= 0) return null;
    const p = toView(raw);
    const x1 = Math.max(0, p.x);
    const y1 = Math.max(0, p.y);
    const x2 = Math.min(size.width, p.x + p.width);
    const y2 = Math.min(size.height, p.y + p.height);
    if (x2 - x1 < 8 || y2 - y1 < 8) return null;
    return { x: x1, y: y1, width: x2 - x1, height: y2 - y1 };
  };

  /** Position tag above box normally, or inside top if box touches top edge; right-align near right edge. */
  const tagPositionStyle = (pos: BoundingBox) => {
    const minTop = fitMode === 'cover' ? insets.top + 32 : 28;
    const insideTop = pos.y < minTop;
    const alignRight = pos.x > size.width - 150;
    return {
      top: insideTop ? 4 : -26,
      left: alignRight ? undefined : -1,
      right: alignRight ? -1 : undefined,
    };
  };

  const renderObjects = (items: DetectedObject[], color: string) => {
    const boxed: { item: DetectedObject; pos: BoundingBox }[] = [];
    const plain: DetectedObject[] = [];

    for (const item of items) {
      if (item.boundingBox.width > 0 && item.boundingBox.height > 0) {
        const pos = visibleBox(item.boundingBox);
        if (pos) boxed.push({ item, pos });
      } else {
        plain.push(item);
      }
    }

    return (
      <>
        {boxed.map(({ item, pos }) => {
          const Wrapper = onObjectPress ? TouchableOpacity : View;
          return (
            <Wrapper
              key={item.id}
              activeOpacity={0.7}
              onPress={onObjectPress ? () => onObjectPress(item) : undefined}
              style={[
                styles.box,
                { left: pos.x, top: pos.y, width: pos.width, height: pos.height, borderColor: color },
              ]}
            >
              <View style={[styles.cornerTL, { borderColor: color }]} />
              <View style={[styles.cornerTR, { borderColor: color }]} />
              <View style={[styles.cornerBL, { borderColor: color }]} />
              <View style={[styles.cornerBR, { borderColor: color }]} />
              <View style={[styles.tag, tagPositionStyle(pos), { backgroundColor: 'rgba(0,0,0,0.82)' }]}>
                <Text style={[styles.tagText, { color }]} numberOfLines={1}>
                  {item.label} {Math.round(item.confidence * 100)}%
                </Text>
              </View>
            </Wrapper>
          );
        })}
        {plain.length > 0 && (
          <View style={[styles.labelsContainer, { top: insets.top + 56 }]} pointerEvents="box-none">
            {plain.map((item) => (
              <TouchableOpacity
                key={item.id}
                disabled={!onObjectPress}
                onPress={() => onObjectPress?.(item)}
                style={[styles.labelPill, { borderColor: color }]}
              >
                <Text style={[styles.labelText, { color }]}>
                  {item.label} {Math.round(item.confidence * 100)}%
                </Text>
              </TouchableOpacity>
            ))}
          </View>
        )}
      </>
    );
  };

  const renderTextBox = (item: DetectedText, defaultColor: string) => {
    const pos = visibleBox(item.boundingBox);
    if (!pos) return null;
    const isPlate = item.isLicensePlate;
    const color = isPlate ? DETECTION_COLORS.licensePlate : defaultColor;
    const Wrapper = onTextPress ? TouchableOpacity : View;

    return (
      <Wrapper
        key={item.id}
        activeOpacity={0.7}
        onPress={onTextPress ? () => onTextPress(item) : undefined}
        style={[
          styles.box,
          {
            left: pos.x,
            top: pos.y,
            width: Math.max(pos.width, 24),
            height: Math.max(pos.height, 20),
            borderColor: color,
          },
        ]}
      >
        <View style={[styles.cornerTL, { borderColor: color }]} />
        <View style={[styles.cornerTR, { borderColor: color }]} />
        <View style={[styles.cornerBL, { borderColor: color }]} />
        <View style={[styles.cornerBR, { borderColor: color }]} />

        <View
          style={[
            styles.tag,
            tagPositionStyle(pos),
            { backgroundColor: isPlate ? color : 'rgba(0,0,0,0.84)' },
          ]}
        >
          <Text style={[styles.tagText, { color: isPlate ? '#FFF' : color }]} numberOfLines={1}>
            {isPlate ? `LP: ${item.text}` : item.text}
          </Text>
        </View>
      </Wrapper>
    );
  };

  const renderFaceBox = (item: DetectedFace, color: string) => {
    const pos = visibleBox(item.boundingBox);
    if (!pos) return null;

    const parts: string[] = ['Face'];
    if (item.smilingProbability != null) {
      const pct = Math.round(item.smilingProbability * 100);
      if (pct >= 55) parts.push(`Smile ${pct}%`);
    }
    if (item.leftEyeOpenProbability != null && item.rightEyeOpenProbability != null) {
      const avg = (item.leftEyeOpenProbability + item.rightEyeOpenProbability) / 2;
      if (avg < 0.35) parts.push('Eyes closed');
    }
    if (item.headEulerAngleY != null && Math.abs(item.headEulerAngleY) > 22) {
      parts.push(item.headEulerAngleY > 0 ? 'Turned L' : 'Turned R');
    }

    const placeTagInside = pos.y + pos.height > size.height - 32;

    return (
      <View
        key={item.id}
        pointerEvents="none"
        style={[styles.box, { left: pos.x, top: pos.y, width: pos.width, height: pos.height, borderColor: color }]}
      >
        <View style={[styles.cornerTL, { borderColor: color }]} />
        <View style={[styles.cornerTR, { borderColor: color }]} />
        <View style={[styles.cornerBL, { borderColor: color }]} />
        <View style={[styles.cornerBR, { borderColor: color }]} />

        <View
          style={[
            styles.faceTag,
            placeTagInside ? { bottom: 4 } : { bottom: -26 },
            { backgroundColor: 'rgba(0,0,0,0.82)' },
          ]}
        >
          <Text style={[styles.tagText, { color }]}>{parts.join(' \u00B7 ')}</Text>
        </View>
      </View>
    );
  };

  const countVisible = (boxes: BoundingBox[]) =>
    boxes.filter((b) => (b.width <= 0 || b.height <= 0 ? true : visibleBox(b) !== null)).length;

  const visibleCount =
    results.mode === 'smart'
      ? countVisible(results.objects.map((o) => o.boundingBox)) +
        countVisible(results.texts.map((t) => t.boundingBox)) +
        countVisible(results.faces.map((f) => f.boundingBox))
      : countVisible(results.items.map((i) => i.boundingBox));

  const renderContent = () => {
    if (results.mode === 'objects') {
      return renderObjects(results.items, DETECTION_COLORS.objects);
    }
    if (results.mode === 'text') {
      return results.items.map((item) => renderTextBox(item, DETECTION_COLORS.text));
    }
    if (results.mode === 'faces') {
      return results.items.map((item) => renderFaceBox(item, DETECTION_COLORS.faces));
    }
    if (results.mode === 'smart') {
      return (
        <>
          {results.objects.length > 0 && renderObjects(results.objects, DETECTION_COLORS.objects)}
          {results.texts.map((item) => renderTextBox(item, DETECTION_COLORS.text))}
          {results.faces.map((item) => renderFaceBox(item, DETECTION_COLORS.faces))}
        </>
      );
    }
    return null;
  };

  const isInteractive = Boolean(onTextPress || onObjectPress);

  return (
    <View
      style={styles.overlay}
      pointerEvents={isInteractive ? 'box-none' : 'none'}
      onLayout={onLayout}
    >
      {size.width > 0 && renderContent()}

      {showStats && (
        <View style={[styles.statsContainer, { top: insets.top + 12 }]} pointerEvents="none">
          <Text style={styles.statsText}>
            {fps > 0 ? `${fps} FPS` : '...'} | {inferenceTime}ms | {visibleCount} found
          </Text>
        </View>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  overlay: {
    ...StyleSheet.absoluteFillObject,
  },
  box: {
    position: 'absolute',
    borderWidth: 1.5,
    borderRadius: 4,
  },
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
  tag: {
    position: 'absolute',
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
    maxWidth: 210,
  },
  faceTag: {
    position: 'absolute',
    left: -1,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
  },
  tagText: {
    fontSize: 12,
    fontWeight: '700',
  },
  labelsContainer: {
    position: 'absolute',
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
    backgroundColor: 'rgba(0,0,0,0.65)',
  },
  labelText: {
    fontSize: 13,
    fontWeight: '700',
  },
  statsContainer: {
    position: 'absolute',
    left: 16,
    backgroundColor: 'rgba(0,0,0,0.72)',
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
