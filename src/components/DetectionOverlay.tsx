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
  Point2D,
  PupilData,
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
  showFaceMesh?: boolean;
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
  showFaceMesh = true,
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

  const toViewPoint = (pt: Point2D): Point2D => {
    const x = transform.mirror ? transform.frameWidth - pt.x : pt.x;
    return {
      x: x * transform.scale + transform.offsetX,
      y: pt.y * transform.scale + transform.offsetY,
    };
  };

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

  const tagPositionStyle = (pos: BoundingBox) => {
    const minTop = fitMode === 'cover' ? insets.top + 32 : 28;
    const insideTop = pos.y < minTop;
    const alignRight = pos.x > size.width - 160;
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

  const renderContourDots = (pts: Point2D[] | undefined, color: string, keyPrefix: string, dotSize = 3.5) => {
    if (!pts || pts.length === 0) return null;
    const half = dotSize / 2;
    return pts.map((pt, idx) => {
      const vp = toViewPoint(pt);
      if (vp.x < 0 || vp.x > size.width || vp.y < 0 || vp.y > size.height) return null;
      return (
        <View
          key={`${keyPrefix}_${idx}`}
          pointerEvents="none"
          style={[
            styles.meshDot,
            {
              left: vp.x - half,
              top: vp.y - half,
              width: dotSize,
              height: dotSize,
              borderRadius: half,
              backgroundColor: color,
            },
          ]}
        />
      );
    });
  };

  const renderPupilReticle = (pupil: PupilData | undefined, key: string) => {
    if (!pupil) return null;
    const vp = toViewPoint(pupil);
    if (vp.x < 0 || vp.x > size.width || vp.y < 0 || vp.y > size.height) return null;
    const r = Math.max(7, Math.min(18, pupil.radius * transform.scale * 1.15));
    return (
      <View
        key={key}
        pointerEvents="none"
        style={[
          styles.pupilRing,
          {
            left: vp.x - r,
            top: vp.y - r,
            width: r * 2,
            height: r * 2,
            borderRadius: r,
          },
        ]}
      >
        <View style={styles.pupilCrossH} />
        <View style={styles.pupilCrossV} />
        <View style={styles.pupilCenter} />
      </View>
    );
  };

  const renderFaceBox = (item: DetectedFace, color: string) => {
    const pos = visibleBox(item.boundingBox);
    if (!pos) return null;

    const headerParts: string[] = [];
    if (item.estimatedGender) headerParts.push(item.estimatedGender);
    if (item.estimatedAge != null) headerParts.push(`~${item.estimatedAge}y`);
    if (item.expression && item.expression !== 'Neutral') {
      headerParts.push(item.expression);
    } else if (headerParts.length === 0) {
      headerParts.push('Face');
    }

    const subParts: string[] = [];
    if (item.leftEyeOpenProbability != null && item.rightEyeOpenProbability != null) {
      const l = Math.round(item.leftEyeOpenProbability * 100);
      const r = Math.round(item.rightEyeOpenProbability * 100);
      subParts.push(`Eyes ${l}%/${r}%`);
    }
    if (item.gazeDirection && item.gazeDirection !== 'Unknown') {
      const gaze =
        mirror && item.gazeDirection === 'Left'
          ? 'Right'
          : mirror && item.gazeDirection === 'Right'
            ? 'Left'
            : item.gazeDirection;
      subParts.push(`Gaze: ${gaze}`);
    }

    const placeBottomInside = pos.y + pos.height > size.height - 34;

    return (
      <React.Fragment key={item.id}>
        {/* Neon Face Mesh + Pupil Reticles */}
        {showFaceMesh && item.contours && (
          <>
            {renderContourDots(item.contours.face, 'rgba(255, 107, 157, 0.72)', `${item.id}_f`, 3)}
            {renderContourDots(item.contours.leftEyebrow, '#00BFFF', `${item.id}_lb`, 3.5)}
            {renderContourDots(item.contours.rightEyebrow, '#00BFFF', `${item.id}_rb`, 3.5)}
            {renderContourDots(item.contours.leftEye, '#00F0FF', `${item.id}_le`, 3.5)}
            {renderContourDots(item.contours.rightEye, '#00F0FF', `${item.id}_re`, 3.5)}
            {renderContourDots(item.contours.nose, '#00FF88', `${item.id}_n`, 3.5)}
            {renderContourDots(item.contours.upperLip, '#FFD700', `${item.id}_ul`, 3.2)}
            {renderContourDots(item.contours.lowerLip, '#FFD700', `${item.id}_ll`, 3.2)}
          </>
        )}
        {showFaceMesh && renderPupilReticle(item.leftPupil, `${item.id}_lp`)}
        {showFaceMesh && renderPupilReticle(item.rightPupil, `${item.id}_rp`)}

        {/* Face Bounding Box */}
        <View
          pointerEvents="none"
          style={[styles.box, { left: pos.x, top: pos.y, width: pos.width, height: pos.height, borderColor: color }]}
        >
          <View style={[styles.cornerTL, { borderColor: color }]} />
          <View style={[styles.cornerTR, { borderColor: color }]} />
          <View style={[styles.cornerBL, { borderColor: color }]} />
          <View style={[styles.cornerBR, { borderColor: color }]} />

          <View style={[styles.tag, tagPositionStyle(pos), { backgroundColor: 'rgba(0,0,0,0.84)' }]}>
            <Text style={[styles.tagText, { color }]} numberOfLines={1}>
              {headerParts.join(' · ')}
            </Text>
          </View>

          {subParts.length > 0 && (
            <View
              style={[
                styles.faceTag,
                placeBottomInside ? { bottom: 4 } : { bottom: -26 },
                { backgroundColor: 'rgba(0,0,0,0.82)' },
              ]}
            >
              <Text style={[styles.subTagText, { color: '#00F0FF' }]} numberOfLines={1}>
                {subParts.join(' · ')}
              </Text>
            </View>
          )}
        </View>
      </React.Fragment>
    );
  };

  const countVisible = (boxes: BoundingBox[]) =>
    boxes.filter((b) => (b.width <= 0 || b.height <= 0 ? true : visibleBox(b) !== null)).length;

  const visibleCount =
    results.mode === 'smart'
      ? countVisible(results.objects.map((o) => o.boundingBox)) +
        countVisible(results.texts.map((t) => t.boundingBox)) +
        countVisible(results.faces.map((f) => f.boundingBox))
      : results.mode === 'mesh3d'
        ? results.mesh
          ? results.mesh.landmarkCount
          : 0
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
    if (results.mode === 'mesh3d') {
      return null; // Rendered by native 60fps FaceMesh3DCanvas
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
            {fps > 0 ? `${fps} FPS` : '...'} | {inferenceTime}ms |{' '}
            {results.mode === 'mesh3d'
              ? results.mesh
                ? `${visibleCount} 3D pts`
                : 'No face'
              : `${visibleCount} found`}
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
    maxWidth: 230,
  },
  faceTag: {
    position: 'absolute',
    left: -1,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
    maxWidth: 230,
  },
  tagText: {
    fontSize: 12,
    fontWeight: '700',
  },
  subTagText: {
    fontSize: 11,
    fontWeight: '700',
  },
  meshDot: {
    position: 'absolute',
  },
  pupilRing: {
    position: 'absolute',
    borderWidth: 1.5,
    borderColor: '#00F0FF',
    alignItems: 'center',
    justifyContent: 'center',
  },
  pupilCrossH: {
    position: 'absolute',
    width: '130%',
    height: 1,
    backgroundColor: 'rgba(0, 240, 255, 0.7)',
  },
  pupilCrossV: {
    position: 'absolute',
    height: '130%',
    width: 1,
    backgroundColor: 'rgba(0, 240, 255, 0.7)',
  },
  pupilCenter: {
    width: 3,
    height: 3,
    borderRadius: 1.5,
    backgroundColor: '#FFF',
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
