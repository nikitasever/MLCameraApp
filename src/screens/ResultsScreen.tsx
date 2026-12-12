import React, { useState, useCallback, useEffect, useMemo } from 'react';
import {
  View,
  Text,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  Image,
  Alert,
  Linking,
  ActivityIndicator,
} from 'react-native';
import { useRoute } from '@react-navigation/native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { launchImageLibrary } from 'react-native-image-picker';
import DetectionOverlay from '../components/DetectionOverlay';
import FaceMesh3DCanvas from '../components/FaceMesh3DCanvas';
import Face3DStudioModal from '../components/Face3DStudioModal';
import { detectObjects } from '../ml/ObjectDetector';
import { recognizeText } from '../ml/TextRecognizer';
import { detectFaces } from '../ml/FaceDetector';
import { analyzeFace3D, topActiveBlendshapes } from '../ml/FaceMesh3D';
import { useAppSettings } from '../context/SettingsContext';
import { useHistory } from '../context/HistoryContext';
import {
  BoundingBox,
  DetectedObject,
  DetectedText,
  DetectedFace,
  DetectionMode,
  DetectionResult,
  DETECTION_COLORS,
} from '../types/detection';
import {
  censorAndSaveImage,
  copyToClipboard,
  detectActionableLink,
  getImageSize,
} from '../utils/ImageTools';

type ListRow =
  | { kind: 'object'; id: string; item: DetectedObject }
  | { kind: 'text'; id: string; item: DetectedText }
  | { kind: 'face'; id: string; item: DetectedFace }
  | { kind: 'muscle'; id: string; label: string; score: number };

const MODES: { key: DetectionMode; label: string; color: string }[] = [
  { key: 'smart', label: 'All', color: DETECTION_COLORS.smart },
  { key: 'objects', label: 'Objects', color: DETECTION_COLORS.objects },
  { key: 'text', label: 'OCR', color: DETECTION_COLORS.text },
  { key: 'faces', label: 'Faces', color: DETECTION_COLORS.faces },
  { key: 'mesh3d', label: '3D', color: DETECTION_COLORS.mesh3d },
];

const ResultsScreen: React.FC = () => {
  const insets = useSafeAreaInsets();
  const route = useRoute<any>();
  const { confidenceThreshold, maxResults, showFaceMesh } = useAppSettings();
  const { addEntry } = useHistory();

  const [imageUri, setImageUri] = useState<string | null>(null);
  const [displayUri, setDisplayUri] = useState<string | null>(null);
  const [imageDims, setImageDims] = useState({ width: 1080, height: 1920 });
  const [mode, setMode] = useState<DetectionMode>('smart');
  const [detection, setDetection] = useState<DetectionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [censoring, setCensoring] = useState(false);
  const [censorStyle, setCensorStyle] = useState<'blur' | 'pixel'>('blur');
  const [showBoxes, setShowBoxes] = useState(true);
  const [studioOpen, setStudioOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 2400);
  }, []);

  const analyzeUri = useCallback(
    async (uri: string, targetMode: DetectionMode) => {
      setLoading(true);
      setImageUri(uri);
      setDisplayUri(uri);
      setMode(targetMode);
      setShowBoxes(true);
      try {
        const dims = await getImageSize(uri).catch(() => ({ width: 1080, height: 1920 }));
        setImageDims(dims);

        let res: DetectionResult;
        if (targetMode === 'objects') {
          const items = await detectObjects(uri, confidenceThreshold, maxResults);
          res = { mode: 'objects', items };
        } else if (targetMode === 'text') {
          const items = await recognizeText(uri);
          items.filter((t) => t.isLicensePlate).forEach((p) => addEntry('plate', p.text, 'analyze'));
          res = { mode: 'text', items };
        } else if (targetMode === 'faces') {
          const items = await detectFaces(uri);
          res = { mode: 'faces', items };
        } else if (targetMode === 'mesh3d') {
          const mesh = await analyzeFace3D(uri);
          res = { mode: 'mesh3d', mesh };
        } else {
          const [objects, texts, faces] = await Promise.all([
            detectObjects(uri, confidenceThreshold, maxResults).catch(() => []),
            recognizeText(uri).catch(() => []),
            detectFaces(uri).catch(() => []),
          ]);
          texts.filter((t) => t.isLicensePlate).forEach((p) => addEntry('plate', p.text, 'analyze'));
          res = { mode: 'smart', objects, texts, faces };
        }
        setDetection(res);
      } catch (err) {
        Alert.alert('Error', `Analysis failed: ${err}`);
      } finally {
        setLoading(false);
      }
    },
    [confidenceThreshold, maxResults, addEntry],
  );

  // Receive photo captured directly from CameraScreen
  const capturedUri: string | undefined = route.params?.capturedUri;
  const initialMode: DetectionMode | undefined = route.params?.initialMode;
  useEffect(() => {
    if (capturedUri) {
      analyzeUri(capturedUri, initialMode ?? 'smart');
    }
  }, [capturedUri, initialMode, analyzeUri]);

  const pickPhoto = useCallback(
    async (targetMode?: DetectionMode) => {
      try {
        const response = await launchImageLibrary({
          mediaType: 'photo',
          quality: 1,
        });
        if (response.didCancel || !response.assets?.[0]?.uri) return;
        await analyzeUri(response.assets[0].uri, targetMode ?? mode);
      } catch (err) {
        Alert.alert('Error', `Could not open gallery: ${err}`);
      }
    },
    [analyzeUri, mode],
  );

  const rows: ListRow[] = useMemo(() => {
    if (!detection) return [];
    if (detection.mode === 'objects') {
      return detection.items.map((item) => ({ kind: 'object', id: item.id, item }));
    }
    if (detection.mode === 'text') {
      return detection.items.map((item) => ({ kind: 'text', id: item.id, item }));
    }
    if (detection.mode === 'faces') {
      return detection.items.map((item) => ({ kind: 'face', id: item.id, item }));
    }
    if (detection.mode === 'mesh3d') {
      if (!detection.mesh) return [];
      return topActiveBlendshapes(detection.mesh.blendshapes, 12, 0.05).map((m) => ({
        kind: 'muscle',
        id: m.key,
        label: m.label,
        score: m.score,
      }));
    }
    return [
      ...detection.texts.map((item): ListRow => ({ kind: 'text', id: item.id, item })),
      ...detection.faces.map((item): ListRow => ({ kind: 'face', id: item.id, item })),
      ...detection.objects.map((item): ListRow => ({ kind: 'object', id: item.id, item })),
    ];
  }, [detection]);

  const allTexts: DetectedText[] = useMemo(() => {
    if (!detection) return [];
    if (detection.mode === 'text') return detection.items;
    if (detection.mode === 'smart') return detection.texts;
    return [];
  }, [detection]);

  const handleCopyText = useCallback(
    (item: DetectedText) => {
      copyToClipboard(item.text);
      addEntry(item.isLicensePlate ? 'plate' : 'text', item.text, 'analyze');
      showToast(`Copied: ${item.text.slice(0, 32)}`);
    },
    [addEntry, showToast],
  );

  const handleCopyObject = useCallback(
    (item: DetectedObject) => {
      copyToClipboard(item.label);
      addEntry('object', `${item.label} (${Math.round(item.confidence * 100)}%)`, 'analyze');
      showToast(`Copied: ${item.label}`);
    },
    [addEntry, showToast],
  );

  const handleCopyAllTexts = useCallback(() => {
    if (allTexts.length === 0) return;
    const joined = allTexts.map((t) => t.text).join('\n');
    copyToClipboard(joined);
    addEntry('text', joined, 'analyze');
    showToast(`Copied ${allTexts.length} line(s)`);
  }, [allTexts, addEntry, showToast]);

  // Privacy Blur: detects ALL faces (multi-face mode) & license plates and saves to Gallery
  const handlePrivacyBlur = useCallback(async () => {
    if (!imageUri || censoring) return;
    setCensoring(true);
    try {
      const [faces, texts] = await Promise.all([
        detectFaces(imageUri, false).catch(() => []),
        recognizeText(imageUri).catch(() => []),
      ]);
      const plates = texts.filter((t) => t.isLicensePlate);
      const faceCount = faces.length;
      const plateCount = plates.length;
      const boxes: BoundingBox[] = [
        ...faces.map((f) => f.boundingBox),
        ...plates.map((p) => p.boundingBox),
      ];

      if (boxes.length === 0) {
        Alert.alert('Nothing to blur', 'No faces or license plates were detected on this photo.');
        return;
      }

      const saved = await censorAndSaveImage(imageUri, boxes, censorStyle);
      setDisplayUri(saved.uri);
      setShowBoxes(false);
      showToast(
        `Saved to Pictures/MLCamera (${faceCount} face, ${plateCount} plate)`,
      );
    } catch (err) {
      Alert.alert('Privacy Blur Error', `${err}`);
    } finally {
      setCensoring(false);
    }
  }, [imageUri, censoring, censorStyle, showToast]);

  const renderItem = ({ item: row }: { item: ListRow }) => {
    if (row.kind === 'object') {
      const obj = row.item;
      return (
        <TouchableOpacity
          style={styles.resultItem}
          activeOpacity={0.75}
          onPress={() => handleCopyObject(obj)}
        >
          <Text style={[styles.resultLabel, { color: DETECTION_COLORS.objects }]}>Object</Text>
          <Text style={styles.resultValue}>
            {obj.label} ({Math.round(obj.confidence * 100)}%)
          </Text>
          <Text style={styles.copyHint}>Copy</Text>
        </TouchableOpacity>
      );
    }
    if (row.kind === 'text') {
      const txt = row.item;
      const link = detectActionableLink(txt.text);
      return (
        <TouchableOpacity
          style={styles.resultItem}
          activeOpacity={0.75}
          onPress={() => handleCopyText(txt)}
        >
          <Text
            style={[
              styles.resultLabel,
              { color: txt.isLicensePlate ? DETECTION_COLORS.licensePlate : DETECTION_COLORS.text },
            ]}
          >
            {txt.isLicensePlate ? 'Plate' : 'Text'}
          </Text>
          <Text style={styles.resultValue}>{txt.text}</Text>
          {link ? (
            <TouchableOpacity
              style={styles.openBtn}
              onPress={() => Linking.openURL(link.href).catch(() => {})}
            >
              <Text style={styles.openBtnText}>
                {link.type === 'url' ? 'Open' : link.type === 'phone' ? 'Call' : 'Mail'}
              </Text>
            </TouchableOpacity>
          ) : (
            <Text style={styles.copyHint}>Copy</Text>
          )}
        </TouchableOpacity>
      );
    }
    if (row.kind === 'muscle') {
      const pct = Math.round(row.score * 100);
      return (
        <View style={styles.resultItem}>
          <Text style={[styles.resultLabel, { color: DETECTION_COLORS.mesh3d }]}>Muscle</Text>
          <Text style={styles.resultValue}>{row.label}</Text>
          <Text style={[styles.copyHint, { color: '#00F0FF', fontSize: 13 }]}>{pct}%</Text>
        </View>
      );
    }
    const face = row.item;
    const headline: string[] = [];
    if (face.estimatedGender) {
      const conf = face.genderConfidence != null ? ` (${Math.round(face.genderConfidence * 100)}%)` : '';
      headline.push(`${face.estimatedGender}${conf}`);
    }
    if (face.estimatedAge != null) headline.push(`~${face.estimatedAge} yrs`);
    if (face.faceShape) headline.push(face.faceShape);

    const details: string[] = [];
    if (face.expression) details.push(`Expr: ${face.expression}`);
    if (face.smilingProbability != null) {
      details.push(`Smile ${Math.round(face.smilingProbability * 100)}%`);
    }
    if (face.leftEyeOpenProbability != null && face.rightEyeOpenProbability != null) {
      details.push(
        `Eyes L:${Math.round(face.leftEyeOpenProbability * 100)}% R:${Math.round(face.rightEyeOpenProbability * 100)}%`,
      );
    }
    if (face.gazeDirection && face.gazeDirection !== 'Unknown') {
      details.push(`Gaze: ${face.gazeDirection}`);
    }
    if (face.mouthOpenRatio != null) {
      details.push(`Mouth: ${Math.round(face.mouthOpenRatio * 100)}%`);
    }
    if (face.symmetryScore != null) {
      details.push(`Symmetry: ${face.symmetryScore}%`);
    }
    if (face.attentionScore != null) {
      details.push(`Focus: ${face.attentionScore}%`);
    }
    if (face.headEulerAngleY != null) {
      details.push(
        `3D Y${Math.round(face.headEulerAngleY)}° P${Math.round(face.headEulerAngleX ?? 0)}° R${Math.round(face.headEulerAngleZ ?? 0)}°`,
      );
    }

    const summaryText = [...headline, ...details].join(' · ');

    return (
      <TouchableOpacity
        style={styles.faceCard}
        activeOpacity={0.75}
        onPress={() => {
          copyToClipboard(summaryText);
          showToast('Copied face biometrics');
        }}
      >
        <View style={styles.faceCardTop}>
          <Text style={[styles.resultLabel, { color: DETECTION_COLORS.faces }]}>Face</Text>
          <Text style={styles.faceHeadline}>
            {headline.length > 0 ? headline.join(' · ') : 'Detected'}
          </Text>
          <Text style={styles.copyHint}>Copy</Text>
        </View>
        {details.length > 0 && (
          <Text style={styles.faceDetails}>{details.join(' · ')}</Text>
        )}
      </TouchableOpacity>
    );
  };

  return (
    <View style={[styles.container, { paddingTop: insets.top + 14 }]}>
      <View style={styles.headerRow}>
        <View>
          <Text style={styles.title}>Analyze</Text>
          <Text style={styles.subtitle}>Boxes, tap-to-copy & Privacy Blur</Text>
        </View>
        <TouchableOpacity
          style={styles.pickButton}
          onPress={() => pickPhoto()}
          disabled={loading}
        >
          <Text style={styles.pickButtonText}>Pick Photo</Text>
        </TouchableOpacity>
      </View>

      {/* Mode switcher — re-analyzes current photo or opens gallery if none */}
      <View style={styles.modeRow}>
        {MODES.map((m) => {
          const active = mode === m.key;
          return (
            <TouchableOpacity
              key={m.key}
              style={[
                styles.modeChip,
                active && { backgroundColor: m.color, borderColor: m.color },
              ]}
              disabled={loading}
              onPress={() => {
                if (imageUri) {
                  analyzeUri(imageUri, m.key);
                } else {
                  pickPhoto(m.key);
                }
              }}
            >
              <Text style={[styles.modeChipText, active && { color: '#000' }]}>
                {m.label}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>

      {loading && (
        <View style={styles.loadingRow}>
          <ActivityIndicator color="#00FF88" size="small" />
          <Text style={styles.loadingText}>Analyzing...</Text>
        </View>
      )}

      {displayUri ? (
        <>
          <View style={styles.previewWrap}>
            <Image
              source={{ uri: displayUri }}
              style={StyleSheet.absoluteFill}
              resizeMode="contain"
            />
            {showBoxes && detection && detection.mode === 'mesh3d' && detection.mesh && (
              <View style={StyleSheet.absoluteFill} pointerEvents="none">
                <FaceMesh3DCanvas
                  style={StyleSheet.absoluteFill}
                  landmarks={detection.mesh.landmarks}
                  mode="overlay"
                  fitMode="contain"
                  frameWidth={detection.mesh.imageWidth}
                  frameHeight={detection.mesh.imageHeight}
                />
              </View>
            )}
            {showBoxes && detection && detection.mode !== 'mesh3d' && (
              <DetectionOverlay
                results={detection}
                frameWidth={imageDims.width}
                frameHeight={imageDims.height}
                fitMode="contain"
                showStats={false}
                showFaceMesh={showFaceMesh}
                onTextPress={handleCopyText}
                onObjectPress={handleCopyObject}
              />
            )}
          </View>

          {detection?.mode === 'mesh3d' && detection.mesh && (
            <TouchableOpacity
              style={styles.openStudioBtn}
              onPress={() => setStudioOpen(true)}
            >
              <Text style={styles.openStudioText}>
                Open 3D Face Studio (360° + 52 Muscles + .OBJ)
              </Text>
            </TouchableOpacity>
          )}

          {/* Action bar: Privacy Blur + style toggle + Boxes toggle + Copy All */}
          <View style={styles.toolsRow}>
            <TouchableOpacity
              style={[styles.blurButton, censoring && { opacity: 0.6 }]}
              onPress={handlePrivacyBlur}
              disabled={censoring || loading}
            >
              <Text style={styles.blurButtonText}>
                {censoring ? 'Blurring...' : 'Privacy Blur & Save'}
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.smallToggle}
              onPress={() => setCensorStyle((s) => (s === 'blur' ? 'pixel' : 'blur'))}
            >
              <Text style={styles.smallToggleText}>
                {censorStyle === 'blur' ? 'Blur' : 'Pixel'}
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.smallToggle, showBoxes && styles.smallToggleActive]}
              onPress={() => setShowBoxes((v) => !v)}
            >
              <Text style={[styles.smallToggleText, showBoxes && { color: '#000' }]}>
                Boxes
              </Text>
            </TouchableOpacity>
          </View>

          <View style={styles.countRow}>
            <Text style={styles.resultCount}>Found {rows.length} item(s)</Text>
            {allTexts.length > 0 && (
              <TouchableOpacity onPress={handleCopyAllTexts}>
                <Text style={styles.copyAllLink}>Copy all text</Text>
              </TouchableOpacity>
            )}
          </View>

          <FlatList
            data={rows}
            renderItem={renderItem}
            keyExtractor={(r) => r.id}
            style={styles.list}
            contentContainerStyle={{ paddingBottom: 20 }}
            ListEmptyComponent={
              !loading ? <Text style={styles.emptyList}>No items detected in this mode.</Text> : null
            }
          />
        </>
      ) : (
        <View style={styles.placeholder}>
          <Text style={styles.placeholderTitle}>No photo selected</Text>
          <Text style={styles.placeholderSub}>
            Tap "Pick Photo" above or press the green shutter button on the Camera tab to capture and analyze a photo here.
          </Text>
        </View>
      )}

      {toast && (
        <View style={styles.toast}>
          <Text style={styles.toastText}>{toast}</Text>
        </View>
      )}

      <Face3DStudioModal
        visible={studioOpen}
        mesh={detection?.mode === 'mesh3d' ? detection.mesh : null}
        onClose={() => setStudioOpen(false)}
      />
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#1A1A2E',
    paddingHorizontal: 18,
  },
  headerRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 12,
  },
  title: {
    color: '#FFF',
    fontSize: 26,
    fontWeight: '800',
  },
  subtitle: {
    color: 'rgba(255,255,255,0.6)',
    fontSize: 13,
    marginTop: 2,
  },
  pickButton: {
    backgroundColor: '#00FF88',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 12,
  },
  pickButtonText: {
    color: '#000',
    fontSize: 13,
    fontWeight: '800',
  },
  modeRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 12,
  },
  modeChip: {
    flex: 1,
    paddingVertical: 9,
    borderRadius: 10,
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.07)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.14)',
  },
  modeChipText: {
    color: '#FFF',
    fontSize: 13,
    fontWeight: '700',
  },
  loadingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    marginBottom: 8,
  },
  loadingText: {
    color: '#00FF88',
    fontSize: 14,
    fontWeight: '600',
  },
  previewWrap: {
    width: '100%',
    height: 250,
    borderRadius: 14,
    overflow: 'hidden',
    backgroundColor: '#0E1022',
    marginBottom: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.1)',
  },
  toolsRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 10,
  },
  openStudioBtn: {
    backgroundColor: '#00F0FF',
    paddingVertical: 11,
    borderRadius: 10,
    alignItems: 'center',
    marginBottom: 10,
  },
  openStudioText: {
    color: '#000',
    fontSize: 13,
    fontWeight: '900',
  },
  blurButton: {
    flex: 1,
    backgroundColor: '#FF6B9D',
    paddingVertical: 10,
    borderRadius: 10,
    alignItems: 'center',
  },
  blurButtonText: {
    color: '#000',
    fontSize: 13,
    fontWeight: '800',
  },
  smallToggle: {
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderRadius: 10,
    backgroundColor: 'rgba(255,255,255,0.08)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.18)',
    justifyContent: 'center',
  },
  smallToggleActive: {
    backgroundColor: '#00BFFF',
    borderColor: '#00BFFF',
  },
  smallToggleText: {
    color: '#FFF',
    fontSize: 12,
    fontWeight: '700',
  },
  countRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 8,
  },
  resultCount: {
    color: 'rgba(255,255,255,0.65)',
    fontSize: 13,
  },
  copyAllLink: {
    color: '#00FF88',
    fontSize: 13,
    fontWeight: '700',
  },
  list: {
    flex: 1,
  },
  resultItem: {
    backgroundColor: 'rgba(255,255,255,0.08)',
    padding: 13,
    borderRadius: 10,
    marginBottom: 8,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  resultLabel: {
    fontSize: 12,
    fontWeight: '800',
    minWidth: 46,
  },
  resultValue: {
    color: '#FFF',
    fontSize: 14,
    flex: 1,
  },
  faceCard: {
    backgroundColor: 'rgba(255, 107, 157, 0.10)',
    borderWidth: 1,
    borderColor: 'rgba(255, 107, 157, 0.30)',
    padding: 13,
    borderRadius: 10,
    marginBottom: 8,
    gap: 6,
  },
  faceCardTop: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  faceHeadline: {
    color: '#FFF',
    fontSize: 14,
    fontWeight: '700',
    flex: 1,
  },
  faceDetails: {
    color: 'rgba(255,255,255,0.78)',
    fontSize: 12,
    lineHeight: 18,
  },
  copyHint: {
    color: 'rgba(255,255,255,0.45)',
    fontSize: 11,
    fontWeight: '700',
  },
  openBtn: {
    backgroundColor: 'rgba(0, 191, 255, 0.2)',
    borderWidth: 1,
    borderColor: '#00BFFF',
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 7,
  },
  openBtnText: {
    color: '#00BFFF',
    fontSize: 11,
    fontWeight: '700',
  },
  emptyList: {
    color: 'rgba(255,255,255,0.45)',
    textAlign: 'center',
    marginTop: 20,
    fontSize: 13,
  },
  placeholder: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 28,
  },
  placeholderTitle: {
    color: '#FFF',
    fontSize: 18,
    fontWeight: '700',
    marginBottom: 8,
  },
  placeholderSub: {
    color: 'rgba(255,255,255,0.55)',
    fontSize: 14,
    textAlign: 'center',
    lineHeight: 21,
  },
  toast: {
    position: 'absolute',
    bottom: 20,
    alignSelf: 'center',
    backgroundColor: 'rgba(0, 255, 136, 0.94)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 20,
    maxWidth: '90%',
  },
  toastText: {
    color: '#000',
    fontSize: 13,
    fontWeight: '700',
  },
});

export default ResultsScreen;
