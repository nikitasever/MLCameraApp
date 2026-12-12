import React, { useRef, useEffect, useState, useCallback, useMemo } from 'react';
import {
  View,
  StyleSheet,
  TouchableOpacity,
  Text,
  Linking,
  AppState,
  Image,
  Animated,
  Pressable,
  GestureResponderEvent,
  useWindowDimensions,
} from 'react-native';
import { useIsFocused, useNavigation } from '@react-navigation/native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import {
  Camera,
  useCameraDevice,
  useCameraDevices,
  useCameraFormat,
  useCameraPermission,
} from 'react-native-vision-camera';
import DetectionOverlay from '../components/DetectionOverlay';
import ModeSelector from '../components/ModeSelector';
import { useDetection } from '../hooks/useDetection';
import { useAppSettings } from '../context/SettingsContext';
import { useHistory } from '../context/HistoryContext';
import { deleteTempPhoto } from '../utils/CacheManager';
import { copyToClipboard, detectActionableLink } from '../utils/ImageTools';
import { DetectedObject, DetectedText } from '../types/detection';

const SNAPSHOT_INTERVAL_MS = 150;

interface ToastState {
  message: string;
  link?: { type: 'url' | 'phone' | 'email'; href: string } | null;
}

const CameraScreen: React.FC = () => {
  const cameraRef = useRef<Camera>(null);
  const insets = useSafeAreaInsets();
  const { width: screenW, height: screenH } = useWindowDimensions();
  const navigation = useNavigation<any>();
  const { showStats } = useAppSettings();
  const { addEntry } = useHistory();

  const [frameSize, setFrameSize] = useState({ width: 1080, height: 1920 });
  const [photoMirrored, setPhotoMirrored] = useState(false);
  const [appActive, setAppActive] = useState(AppState.currentState === 'active');
  const [torchOn, setTorchOn] = useState(false);
  const [frozenUri, setFrozenUri] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [toast, setToast] = useState<ToastState | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Tap-to-focus reticle state
  const [focusPoint, setFocusPoint] = useState<{ x: number; y: number } | null>(null);
  const focusAnim = useRef(new Animated.Value(0)).current;

  const isFocused = useIsFocused();

  const {
    results,
    mode,
    useBackCamera,
    inferenceTime,
    fps,
    setMode,
    toggleCamera,
    isBusy,
    processImage,
  } = useDetection();

  const { hasPermission, requestPermission } = useCameraPermission();
  const [permissionDenied, setPermissionDenied] = useState(false);
  const allDevices = useCameraDevices();
  const preferredDevice = useCameraDevice(useBackCamera ? 'back' : 'front');
  const device = preferredDevice ?? allDevices[0];
  const screenRatio = Math.max(screenW, screenH) / Math.max(1, Math.min(screenW, screenH));
  const format = useCameraFormat(device, [
    { photoAspectRatio: screenRatio },
    { photoResolution: { width: 1280, height: 720 } },
  ]);
  const isActive = isFocused && appActive && !frozenUri;

  useEffect(() => {
    const sub = AppState.addEventListener('change', (st) => setAppActive(st === 'active'));
    return () => sub.remove();
  }, []);

  useEffect(() => {
    if (!hasPermission) {
      requestPermission().then((granted) => setPermissionDenied(!granted));
    }
  }, [hasPermission, requestPermission]);

  // Turn off torch if switching to a camera without torch
  useEffect(() => {
    if (!device?.hasTorch && torchOn) {
      setTorchOn(false);
    }
  }, [device, torchOn]);

  // Clean up frozen frame when leaving or unmounting
  const frozenUriRef = useRef<string | null>(null);
  frozenUriRef.current = frozenUri;
  useEffect(() => {
    return () => {
      if (frozenUriRef.current) {
        deleteTempPhoto(frozenUriRef.current);
      }
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const showToast = useCallback((message: string, link?: ToastState['link']) => {
    setToast({ message, link });
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), link ? 4000 : 2000);
  }, []);

  // Re-run detection on frozen frame if user switches mode while frozen
  useEffect(() => {
    if (frozenUri) {
      processImage(frozenUri, true);
    }
  }, [mode, frozenUri, processImage]);

  // Sequential live capture loop (paused when frozen or unfocused)
  const processRef = useRef(processImage);
  processRef.current = processImage;
  const busyRef = useRef(isBusy);
  busyRef.current = isBusy;

  useEffect(() => {
    if (!isActive || !hasPermission || !device) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const tick = async () => {
      if (cancelled) return;
      if (cameraRef.current && !busyRef.current()) {
        try {
          const photo = await cameraRef.current.takePhoto({
            flash: 'off',
            enableShutterSound: false,
          });
          const uri = `file://${photo.path}`;
          if (cancelled) {
            deleteTempPhoto(uri);
          } else {
            const portrait = photo.orientation.startsWith('portrait');
            const long = Math.max(photo.width, photo.height);
            const short = Math.min(photo.width, photo.height);
            setFrameSize(portrait ? { width: short, height: long } : { width: long, height: short });
            setPhotoMirrored(Boolean(photo.isMirrored));
            await processRef.current(uri);
          }
        } catch {
          // Camera not ready yet / being reconfigured
        }
      }
      if (!cancelled) timer = setTimeout(tick, SNAPSHOT_INTERVAL_MS);
    };
    timer = setTimeout(tick, SNAPSHOT_INTERVAL_MS);

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [isActive, hasPermission, device]);

  // Tap-to-focus handler
  const handleTapToFocus = useCallback(
    (e: GestureResponderEvent) => {
      if (!cameraRef.current || !device?.supportsFocus || frozenUri) return;
      const { locationX, locationY } = e.nativeEvent;
      setFocusPoint({ x: locationX, y: locationY });
      focusAnim.setValue(0);
      Animated.sequence([
        Animated.timing(focusAnim, { toValue: 1, duration: 150, useNativeDriver: true }),
        Animated.delay(450),
        Animated.timing(focusAnim, { toValue: 0, duration: 200, useNativeDriver: true }),
      ]).start(() => setFocusPoint(null));

      cameraRef.current.focus({ x: locationX, y: locationY }).catch(() => {
        // Focus cancelled or unsupported at this moment
      });
    },
    [device, frozenUri, focusAnim],
  );

  // Freeze / Resume frame
  const handleToggleFreeze = useCallback(async () => {
    if (frozenUri) {
      deleteTempPhoto(frozenUri);
      setFrozenUri(null);
      return;
    }
    if (!cameraRef.current || capturing) return;
    setCapturing(true);
    try {
      const photo = await cameraRef.current.takePhoto({
        flash: 'off',
        enableShutterSound: false,
      });
      const uri = `file://${photo.path}`;
      const portrait = photo.orientation.startsWith('portrait');
      const long = Math.max(photo.width, photo.height);
      const short = Math.min(photo.width, photo.height);
      setFrameSize(portrait ? { width: short, height: long } : { width: long, height: short });
      setFrozenUri(uri);
      await processRef.current(uri, true);
    } catch {
      showToast('Could not freeze frame');
    } finally {
      setCapturing(false);
    }
  }, [frozenUri, capturing, showToast]);

  // Capture photo and jump straight into Analyze tab
  const handleCaptureToAnalyze = useCallback(async () => {
    if (capturing) return;
    if (frozenUri) {
      navigation.navigate('Results', { capturedUri: frozenUri, initialMode: mode });
      setFrozenUri(null);
      return;
    }
    if (!cameraRef.current) return;
    setCapturing(true);
    try {
      const photo = await cameraRef.current.takePhoto({
        flash: 'off',
        enableShutterSound: false,
      });
      const uri = `file://${photo.path}`;
      navigation.navigate('Results', { capturedUri: uri, initialMode: mode });
    } catch {
      showToast('Capture failed');
    } finally {
      setCapturing(false);
    }
  }, [capturing, frozenUri, mode, navigation, showToast]);

  const handleTextPress = useCallback(
    (item: DetectedText) => {
      copyToClipboard(item.text);
      addEntry(item.isLicensePlate ? 'plate' : 'text', item.text, 'camera');
      const link = detectActionableLink(item.text);
      showToast(`Copied: ${item.text.slice(0, 34)}`, link);
    },
    [addEntry, showToast],
  );

  const handleObjectPress = useCallback(
    (item: DetectedObject) => {
      const text = `${item.label} (${Math.round(item.confidence * 100)}%)`;
      copyToClipboard(item.label);
      addEntry('object', text, 'camera');
      showToast(`Copied: ${item.label}`);
    },
    [addEntry, showToast],
  );

  // Collect all currently visible texts for "Copy All"
  const detectedTexts = useMemo(() => {
    if (!results) return [];
    if (results.mode === 'text') return results.items;
    if (results.mode === 'smart') return results.texts;
    return [];
  }, [results]);

  const handleCopyAllText = useCallback(() => {
    if (detectedTexts.length === 0) return;
    const joined = detectedTexts.map((t) => t.text).join('\n');
    copyToClipboard(joined);
    addEntry('text', joined, 'camera');
    showToast(`Copied ${detectedTexts.length} line(s)`);
  }, [detectedTexts, addEntry, showToast]);

  if (!hasPermission) {
    return (
      <View style={styles.centered}>
        <Text style={styles.permissionText}>
          {permissionDenied
            ? 'Camera access is required for ML detection.'
            : 'Requesting camera permission...'}
        </Text>
        {permissionDenied && (
          <TouchableOpacity style={styles.actionPill} onPress={() => Linking.openSettings()}>
            <Text style={styles.actionText}>OPEN SETTINGS</Text>
          </TouchableOpacity>
        )}
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.centered}>
        <Text style={styles.permissionText}>
          {allDevices.length === 0 ? 'Initializing camera...' : 'No camera device found'}
        </Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <Pressable style={StyleSheet.absoluteFill} onPress={handleTapToFocus}>
        <Camera
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          device={device}
          format={format}
          isActive={isActive}
          photo={true}
          video={false}
          torch={torchOn && isActive && device.hasTorch ? 'on' : 'off'}
          enableZoomGesture={true}
          resizeMode="cover"
          photoQualityBalance="speed"
        />
      </Pressable>

      {frozenUri && (
        <Image
          source={{ uri: frozenUri }}
          style={[
            StyleSheet.absoluteFill,
            !useBackCamera && { transform: [{ scaleX: -1 }] },
          ]}
          resizeMode="cover"
        />
      )}

      {focusPoint && (
        <Animated.View
          pointerEvents="none"
          style={[
            styles.focusRing,
            {
              left: focusPoint.x - 32,
              top: focusPoint.y - 32,
              opacity: focusAnim,
              transform: [
                {
                  scale: focusAnim.interpolate({
                    inputRange: [0, 1],
                    outputRange: [1.35, 1],
                  }),
                },
              ],
            },
          ]}
        />
      )}

      <DetectionOverlay
        results={results}
        frameWidth={frameSize.width}
        frameHeight={frameSize.height}
        inferenceTime={inferenceTime}
        fps={fps}
        mirror={!useBackCamera && !photoMirrored}
        showStats={showStats}
        onTextPress={handleTextPress}
        onObjectPress={handleObjectPress}
      />

      {/* Top-right quick tools: Torch + Copy All */}
      <View style={[styles.topRightTools, { top: insets.top + 10 }]}>
        {device.hasTorch && !frozenUri && (
          <TouchableOpacity
            style={[styles.toolChip, torchOn && styles.toolChipActive]}
            onPress={() => setTorchOn((v) => !v)}
          >
            <Text style={[styles.toolChipText, torchOn && styles.toolChipTextActive]}>
              {torchOn ? 'TORCH ON' : 'TORCH'}
            </Text>
          </TouchableOpacity>
        )}

        {detectedTexts.length > 0 && (
          <TouchableOpacity style={styles.toolChip} onPress={handleCopyAllText}>
            <Text style={styles.toolChipText}>COPY TEXT ({detectedTexts.length})</Text>
          </TouchableOpacity>
        )}
      </View>

      {frozenUri && (
        <View style={[styles.frozenBanner, { top: insets.top + 52 }]}>
          <Text style={styles.frozenText}>FROZEN · Tap any box to copy</Text>
        </View>
      )}

      {toast && (
        <View style={[styles.toastBanner, { top: insets.top + (frozenUri ? 92 : 54) }]}>
          <Text style={styles.toastText} numberOfLines={1}>
            {toast.message}
          </Text>
          {toast.link && (
            <TouchableOpacity
              style={styles.toastAction}
              onPress={() => Linking.openURL(toast.link!.href).catch(() => {})}
            >
              <Text style={styles.toastActionText}>
                {toast.link.type === 'url' ? 'OPEN' : toast.link.type === 'phone' ? 'CALL' : 'MAIL'}
              </Text>
            </TouchableOpacity>
          )}
        </View>
      )}

      <View style={styles.bottomControls}>
        <ModeSelector currentMode={mode} onModeChange={setMode} />

        <View style={styles.actionRow}>
          <TouchableOpacity
            style={styles.actionPill}
            onPress={() => {
              if (frozenUri) {
                deleteTempPhoto(frozenUri);
                setFrozenUri(null);
              }
              toggleCamera();
            }}
          >
            <Text style={styles.actionText}>FLIP</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={[styles.shutterButton, capturing && { opacity: 0.6 }]}
            onPress={handleCaptureToAnalyze}
            disabled={capturing}
          >
            <View style={styles.shutterInner} />
          </TouchableOpacity>

          <TouchableOpacity
            style={[styles.actionPill, frozenUri && styles.actionPillActive]}
            onPress={handleToggleFreeze}
            disabled={capturing}
          >
            <Text style={[styles.actionText, frozenUri && styles.actionTextActive]}>
              {frozenUri ? 'RESUME' : 'FREEZE'}
            </Text>
          </TouchableOpacity>
        </View>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
  centered: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: '#000',
    paddingHorizontal: 24,
  },
  permissionText: {
    color: '#FFF',
    fontSize: 16,
    textAlign: 'center',
  },
  focusRing: {
    position: 'absolute',
    width: 64,
    height: 64,
    borderRadius: 10,
    borderWidth: 2,
    borderColor: '#00FF88',
  },
  topRightTools: {
    position: 'absolute',
    right: 16,
    flexDirection: 'row',
    gap: 8,
  },
  toolChip: {
    backgroundColor: 'rgba(0,0,0,0.72)',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.28)',
  },
  toolChipActive: {
    backgroundColor: '#FFD700',
    borderColor: '#FFD700',
  },
  toolChipText: {
    color: '#FFF',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.5,
  },
  toolChipTextActive: {
    color: '#000',
  },
  frozenBanner: {
    position: 'absolute',
    alignSelf: 'center',
    backgroundColor: 'rgba(0, 191, 255, 0.88)',
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: 16,
  },
  frozenText: {
    color: '#000',
    fontSize: 12,
    fontWeight: '800',
  },
  toastBanner: {
    position: 'absolute',
    alignSelf: 'center',
    maxWidth: '88%',
    backgroundColor: 'rgba(0, 255, 136, 0.94)',
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 20,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  toastText: {
    color: '#000',
    fontSize: 13,
    fontWeight: '700',
    flexShrink: 1,
  },
  toastAction: {
    backgroundColor: '#000',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 12,
  },
  toastActionText: {
    color: '#00FF88',
    fontSize: 11,
    fontWeight: '800',
  },
  bottomControls: {
    position: 'absolute',
    bottom: 20,
    left: 0,
    right: 0,
    alignItems: 'center',
  },
  actionRow: {
    marginTop: 8,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 20,
  },
  actionPill: {
    minWidth: 88,
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.58)',
    paddingHorizontal: 18,
    paddingVertical: 11,
    borderRadius: 22,
    borderWidth: 1.5,
    borderColor: 'rgba(255,255,255,0.35)',
  },
  actionPillActive: {
    backgroundColor: '#00BFFF',
    borderColor: '#00BFFF',
  },
  actionText: {
    color: '#FFF',
    fontSize: 13,
    fontWeight: '800',
  },
  actionTextActive: {
    color: '#000',
  },
  shutterButton: {
    width: 64,
    height: 64,
    borderRadius: 32,
    borderWidth: 3.5,
    borderColor: '#FFF',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(255,255,255,0.12)',
  },
  shutterInner: {
    width: 48,
    height: 48,
    borderRadius: 24,
    backgroundColor: '#00FF88',
  },
});

export default CameraScreen;
