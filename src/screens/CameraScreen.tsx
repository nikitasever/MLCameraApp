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
  Vibration,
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
import FaceMesh3DCanvas from '../components/FaceMesh3DCanvas';
import Face3DStudioModal from '../components/Face3DStudioModal';
import FaceScanOverlay, { GuidedScanStage } from '../components/FaceScanOverlay';
import { useDetection } from '../hooks/useDetection';
import { useAppSettings } from '../context/SettingsContext';
import { useHistory } from '../context/HistoryContext';
import { deleteTempPhoto } from '../utils/CacheManager';
import { SerialTaskQueue } from '../utils/SerialTaskQueue';
import { copyToClipboard, detectActionableLink } from '../utils/ImageTools';
import { lockScanFrame, startObject3DScan, topActiveBlendshapes } from '../ml/FaceMesh3D';
import { Dense3DMMInfo, DetectedObject, DetectedText, FaceMesh3DResult } from '../types/detection';

const SNAPSHOT_INTERVAL_MS = 150;

function safeVibrate(pattern: number | number[]) {
  try {
    Vibration.vibrate(pattern);
  } catch {
    // ignore if vibrator unavailable
  }
}

interface ToastState {
  message: string;
  link?: { type: 'url' | 'phone' | 'email'; href: string } | null;
}

const CameraScreen: React.FC = () => {
  const cameraRef = useRef<Camera>(null);
  const captureQueue = useMemo(() => new SerialTaskQueue(), []);
  const manualCaptureRef = useRef(false);
  const capturePhoto = useCallback(() => captureQueue.run(async () => {
    if (!cameraRef.current) throw new Error('Camera unavailable');
    return cameraRef.current.takePhoto({ flash: 'off', enableShutterSound: false });
  }), [captureQueue]);
  const insets = useSafeAreaInsets();
  const { width: screenW, height: screenH } = useWindowDimensions();
  const navigation = useNavigation<any>();
  const { showStats, showFaceMesh, setShowFaceMesh } = useAppSettings();
  const { addEntry } = useHistory();

  const [frameSize, setFrameSize] = useState({ width: 1080, height: 1920 });
  const [photoMirrored, setPhotoMirrored] = useState(false);
  const [appActive, setAppActive] = useState(AppState.currentState === 'active');
  const [torchOn, setTorchOn] = useState(false);
  const [frozenUri, setFrozenUri] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [toast, setToast] = useState<ToastState | null>(null);
  const [blinkCount, setBlinkCount] = useState(0);
  const [drowsyAlert, setDrowsyAlert] = useState(false);
  const [hudVisible, setHudVisible] = useState(true);
  const [studioMesh, setStudioMesh] = useState<FaceMesh3DResult | null>(null);
  const [object3DInfo, setObject3DInfo] = useState<Dense3DMMInfo | null>(null);
  const [objectScanOpen, setObjectScanOpen] = useState(false);
  // Guided 5-Step KYC / FaceID Style Oval Progress Scan (Front -> Left -> Right -> Up -> Down -> Done)
  const [scanStage, setScanStage] = useState<GuidedScanStage>('idle');
  const [scanProgress, setScanProgress] = useState(0);
  const [scanStageProgress, setScanStageProgress] = useState(0);
  const [scanHint, setScanHint] = useState<string | null>(null);
  const scanFrontRef = useRef<FaceMesh3DResult | null>(null);
  const scanFrontHoldRef = useRef<number>(0);
  const scanNeutralTurnXRef = useRef<number>(0);
  const scanNeutralTiltYRef = useRef<number>(0);
  const scanLockingRef = useRef<boolean>(false);
  const scanDoneTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const eyesWereOpenRef = useRef(true);
  const eyesClosedSinceRef = useRef<number | null>(null);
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
    resetDetection,
    releaseImage,
  } = useDetection();

  const { hasPermission, requestPermission } = useCameraPermission();
  const [permissionDenied, setPermissionDenied] = useState(false);
  const allDevices = useCameraDevices();
  const preferredDevice = useCameraDevice(useBackCamera ? 'back' : 'front');
  const device = preferredDevice ?? allDevices[0];
  const screenRatio = Math.max(screenW, screenH) / Math.max(1, Math.min(screenW, screenH));
  const format = useCameraFormat(device, [
    { photoAspectRatio: screenRatio },
    { videoAspectRatio: screenRatio },
    { photoResolution: { width: 1280, height: 720 } },
  ]);
  const isActive =
    isFocused && appActive && !frozenUri && !studioMesh && !object3DInfo && !objectScanOpen;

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
        releaseImage(frozenUriRef.current);
      }
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, [releaseImage]);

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
    if (!isActive || !hasPermission || !device || capturing) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const tick = async () => {
      if (cancelled) return;
      if (cameraRef.current && !busyRef.current() && !manualCaptureRef.current) {
        try {
          const photo = await capturePhoto();
          const uri = `file://${photo.path}`;
          if (cancelled || manualCaptureRef.current) {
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
  }, [isActive, hasPermission, device, capturing, capturePhoto]);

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
      resetDetection();
      releaseImage(frozenUri);
      setFrozenUri(null);
      return;
    }
    if (!cameraRef.current || manualCaptureRef.current) return;
    manualCaptureRef.current = true;
    resetDetection();
    setCapturing(true);
    try {
      const photo = await capturePhoto();
      const uri = `file://${photo.path}`;
      const portrait = photo.orientation.startsWith('portrait');
      const long = Math.max(photo.width, photo.height);
      const short = Math.min(photo.width, photo.height);
      setFrameSize(portrait ? { width: short, height: long } : { width: long, height: short });
      setPhotoMirrored(Boolean(photo.isMirrored));
      // The frozen-frame effect is the sole owner of scheduling inference.
      setFrozenUri(uri);
    } catch {
      showToast('Could not freeze frame');
    } finally {
      manualCaptureRef.current = false;
      setCapturing(false);
    }
  }, [frozenUri, capturePhoto, resetDetection, releaseImage, showToast]);

  // Capture photo and jump straight into Analyze tab
  const handleCaptureToAnalyze = useCallback(async () => {
    if (manualCaptureRef.current) return;
    if (frozenUri) {
      resetDetection();
      navigation.navigate('Results', { capturedUri: frozenUri, initialMode: mode });
      setFrozenUri(null);
      return;
    }
    if (!cameraRef.current) return;
    manualCaptureRef.current = true;
    resetDetection();
    setCapturing(true);
    try {
      const photo = await capturePhoto();
      const uri = `file://${photo.path}`;
      navigation.navigate('Results', { capturedUri: uri, initialMode: mode });
    } catch {
      showToast('Capture failed');
    } finally {
      manualCaptureRef.current = false;
      setCapturing(false);
    }
  }, [capturePhoto, frozenUri, mode, navigation, resetDetection, showToast]);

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

  // Live 478-point 3D Face Mesh & top active muscles
  const activeMesh3D = results?.mode === 'mesh3d' ? results.mesh : null;
  const topMuscles = useMemo(
    () => (activeMesh3D ? topActiveBlendshapes(activeMesh3D.blendshapes, 4, 0.10) : []),
    [activeMesh3D],
  );

  const cancelGuidedScan = useCallback(() => {
    if (scanDoneTimerRef.current) {
      clearTimeout(scanDoneTimerRef.current);
      scanDoneTimerRef.current = null;
    }
    scanLockingRef.current = false;
    setScanStage('idle');
    setScanProgress(0);
    setScanStageProgress(0);
    setScanHint(null);
  }, []);

  const openStudioLocked = useCallback(async (mesh: FaceMesh3DResult) => {
    try {
      const lockedUri = await lockScanFrame('studio');
      setStudioMesh(lockedUri ? { ...mesh, sourceImageUri: lockedUri } : mesh);
    } catch {
      setStudioMesh(mesh);
    }
  }, []);

  const handleStartObject3DScan = useCallback(async () => {
    if (objectScanOpen || manualCaptureRef.current) return;
    if (frozenUri) {
      resetDetection();
      releaseImage(frozenUri);
      setFrozenUri(null);
    }
    resetDetection();
    setObjectScanOpen(true);
    // Give VisionCamera a brief moment to release Camera2 cleanly before ARCore opens
    await new Promise<void>((resolve) => setTimeout(() => resolve(), 240));
    try {
      const scanned = await startObject3DScan();
      if (scanned) {
        setObject3DInfo(scanned);
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err));
    } finally {
      setObjectScanOpen(false);
    }
  }, [objectScanOpen, frozenUri, resetDetection, releaseImage, showToast]);

  // Cancel KYC scan if user switches away from 3D Mesh mode
  useEffect(() => {
    if (mode !== 'mesh3d' && scanStage !== 'idle') {
      cancelGuidedScan();
    }
  }, [mode, scanStage, cancelGuidedScan]);

  // Cleanup scan completion timer on unmount
  useEffect(() => {
    return () => {
      if (scanDoneTimerRef.current) clearTimeout(scanDoneTimerRef.current);
    };
  }, []);

  // Guided 5-Step KYC / FaceID Oval Progress Scanner state machine
  useEffect(() => {
    if (scanStage === 'idle' || scanStage === 'done') return;
    if (!activeMesh3D || activeMesh3D.landmarks.length < 468 * 3) {
      setScanHint(null);
      return;
    }

    const lms = activeMesh3D.landmarks;
    const isMirrored = !useBackCamera && !photoMirrored;
    const getX = (idx: number) => (isMirrored ? 1 - lms[idx * 3] : lms[idx * 3]);
    const getY = (idx: number) => lms[idx * 3 + 1];

    const noseX = getX(1);
    const noseY = getY(1);
    const leftCheekX = getX(234);
    const rightCheekX = getX(454);
    const leftCheekY = getY(234);
    const rightCheekY = getY(454);
    const topY = getY(10);
    const chinY = getY(152);

    const cheekMidX = (leftCheekX + rightCheekX) * 0.5;
    const cheekMidY = (leftCheekY + rightCheekY) * 0.5;
    const faceW = Math.max(0.05, Math.abs(rightCheekX - leftCheekX));
    const faceH = Math.max(0.05, Math.abs(chinY - topY));
    const faceCenterY = (topY + chinY) * 0.5;

    // Alignment hints (like bank KYC)
    if (faceW < 0.22) {
      setScanHint('Поднесите телефон чуть ближе');
      return;
    }
    if (faceW > 0.76) {
      setScanHint('Отодвиньте телефон чуть дальше');
      return;
    }
    if (Math.abs(cheekMidX - 0.5) > 0.24 || Math.abs(faceCenterY - 0.48) > 0.26) {
      setScanHint('Расположите лицо по центру овала');
      return;
    }
    setScanHint(null);

    // Screen-aligned head turn & tilt normalized by face size (works identically on front & back camera!)
    const screenTurnX = (noseX - cheekMidX) / faceW;
    const screenTiltY = (noseY - cheekMidY) / faceH;
    const absYaw = Math.abs(activeMesh3D.pose?.yaw ?? 0);

    if (scanStage === 'front') {
      const straight = absYaw <= 11 && Math.abs(screenTurnX) <= 0.11;
      if (!straight) {
        scanFrontHoldRef.current = 0;
        setScanStageProgress(0.15);
        setScanProgress(3);
        setScanHint('Посмотрите ровно прямо в камеру');
        return;
      }
      scanFrontHoldRef.current += 1;
      const frac = Math.min(1, scanFrontHoldRef.current / 2);
      setScanStageProgress(frac);
      setScanProgress(Math.round(frac * 20));

      if (scanFrontHoldRef.current >= 2 && !scanLockingRef.current) {
        scanLockingRef.current = true;
        const capturedFront = activeMesh3D;
        scanNeutralTurnXRef.current = screenTurnX;
        scanNeutralTiltYRef.current = screenTiltY;

        // Immediately lock frontal photo on disk so later side-profile frames NEVER overwrite it!
        lockScanFrame('front')
          .then((lockedUri) => {
            scanFrontRef.current = lockedUri
              ? { ...capturedFront, sourceImageUri: lockedUri }
              : capturedFront;
            safeVibrate(25);
            setScanStageProgress(0);
            setScanProgress(20);
            setScanStage('left');
          })
          .catch(() => {
            scanFrontRef.current = capturedFront;
            setScanStageProgress(0);
            setScanProgress(20);
            setScanStage('left');
          })
          .finally(() => {
            scanLockingRef.current = false;
          });
      }
      return;
    }

    if (scanStage === 'left') {
      const deltaLeft = scanNeutralTurnXRef.current - screenTurnX;
      const frac = Math.max(0, Math.min(1, deltaLeft / 0.15));
      setScanStageProgress((prev) => Math.max(prev, frac));
      setScanProgress((prev) => Math.max(prev, Math.round(20 + frac * 25)));
      if (deltaLeft >= 0.14 || (absYaw >= 18 && deltaLeft > 0.08)) {
        safeVibrate(25);
        setScanStageProgress(0);
        setScanProgress(45);
        setScanStage('right');
      }
      return;
    }

    if (scanStage === 'right') {
      const deltaRight = screenTurnX - scanNeutralTurnXRef.current;
      const frac = Math.max(0, Math.min(1, deltaRight / 0.15));
      setScanStageProgress((prev) => Math.max(prev, frac));
      setScanProgress((prev) => Math.max(prev, Math.round(45 + frac * 25)));
      if (deltaRight >= 0.14 || (absYaw >= 18 && deltaRight > 0.08)) {
        safeVibrate(25);
        setScanStageProgress(0);
        setScanProgress(70);
        setScanStage('up');
      }
      return;
    }

    if (scanStage === 'up') {
      const deltaUp = scanNeutralTiltYRef.current - screenTiltY;
      const frac = Math.max(0, Math.min(1, deltaUp / 0.052));
      setScanStageProgress((prev) => Math.max(prev, frac));
      setScanProgress((prev) => Math.max(prev, Math.round(70 + frac * 15)));
      if (deltaUp >= 0.048) {
        safeVibrate(25);
        setScanStageProgress(0);
        setScanProgress(85);
        setScanStage('down');
      }
      return;
    }

    if (scanStage === 'down') {
      const deltaDown = screenTiltY - scanNeutralTiltYRef.current;
      const frac = Math.max(0, Math.min(1, deltaDown / 0.052));
      setScanStageProgress((prev) => Math.max(prev, frac));
      setScanProgress((prev) => Math.max(prev, Math.round(85 + frac * 15)));
      if (deltaDown >= 0.048) {
        safeVibrate([0, 35, 60, 45]);
        setScanStageProgress(1);
        setScanProgress(100);
        setScanStage('done');
        const front = scanFrontRef.current ?? activeMesh3D;
        scanDoneTimerRef.current = setTimeout(() => {
          setScanStage('idle');
          setScanProgress(0);
          setScanStageProgress(0);
          setStudioMesh({
            ...front,
            depthScale: 1.0,
            profileCalibrated: true,
          });
        }, 650);
      }
    }
  }, [scanStage, activeMesh3D, useBackCamera, photoMirrored]);

  const startGuidedScan = useCallback(() => {
    if (scanDoneTimerRef.current) {
      clearTimeout(scanDoneTimerRef.current);
      scanDoneTimerRef.current = null;
    }
    scanFrontRef.current = null;
    scanFrontHoldRef.current = 0;
    scanLockingRef.current = false;
    setScanProgress(0);
    setScanStageProgress(0);
    setScanHint(null);
    setScanStage('front');
  }, []);

  // Primary face for live Biometrics HUD, Blink Counter, and Drowsiness Alert
  const primaryFace = useMemo(() => {
    if (!results) return null;
    if (results.mode === 'faces') return results.items[0] ?? null;
    if (results.mode === 'smart') return results.faces[0] ?? null;
    return null;
  }, [results]);

  useEffect(() => {
    if (!primaryFace || frozenUri) {
      eyesClosedSinceRef.current = null;
      setDrowsyAlert(false);
      return;
    }
    const l = primaryFace.leftEyeOpenProbability;
    const r = primaryFace.rightEyeOpenProbability;
    if (l == null || r == null) return;
    const avg = (l + r) / 2;

    if (avg < 0.34) {
      if (eyesWereOpenRef.current) {
        setBlinkCount((c) => c + 1);
        eyesWereOpenRef.current = false;
      }
      if (eyesClosedSinceRef.current == null) {
        eyesClosedSinceRef.current = Date.now();
      } else if (Date.now() - eyesClosedSinceRef.current >= 1300) {
        setDrowsyAlert(true);
      }
    } else if (avg >= 0.48) {
      eyesWereOpenRef.current = true;
      eyesClosedSinceRef.current = null;
      setDrowsyAlert(false);
    }
  }, [primaryFace, frozenUri]);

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

      {activeMesh3D && (
        <View style={StyleSheet.absoluteFill} pointerEvents="none">
          <FaceMesh3DCanvas
            style={StyleSheet.absoluteFill}
            landmarks={activeMesh3D.landmarks}
            mode="overlay"
            fitMode="cover"
            mirror={!useBackCamera && !photoMirrored}
            frameWidth={activeMesh3D.imageWidth}
            frameHeight={activeMesh3D.imageHeight}
          />
        </View>
      )}

      <DetectionOverlay
        results={results}
        frameWidth={frameSize.width}
        frameHeight={frameSize.height}
        inferenceTime={inferenceTime}
        fps={fps}
        mirror={!useBackCamera && !photoMirrored}
        showStats={showStats}
        showFaceMesh={showFaceMesh}
        onTextPress={handleTextPress}
        onObjectPress={handleObjectPress}
      />

      {/* Top-right quick tools: 360° Object Scan + HUD + 3D Studio + Mesh + Torch + Copy */}
      {scanStage === 'idle' && (
      <View style={[styles.topRightTools, { top: insets.top + 10 }]}>
        {(mode === 'objects' || mode === 'smart') && (
          <TouchableOpacity
            style={[styles.toolChip, styles.obj3dChip]}
            onPress={handleStartObject3DScan}
            disabled={objectScanOpen}
          >
            <Text style={[styles.toolChipText, styles.toolChipTextActive]}>360° OBJ</Text>
          </TouchableOpacity>
        )}

        {(mode === 'faces' || mode === 'mesh3d') && (
          <TouchableOpacity
            style={[styles.toolChip, hudVisible && styles.hudChipActive]}
            onPress={() => setHudVisible((v) => !v)}
          >
            <Text style={[styles.toolChipText, hudVisible && styles.toolChipTextActive]}>
              {hudVisible ? 'HUD' : 'HUD OFF'}
            </Text>
          </TouchableOpacity>
        )}

        {mode === 'mesh3d' && !hudVisible && scanStage === 'idle' && (
          <>
            <TouchableOpacity
              style={[styles.toolChip, styles.scanChipActive]}
              onPress={startGuidedScan}
            >
              <Text style={[styles.toolChipText, styles.toolChipTextActive]}>SCAN</Text>
            </TouchableOpacity>
            {activeMesh3D && (
              <TouchableOpacity
                style={[styles.toolChip, styles.meshChipActive]}
                onPress={() => openStudioLocked(activeMesh3D)}
              >
                <Text style={[styles.toolChipText, styles.toolChipTextActive]}>3D 360°</Text>
              </TouchableOpacity>
            )}
          </>
        )}

        {(mode === 'faces' || mode === 'smart') && (
          <TouchableOpacity
            style={[styles.toolChip, showFaceMesh && styles.meshChipActive]}
            onPress={() => setShowFaceMesh(!showFaceMesh)}
          >
            <Text style={[styles.toolChipText, showFaceMesh && styles.toolChipTextActive]}>
              {showFaceMesh ? 'MESH ON' : 'MESH'}
            </Text>
          </TouchableOpacity>
        )}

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
            <Text style={styles.toolChipText}>COPY ({detectedTexts.length})</Text>
          </TouchableOpacity>
        )}
      </View>
      )}

      <FaceScanOverlay
        stage={scanStage}
        progress={scanProgress}
        stageProgress={scanStageProgress}
        faceDetected={Boolean(activeMesh3D && activeMesh3D.landmarks.length >= 468 * 3)}
        hintOverride={scanHint}
        topInset={insets.top}
        bottomInset={insets.bottom}
        onCancel={cancelGuidedScan}
      />

      {drowsyAlert && (
        <View style={[styles.drowsyBanner, { top: insets.top + 52 }]}>
          <Text style={styles.drowsyText}>⚠ DROWSY ALERT · EYES CLOSED</Text>
        </View>
      )}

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

      {/* Live 3D Mesh HUD + Open 3D Studio button */}
      {mode === 'mesh3d' && activeMesh3D && hudVisible && scanStage === 'idle' && (
        <View style={styles.mesh3dHud}>
          <View style={styles.hudRow}>
            <Text style={styles.hudCyan}>
              3D Head · {activeMesh3D.landmarkCount} pts
              {activeMesh3D.pose
                ? ` · Y${Math.round(activeMesh3D.pose.yaw ?? 0)}° P${Math.round(activeMesh3D.pose.pitch ?? 0)}°`
                : ''}
            </Text>
            <View style={styles.hudActions}>
              <TouchableOpacity
                style={styles.scanBtn}
                onPress={startGuidedScan}
              >
                <Text style={styles.studioBtnText}>3D SCAN</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={styles.studioBtn}
                onPress={() => openStudioLocked(activeMesh3D)}
              >
                <Text style={styles.studioBtnText}>STUDIO</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={styles.hudCloseBtn}
                onPress={() => setHudVisible(false)}
                hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
              >
                <Text style={styles.hudCloseText}>✕</Text>
              </TouchableOpacity>
            </View>
          </View>
          {topMuscles.length > 0 && (
            <View style={styles.musclePillRow}>
              {topMuscles.map((m) => (
                <View key={m.key} style={styles.musclePill}>
                  <Text style={styles.musclePillText}>
                    {m.label} {Math.round(m.score * 100)}%
                  </Text>
                </View>
              ))}
            </View>
          )}
        </View>
      )}

      {/* Live Face Biometrics HUD in Faces mode */}
      {mode === 'faces' && primaryFace && hudVisible && (
        <View style={styles.faceHud}>
          <View style={styles.hudRow}>
            <Text style={styles.hudPrimary}>
              {primaryFace.estimatedGender ?? 'Face'}
              {primaryFace.estimatedAge != null ? ` · ~${primaryFace.estimatedAge} yrs` : ''}
              {primaryFace.genderConfidence != null
                ? ` (${Math.round(primaryFace.genderConfidence * 100)}%)`
                : ''}
            </Text>
            <View style={styles.hudActions}>
              {primaryFace.faceShape && (
                <Text style={styles.hudBadge}>{primaryFace.faceShape}</Text>
              )}
              <TouchableOpacity
                style={styles.hudCloseBtn}
                onPress={() => setHudVisible(false)}
                hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
              >
                <Text style={styles.hudCloseText}>✕</Text>
              </TouchableOpacity>
            </View>
          </View>

          <View style={styles.hudRow}>
            <Text style={styles.hudMetric}>
              Expr: <Text style={styles.hudVal}>{primaryFace.expression ?? 'Neutral'}</Text>
            </Text>
            <Text style={styles.hudMetric}>
              Gaze:{' '}
              <Text style={styles.hudCyan}>
                {!useBackCamera && !photoMirrored && primaryFace.gazeDirection === 'Left'
                  ? 'Right'
                  : !useBackCamera && !photoMirrored && primaryFace.gazeDirection === 'Right'
                    ? 'Left'
                    : primaryFace.gazeDirection ?? '—'}
              </Text>
            </Text>
            <Text style={styles.hudMetric}>
              Blinks: <Text style={styles.hudVal}>{blinkCount}</Text>
            </Text>
          </View>

          <View style={styles.hudRow}>
            <Text style={styles.hudMetric}>
              Eyes:{' '}
              <Text style={styles.hudVal}>
                L {primaryFace.leftEyeOpenProbability != null ? `${Math.round(primaryFace.leftEyeOpenProbability * 100)}%` : '—'} · R{' '}
                {primaryFace.rightEyeOpenProbability != null ? `${Math.round(primaryFace.rightEyeOpenProbability * 100)}%` : '—'}
              </Text>
            </Text>
            <Text style={styles.hudMetric}>
              Mouth:{' '}
              <Text style={styles.hudVal}>
                {primaryFace.mouthOpenRatio != null ? `${Math.round(primaryFace.mouthOpenRatio * 100)}%` : '0%'}
              </Text>
            </Text>
          </View>

          <View style={styles.hudRow}>
            {primaryFace.symmetryScore != null && (
              <Text style={styles.hudMetric}>
                Symmetry: <Text style={styles.hudGreen}>{primaryFace.symmetryScore}%</Text>
              </Text>
            )}
            {primaryFace.attentionScore != null && (
              <Text style={styles.hudMetric}>
                Focus: <Text style={styles.hudGreen}>{primaryFace.attentionScore}%</Text>
              </Text>
            )}
            <Text style={styles.hudMetric}>
              3D:{' '}
              <Text style={styles.hudVal}>
                Y{Math.round(primaryFace.headEulerAngleY ?? 0)}° P{Math.round(primaryFace.headEulerAngleX ?? 0)}° R
                {Math.round(primaryFace.headEulerAngleZ ?? 0)}°
              </Text>
            </Text>
          </View>
        </View>
      )}

      {scanStage === 'idle' && (
      <View style={styles.bottomControls}>
        <ModeSelector currentMode={mode} onModeChange={setMode} />

        <View style={styles.actionRow}>
          <TouchableOpacity
            style={styles.actionPill}
            disabled={capturing}
            onPress={() => {
              if (manualCaptureRef.current) return;
              if (frozenUri) {
                releaseImage(frozenUri);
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
      )}
      <Face3DStudioModal
        visible={Boolean(studioMesh || object3DInfo)}
        mesh={studioMesh}
        preloadedDense={object3DInfo}
        onClose={() => {
          setStudioMesh(null);
          setObject3DInfo(null);
        }}
      />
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
  meshChipActive: {
    backgroundColor: '#00F0FF',
    borderColor: '#00F0FF',
  },
  scanChipActive: {
    backgroundColor: '#FFD700',
    borderColor: '#FFD700',
  },
  obj3dChip: {
    backgroundColor: '#00FF88',
    borderColor: '#00FF88',
  },
  hudChipActive: {
    backgroundColor: '#00FF88',
    borderColor: '#00FF88',
  },
  hudActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  hudCloseBtn: {
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: 'rgba(255,255,255,0.14)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  hudCloseText: {
    color: '#FFF',
    fontSize: 12,
    fontWeight: '800',
  },
  drowsyBanner: {
    position: 'absolute',
    alignSelf: 'center',
    backgroundColor: 'rgba(255, 45, 85, 0.92)',
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 18,
  },
  drowsyText: {
    color: '#FFF',
    fontSize: 13,
    fontWeight: '800',
    letterSpacing: 0.5,
  },
  faceHud: {
    position: 'absolute',
    bottom: 160,
    left: 14,
    right: 14,
    backgroundColor: 'rgba(14, 16, 36, 0.80)',
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderWidth: 1,
    borderColor: 'rgba(0, 240, 255, 0.35)',
    gap: 5,
  },
  hudRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 8,
  },
  hudPrimary: {
    color: '#FF6B9D',
    fontSize: 14,
    fontWeight: '800',
  },
  hudBadge: {
    color: '#FFD700',
    fontSize: 12,
    fontWeight: '700',
  },
  hudMetric: {
    color: 'rgba(255,255,255,0.65)',
    fontSize: 12,
  },
  hudVal: {
    color: '#FFF',
    fontWeight: '700',
  },
  hudCyan: {
    color: '#00F0FF',
    fontWeight: '800',
  },
  hudGreen: {
    color: '#00FF88',
    fontWeight: '800',
  },
  mesh3dHud: {
    position: 'absolute',
    bottom: 160,
    left: 14,
    right: 14,
    backgroundColor: 'rgba(8, 12, 28, 0.84)',
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderWidth: 1,
    borderColor: 'rgba(0, 240, 255, 0.45)',
    gap: 8,
  },
  studioBtn: {
    backgroundColor: '#00F0FF',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
  },
  scanBtn: {
    backgroundColor: '#00FF88',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
  },
  scanBanner: {
    position: 'absolute',
    alignSelf: 'center',
    width: '84%',
    backgroundColor: 'rgba(10, 14, 32, 0.90)',
    borderWidth: 1.5,
    borderColor: '#00FF88',
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 10,
    gap: 8,
  },
  scanTopRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  scanTitle: {
    color: '#00FF88',
    fontSize: 13,
    fontWeight: '800',
  },
  scanCancel: {
    color: '#FFF',
    fontSize: 14,
    fontWeight: '800',
    paddingHorizontal: 4,
  },
  scanTrack: {
    height: 5,
    backgroundColor: 'rgba(255,255,255,0.16)',
    borderRadius: 3,
    overflow: 'hidden',
  },
  scanFill: {
    height: '100%',
    backgroundColor: '#00F0FF',
    borderRadius: 3,
  },
  studioBtnText: {
    color: '#000',
    fontSize: 11,
    fontWeight: '900',
    letterSpacing: 0.4,
  },
  musclePillRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  musclePill: {
    backgroundColor: 'rgba(0, 240, 255, 0.14)',
    borderWidth: 1,
    borderColor: 'rgba(0, 240, 255, 0.35)',
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 8,
  },
  musclePillText: {
    color: '#FFF',
    fontSize: 11,
    fontWeight: '700',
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
