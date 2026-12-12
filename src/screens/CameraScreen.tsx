import React, { useRef, useEffect, useState } from 'react';
import {
  View,
  StyleSheet,
  TouchableOpacity,
  Text,
  Linking,
  AppState,
} from 'react-native';
import { useIsFocused } from '@react-navigation/native';
import {
  Camera,
  useCameraDevice,
  useCameraDevices,
  useCameraPermission,
} from 'react-native-vision-camera';
import DetectionOverlay from '../components/DetectionOverlay';
import ModeSelector from '../components/ModeSelector';
import { useDetection } from '../hooks/useDetection';
import { useAppSettings } from '../context/SettingsContext';
import { deleteTempPhoto } from '../utils/CacheManager';

const SNAPSHOT_INTERVAL_MS = 600;

const CameraScreen: React.FC = () => {
  const cameraRef = useRef<Camera>(null);
  const [frameSize, setFrameSize] = useState({ width: 1080, height: 1920 });
  const [appActive, setAppActive] = useState(AppState.currentState === 'active');
  const isFocused = useIsFocused();
  const { showStats } = useAppSettings();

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
  const isActive = isFocused && appActive;

  useEffect(() => {
    const sub = AppState.addEventListener('change', (st) => setAppActive(st === 'active'));
    return () => sub.remove();
  }, []);

  useEffect(() => {
    if (!hasPermission) {
      requestPermission().then((granted) => setPermissionDenied(!granted));
    }
  }, [hasPermission, requestPermission]);

  // Sequential capture loop: next snapshot only after the previous one is processed,
  // and only while the screen is visible. Always cleaned up on unmount.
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
            // ML Kit applies EXIF rotation, so coordinates are in the upright image.
            const portrait = photo.orientation.startsWith('portrait');
            const long = Math.max(photo.width, photo.height);
            const short = Math.min(photo.width, photo.height);
            setFrameSize(portrait ? { width: short, height: long } : { width: long, height: short });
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

  if (!hasPermission) {
    return (
      <View style={styles.centered}>
        <Text style={styles.permissionText}>
          {permissionDenied
            ? 'Camera access is required for ML detection.'
            : 'Requesting camera permission...'}
        </Text>
        {permissionDenied && (
          <TouchableOpacity style={styles.flipButton} onPress={() => Linking.openSettings()}>
            <Text style={styles.flipText}>OPEN SETTINGS</Text>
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
      <Camera
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={isActive}
        photo={true}
        video={false}
        enableZoomGesture={true}
        resizeMode="cover"
        photoQualityBalance="speed"
      />

      <DetectionOverlay
        results={results}
        frameWidth={frameSize.width}
        frameHeight={frameSize.height}
        inferenceTime={inferenceTime}
        fps={fps}
        mirror={!useBackCamera}
        showStats={showStats}
      />

      <View style={styles.bottomControls}>
        <ModeSelector currentMode={mode} onModeChange={setMode} />

        <TouchableOpacity style={styles.flipButton} onPress={toggleCamera}>
          <Text style={styles.flipText}>FLIP</Text>
        </TouchableOpacity>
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
  },
  permissionText: {
    color: '#FFF',
    fontSize: 16,
  },
  bottomControls: {
    position: 'absolute',
    bottom: 24,
    left: 0,
    right: 0,
    alignItems: 'center',
  },
  flipButton: {
    marginTop: 12,
    backgroundColor: 'rgba(255,255,255,0.2)',
    paddingHorizontal: 24,
    paddingVertical: 10,
    borderRadius: 20,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.3)',
  },
  flipText: {
    color: '#FFF',
    fontSize: 14,
    fontWeight: '700',
  },
});

export default CameraScreen;
