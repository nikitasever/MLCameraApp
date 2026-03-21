import React, { useRef, useEffect, useState } from 'react';
import {
  View,
  StyleSheet,
  TouchableOpacity,
  Text,
  Alert,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  PhotoFile,
} from 'react-native-vision-camera';
import DetectionOverlay from '../components/DetectionOverlay';
import ModeSelector from '../components/ModeSelector';
import { useDetection } from '../hooks/useDetection';

const SNAPSHOT_INTERVAL_MS = 800;

const CameraScreen: React.FC = () => {
  const cameraRef = useRef<Camera>(null);
  const snapshotTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [frameSize, setFrameSize] = useState({ width: 1920, height: 1080 });

  const {
    results,
    settings,
    inferenceTime,
    fps,
    setMode,
    toggleCamera,
    processImage,
  } = useDetection();

  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice(settings.useBackCamera ? 'back' : 'front');

  useEffect(() => {
    if (!hasPermission) {
      requestPermission().then((granted) => {
        if (!granted) {
          Alert.alert(
            'Camera Permission',
            'Camera access is required for ML detection.',
          );
        }
      });
    }
  }, [hasPermission, requestPermission]);

  // Periodic snapshot for all modes
  useEffect(() => {
    snapshotTimerRef.current = setInterval(async () => {
      if (!cameraRef.current) return;
      try {
        const photo: PhotoFile = await cameraRef.current.takePhoto({
          qualityPrioritization: 'speed',
        });
        const uri = `file://${photo.path}`;
        setFrameSize({ width: photo.width, height: photo.height });
        await processImage(uri, photo.height);
      } catch {
        // Camera might not be ready
      }
    }, SNAPSHOT_INTERVAL_MS);

    return () => {
      if (snapshotTimerRef.current) {
        clearInterval(snapshotTimerRef.current);
        snapshotTimerRef.current = null;
      }
    };
  }, [settings.mode, processImage]);

  if (!hasPermission) {
    return (
      <View style={styles.centered}>
        <Text style={styles.permissionText}>
          Requesting camera permission...
        </Text>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.centered}>
        <Text style={styles.permissionText}>No camera device found</Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <Camera
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        photo={true}
        video={false}
        enableZoomGesture={true}
      />

      <DetectionOverlay
        results={results}
        frameWidth={frameSize.width}
        frameHeight={frameSize.height}
        inferenceTime={inferenceTime}
        fps={fps}
      />

      <View style={styles.bottomControls}>
        <ModeSelector currentMode={settings.mode} onModeChange={setMode} />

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
    bottom: 40,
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
