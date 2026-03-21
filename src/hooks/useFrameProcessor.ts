import { useCallback } from 'react';
import { Frame } from 'react-native-vision-camera';

interface UseFrameProcessorOptions {
  onObjectFrame: (data: ArrayBuffer, width: number, height: number) => void;
  onImageCapture: (uri: string) => Promise<void>;
  mode: 'objects' | 'text' | 'faces';
}

export function useFrameProcessorCallback(options: UseFrameProcessorOptions) {
  const { onObjectFrame, onImageCapture, mode } = options;

  const onFrame = useCallback(
    (frame: Frame) => {
      'worklet';
      if (mode === 'objects') {
        // For TFLite object detection, we pass raw frame data
        // The frame processor plugin handles buffer conversion
        const buffer = frame.toArrayBuffer();
        onObjectFrame(buffer, frame.width, frame.height);
      }
      // For text and face detection, we use periodic snapshots
      // handled by the camera's photo capture in CameraScreen
    },
    [mode, onObjectFrame],
  );

  return onFrame;
}
