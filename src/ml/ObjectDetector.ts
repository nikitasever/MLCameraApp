import { NativeModules } from 'react-native';
import RNImageLabeling from '@react-native-ml-kit/image-labeling';
import { DetectedObject } from '../types/detection';

interface NativeBox {
  label: string;
  confidence: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

const NativeDetector: { detect(uri: string, max: number): Promise<NativeBox[]> } | undefined =
  NativeModules.MLObjectDetection;

let idCounter = 0;
const nextId = () => `obj_${++idCounter}`;

/**
 * Detect objects with bounding boxes (native ML Kit Object Detection + Image Labeling).
 * Falls back to scene labels without boxes if the native module is unavailable.
 */
export async function detectObjects(
  imageUri: string,
  confidenceThreshold: number,
  maxResults: number,
): Promise<DetectedObject[]> {
  if (NativeDetector) {
    const boxes = await NativeDetector.detect(imageUri, maxResults);
    return boxes
      .filter((b) => b.confidence >= confidenceThreshold)
      .map((b) => ({
        id: nextId(),
        label: b.label,
        confidence: b.confidence,
        boundingBox: { x: b.x, y: b.y, width: b.width, height: b.height },
      }));
  }

  const labels = (await RNImageLabeling.label(imageUri))
    .filter((l) => l.confidence >= confidenceThreshold)
    .slice(0, maxResults);
  return labels.map((l) => ({
    id: nextId(),
    label: l.text,
    confidence: l.confidence,
    boundingBox: { x: 0, y: 0, width: 0, height: 0 },
  }));
}
