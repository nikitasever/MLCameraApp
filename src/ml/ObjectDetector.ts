import RNImageLabeling from '@react-native-ml-kit/image-labeling';
import { DetectedObject } from '../types/detection';

let idCounter = 0;

function nextId(): string {
  return `obj_${++idCounter}`;
}

/**
 * Detect objects using ML Kit Image Labeling.
 * Returns labels with confidence scores.
 * For bounding boxes, the smart mode combines this with face/text detection.
 */
export async function detectObjects(
  imageUri: string,
  confidenceThreshold: number,
  maxResults: number,
): Promise<DetectedObject[]> {
  const allLabels = await RNImageLabeling.label(imageUri);
  const labels = allLabels.filter((l: any) => l.confidence >= confidenceThreshold);

  const results: DetectedObject[] = [];

  for (let i = 0; i < Math.min(labels.length, maxResults); i++) {
    const label = labels[i];

    results.push({
      id: nextId(),
      label: label.text,
      confidence: label.confidence,
      boundingBox: { x: 0, y: 0, width: 0, height: 0 },
    });
  }

  return results;
}
