import { detectFaces } from './FaceDetector';
import { recognizeText } from './TextRecognizer';
import { censorAndSaveImage } from '../utils/ImageTools';

/**
 * Fail closed: a failed detector must never be treated as an empty detection.
 * Saving is allowed only after BOTH detectors have completed successfully.
 * A null result means both succeeded but found nothing to redact.
 */
export async function blurPrivateImage(uri: string, style: 'blur' | 'pixel') {
  const [faces, texts] = await Promise.all([
    detectFaces(uri, false),
    recognizeText(uri),
  ]);
  const plates = texts.filter((text) => text.isLicensePlate);
  const boxes = [
    ...faces.map((face) => face.boundingBox),
    ...plates.map((plate) => plate.boundingBox),
  ];
  if (boxes.length === 0) return null;

  // Invalid detector output is not safe to silently omit from a privacy export.
  if (boxes.some((box) =>
    ![box.x, box.y, box.width, box.height].every(Number.isFinite)
    || box.width <= 0 || box.height <= 0)) {
    throw new Error('Invalid privacy detection coordinates; please retry.');
  }

  const saved = await censorAndSaveImage(uri, boxes, style);
  return { ...saved, faceCount: faces.length, plateCount: plates.length };
}
