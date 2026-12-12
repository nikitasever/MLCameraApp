import TextRecognition from '@react-native-ml-kit/text-recognition';
import { DetectedText, BoundingBox } from '../types/detection';

let idCounter = 0;

function nextId(): string {
  return `txt_${++idCounter}`;
}

// License plate patterns for various countries
const LICENSE_PLATE_PATTERNS = [
  // Russian: А123БВ77, А123БВ777
  /^[АВЕКМНОРСТУХ]\d{3}[АВЕКМНОРСТУХ]{2}\d{2,3}$/i,
  // European general: XX-999-XX, 999-XXX-99
  /^[A-Z]{1,3}[\s-]?\d{2,4}[\s-]?[A-Z]{1,3}$/i,
  // US-style: ABC-1234, ABC 1234
  /^[A-Z]{2,3}[\s-]?\d{3,4}$/i,
  // Numeric-alpha mix (general)
  /^\d{1,4}[\s-]?[A-Z]{2,3}[\s-]?\d{1,4}$/i,
];

// OCR often returns Latin letters that look identical to Cyrillic plate letters.
const LATIN_TO_CYRILLIC: Record<string, string> = {
  A: 'А', B: 'В', E: 'Е', K: 'К', M: 'М', H: 'Н', O: 'О', P: 'Р', C: 'С', T: 'Т', Y: 'У', X: 'Х',
};

function isLicensePlate(text: string): boolean {
  const cleaned = text.trim().replace(/\s+/g, '');
  if (cleaned.length < 4 || cleaned.length > 12) return false;
  const cyr = cleaned.toUpperCase().replace(/[A-Z]/g, (c) => LATIN_TO_CYRILLIC[c] ?? c);
  if (LICENSE_PLATE_PATTERNS[0].test(cyr)) return true;
  if (cleaned.length < 4 || cleaned.length > 12) return false;

  return LICENSE_PLATE_PATTERNS.some(pattern => pattern.test(cleaned));
}

export async function recognizeText(imageUri: string): Promise<DetectedText[]> {
  const result = await TextRecognition.recognize(imageUri);
  const detections: DetectedText[] = [];

  for (const block of result.blocks) {
    for (const line of block.lines) {
      const frame = line.frame;
      if (!frame) continue;

      const boundingBox: BoundingBox = {
        x: frame.left,
        y: frame.top,
        width: frame.width,
        height: frame.height,
      };

      const plateDetected = isLicensePlate(line.text);

      detections.push({
        id: nextId(),
        text: line.text,
        boundingBox,
        language: block.recognizedLanguages?.[0]?.languageCode,
        isLicensePlate: plateDetected,
      });
    }
  }

  // Sort: license plates first
  detections.sort((a, b) => {
    if (a.isLicensePlate && !b.isLicensePlate) return -1;
    if (!a.isLicensePlate && b.isLicensePlate) return 1;
    return 0;
  });

  return detections;
}
