import { NativeModules, Image } from 'react-native';
import { BoundingBox } from '../types/detection';

interface CensorResult {
  uri: string;
  galleryUri: string;
  fileName: string;
}

interface NativeImageTools {
  copyToClipboard(text: string): void;
  getImageSize(uri: string): Promise<{ width: number; height: number }>;
  censorAndSave(
    uri: string,
    boxes: BoundingBox[],
    style: 'blur' | 'pixel',
  ): Promise<CensorResult>;
}

const Native: NativeImageTools | undefined = NativeModules.MLImageTools;

export function copyToClipboard(text: string): void {
  Native?.copyToClipboard(text);
}

export async function getImageSize(uri: string): Promise<{ width: number; height: number }> {
  if (Native) {
    return Native.getImageSize(uri);
  }
  return new Promise((resolve, reject) => {
    Image.getSize(uri, (width, height) => resolve({ width, height }), reject);
  });
}

export async function censorAndSaveImage(
  uri: string,
  boxes: BoundingBox[],
  style: 'blur' | 'pixel' = 'blur',
): Promise<CensorResult> {
  if (!Native) {
    throw new Error('Native image tools module is unavailable');
  }
  return Native.censorAndSave(uri, boxes, style);
}

/** Detect URL, phone, or email in OCR text for quick actions. */
export function detectActionableLink(text: string): { type: 'url' | 'phone' | 'email'; value: string; href: string } | null {
  const trimmed = text.trim();
  const urlMatch = trimmed.match(/(?:https?:\/\/|www\.)[^\s]+/i);
  if (urlMatch) {
    const val = urlMatch[0];
    const href = val.startsWith('http') ? val : `https://${val}`;
    return { type: 'url', value: val, href };
  }
  const emailMatch = trimmed.match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i);
  if (emailMatch) {
    return { type: 'email', value: emailMatch[0], href: `mailto:${emailMatch[0]}` };
  }
  const phoneMatch = trimmed.match(/(?:\+?\d[\d\s\-()]{8,}\d)/);
  if (phoneMatch) {
    const clean = phoneMatch[0].replace(/[\s\-()]/g, '');
    if (clean.length >= 10 && clean.length <= 15) {
      return { type: 'phone', value: phoneMatch[0].trim(), href: `tel:${clean}` };
    }
  }
  return null;
}
