import { BoundingBox } from '../types/detection';

export interface ViewTransform {
  scale: number;
  offsetX: number;
  offsetY: number;
  frameWidth: number;
  mirror: boolean;
}

/**
 * Transform for an image displayed with resizeMode "cover" (camera preview)
 * inside a view of viewWidth x viewHeight.
 */
export function coverTransform(
  frameWidth: number,
  frameHeight: number,
  viewWidth: number,
  viewHeight: number,
  mirror = false,
): ViewTransform {
  if (frameWidth <= 0 || frameHeight <= 0 || viewWidth <= 0 || viewHeight <= 0) {
    return { scale: 1, offsetX: 0, offsetY: 0, frameWidth: 1, mirror };
  }
  const scale = Math.max(viewWidth / frameWidth, viewHeight / frameHeight);
  return {
    scale,
    offsetX: (viewWidth - frameWidth * scale) / 2,
    offsetY: (viewHeight - frameHeight * scale) / 2,
    frameWidth,
    mirror,
  };
}

/**
 * Transform for an image displayed with resizeMode "contain" (Analyze photo preview)
 * inside a view of viewWidth x viewHeight.
 */
export function containTransform(
  frameWidth: number,
  frameHeight: number,
  viewWidth: number,
  viewHeight: number,
): ViewTransform {
  if (frameWidth <= 0 || frameHeight <= 0 || viewWidth <= 0 || viewHeight <= 0) {
    return { scale: 1, offsetX: 0, offsetY: 0, frameWidth: 1, mirror: false };
  }
  const scale = Math.min(viewWidth / frameWidth, viewHeight / frameHeight);
  return {
    scale,
    offsetX: (viewWidth - frameWidth * scale) / 2,
    offsetY: (viewHeight - frameHeight * scale) / 2,
    frameWidth,
    mirror: false,
  };
}

export function applyTransform(box: BoundingBox, t: ViewTransform): BoundingBox {
  const x = t.mirror ? t.frameWidth - box.x - box.width : box.x;
  return {
    x: x * t.scale + t.offsetX,
    y: box.y * t.scale + t.offsetY,
    width: box.width * t.scale,
    height: box.height * t.scale,
  };
}

export function iouScore(a: BoundingBox, b: BoundingBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);

  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}
