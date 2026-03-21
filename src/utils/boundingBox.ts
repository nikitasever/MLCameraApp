import { BoundingBox } from '../types/detection';

export function scaleBoundingBox(
  box: BoundingBox,
  scaleX: number,
  scaleY: number,
): BoundingBox {
  return {
    x: box.x * scaleX,
    y: box.y * scaleY,
    width: box.width * scaleX,
    height: box.height * scaleY,
  };
}

export function calculateOverlayPosition(
  box: BoundingBox,
  frameWidth: number,
  frameHeight: number,
  viewWidth: number,
  viewHeight: number,
): BoundingBox {
  const scaleX = viewWidth / frameWidth;
  const scaleY = viewHeight / frameHeight;
  return scaleBoundingBox(box, scaleX, scaleY);
}

export function iouScore(a: BoundingBox, b: BoundingBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);

  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = a.width * a.height;
  const areaB = b.width * b.height;
  const union = areaA + areaB - intersection;

  return union > 0 ? intersection / union : 0;
}
