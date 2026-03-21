export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectedObject {
  id: string;
  label: string;
  confidence: number;
  boundingBox: BoundingBox;
}

export interface DetectedText {
  id: string;
  text: string;
  boundingBox: BoundingBox;
  language?: string;
  isLicensePlate?: boolean;
}

export interface DetectedFace {
  id: string;
  boundingBox: BoundingBox;
  smilingProbability?: number;
  leftEyeOpenProbability?: number;
  rightEyeOpenProbability?: number;
  headEulerAngleX?: number;
  headEulerAngleY?: number;
  headEulerAngleZ?: number;
  estimatedAge?: string;
  estimatedGender?: string;
}

export type DetectionMode = 'objects' | 'text' | 'faces' | 'smart';

export type DetectionResult =
  | { mode: 'objects'; items: DetectedObject[] }
  | { mode: 'text'; items: DetectedText[] }
  | { mode: 'faces'; items: DetectedFace[] }
  | { mode: 'smart'; objects: DetectedObject[]; texts: DetectedText[]; faces: DetectedFace[] };

export interface DetectionSettings {
  mode: DetectionMode;
  confidenceThreshold: number;
  maxResults: number;
  useBackCamera: boolean;
}

export const DEFAULT_SETTINGS: DetectionSettings = {
  mode: 'smart',
  confidenceThreshold: 0.6,
  maxResults: 5,
  useBackCamera: true,
};

export const DETECTION_COLORS: Record<string, string> = {
  objects: '#00FF88',
  text: '#FFD700',
  faces: '#FF6B9D',
  smart: '#00BFFF',
  licensePlate: '#FF4500',
};

export const COCO_LABELS: string[] = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
  'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
  'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
  'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
  'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
  'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
  'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
  'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
  'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
  'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
  'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
  'scissors', 'teddy bear', 'hair drier', 'toothbrush',
];
