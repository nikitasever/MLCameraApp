export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface PupilData {
  x: number;
  y: number;
  normX: number;
  normY: number;
  radius: number;
}

export interface FaceContours {
  face?: Point2D[];
  leftEye?: Point2D[];
  rightEye?: Point2D[];
  leftEyebrow?: Point2D[];
  rightEyebrow?: Point2D[];
  nose?: Point2D[];
  upperLip?: Point2D[];
  lowerLip?: Point2D[];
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
  trackingId?: number;
  boundingBox: BoundingBox;
  smilingProbability?: number;
  leftEyeOpenProbability?: number;
  rightEyeOpenProbability?: number;
  headEulerAngleX?: number;
  headEulerAngleY?: number;
  headEulerAngleZ?: number;
  estimatedAge?: number;
  estimatedGender?: 'Male' | 'Female';
  genderConfidence?: number;
  leftPupil?: PupilData;
  rightPupil?: PupilData;
  gazeDirection?: string;
  mouthOpenRatio?: number;
  expression?: string;
  symmetryScore?: number;
  faceShape?: string;
  attentionScore?: number;
  contours?: FaceContours;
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
  pupil: '#00F0FF',
  mesh: '#00FF88',
};
