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

export interface Face3DGeometry {
  faceRatio: number;
  eyeWidthL: number;
  eyeWidthR: number;
  eyeOpenL: number;
  eyeOpenR: number;
  ipdRatio: number;
  noseLength: number;
  noseWidth: number;
  noseDepth: number;
  profileProjection?: number;
  mouthWidth: number;
  mouthOpen: number;
  jawWidth: number;
}

export interface FaceMesh3DResult {
  imageWidth: number;
  imageHeight: number;
  sourceImageUri?: string;
  landmarkCount: number;
  landmarks: number[]; // flat [x0, y0, z0, ...] (478 * 3)
  vertexColors?: number[]; // flat [r0, g0, b0, ...] in 0..1
  hairColor?: number[]; // [r, g, b] in 0..1
  depthScale?: number; // calibrated from 3-angle profile scan (default 1.0)
  profileCalibrated?: boolean;
  blendshapes: Record<string, number>;
  pose?: { yaw?: number; pitch?: number; roll?: number };
  geometry?: Face3DGeometry;
}

export interface Dense3DMMInfo {
  meshId: string;
  vertexCount: number;
  triangleCount: number;
  hasTexture: boolean;
  fullHead: boolean;
  engine: string;
  inferenceMs: number;
  framesFused?: number;
  coveragePct?: number;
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

export type DetectionMode = 'objects' | 'text' | 'faces' | 'mesh3d' | 'smart';

export type DetectionResult =
  | { mode: 'objects'; items: DetectedObject[] }
  | { mode: 'text'; items: DetectedText[] }
  | { mode: 'faces'; items: DetectedFace[] }
  | { mode: 'mesh3d'; mesh: FaceMesh3DResult | null }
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
  mesh3d: '#00F0FF',
  smart: '#00BFFF',
  licensePlate: '#FF4500',
  pupil: '#00F0FF',
  mesh: '#00FF88',
};
