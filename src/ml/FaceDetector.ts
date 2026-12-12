import { NativeModules } from 'react-native';
import RNFaceDetection, {
  FaceDetectionOptions,
} from '@react-native-ml-kit/face-detection';
import { DetectedFace, BoundingBox, FaceContours, PupilData } from '../types/detection';

interface NativeFace {
  x: number;
  y: number;
  width: number;
  height: number;
  trackingId?: number;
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

const NativeDetector:
  | { detectFaces?: (uri: string, detailed: boolean) => Promise<NativeFace[]> }
  | undefined = NativeModules.MLObjectDetection;

let idCounter = 0;

function nextId(): string {
  return `face_${++idCounter}`;
}

const FACE_OPTIONS: FaceDetectionOptions = {
  performanceMode: 'accurate',
  landmarkMode: 'none',
  classificationMode: 'all',
  contourMode: 'none',
  minFaceSize: 0.05,
};

/**
 * Detect faces with full on-device biometrics (TFLite Age/Gender, pupils, gaze,
 * micro-expressions, symmetry, face shape, attention score, and contours).
 * Pass detailed=false when detecting all faces in a group photo (e.g. Privacy Blur).
 */
export async function detectFaces(
  imageUri: string,
  detailed = true,
): Promise<DetectedFace[]> {
  if (NativeDetector?.detectFaces) {
    const nativeFaces = await NativeDetector.detectFaces(imageUri, detailed);
    return nativeFaces.map((f) => ({
      id: nextId(),
      trackingId: f.trackingId,
      boundingBox: { x: f.x, y: f.y, width: f.width, height: f.height },
      smilingProbability: f.smilingProbability,
      leftEyeOpenProbability: f.leftEyeOpenProbability,
      rightEyeOpenProbability: f.rightEyeOpenProbability,
      headEulerAngleX: f.headEulerAngleX,
      headEulerAngleY: f.headEulerAngleY,
      headEulerAngleZ: f.headEulerAngleZ,
      estimatedAge: f.estimatedAge,
      estimatedGender: f.estimatedGender,
      genderConfidence: f.genderConfidence,
      leftPupil: f.leftPupil,
      rightPupil: f.rightPupil,
      gazeDirection: f.gazeDirection,
      mouthOpenRatio: f.mouthOpenRatio,
      expression: f.expression,
      symmetryScore: f.symmetryScore,
      faceShape: f.faceShape,
      attentionScore: f.attentionScore,
      contours: f.contours,
    }));
  }

  const faces = await RNFaceDetection.detect(imageUri, FACE_OPTIONS);

  return faces.map((face) => {
    const frame = face.frame;
    const boundingBox: BoundingBox = {
      x: frame.left,
      y: frame.top,
      width: frame.width,
      height: frame.height,
    };

    return {
      id: nextId(),
      boundingBox,
      smilingProbability: face.smilingProbability ?? undefined,
      leftEyeOpenProbability: face.leftEyeOpenProbability ?? undefined,
      rightEyeOpenProbability: face.rightEyeOpenProbability ?? undefined,
      headEulerAngleX: face.rotationX ?? undefined,
      headEulerAngleY: face.rotationY ?? undefined,
      headEulerAngleZ: face.rotationZ ?? undefined,
    };
  });
}
