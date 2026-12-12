import { NativeModules } from 'react-native';
import RNFaceDetection, {
  FaceDetectionOptions,
} from '@react-native-ml-kit/face-detection';
import { DetectedFace, BoundingBox } from '../types/detection';

interface NativeFace {
  x: number;
  y: number;
  width: number;
  height: number;
  smilingProbability?: number;
  leftEyeOpenProbability?: number;
  rightEyeOpenProbability?: number;
  headEulerAngleX?: number;
  headEulerAngleY?: number;
  headEulerAngleZ?: number;
}

const NativeDetector: { detectFaces?: (uri: string) => Promise<NativeFace[]> } | undefined =
  NativeModules.MLObjectDetection;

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

export async function detectFaces(imageUri: string): Promise<DetectedFace[]> {
  if (NativeDetector?.detectFaces) {
    const nativeFaces = await NativeDetector.detectFaces(imageUri);
    return nativeFaces.map((f) => ({
      id: nextId(),
      boundingBox: { x: f.x, y: f.y, width: f.width, height: f.height },
      smilingProbability: f.smilingProbability,
      leftEyeOpenProbability: f.leftEyeOpenProbability,
      rightEyeOpenProbability: f.rightEyeOpenProbability,
      headEulerAngleX: f.headEulerAngleX,
      headEulerAngleY: f.headEulerAngleY,
      headEulerAngleZ: f.headEulerAngleZ,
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
