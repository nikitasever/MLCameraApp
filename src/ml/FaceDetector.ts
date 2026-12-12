import RNFaceDetection, {
  FaceDetectionOptions,
  Face,
} from '@react-native-ml-kit/face-detection';
import { DetectedFace, BoundingBox } from '../types/detection';

let idCounter = 0;

function nextId(): string {
  return `face_${++idCounter}`;
}

const FACE_OPTIONS: FaceDetectionOptions = {
  performanceMode: 'fast',
  landmarkMode: 'none',
  classificationMode: 'all',
  contourMode: 'none',
  minFaceSize: 0.1,
};

export async function detectFaces(imageUri: string): Promise<DetectedFace[]> {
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
