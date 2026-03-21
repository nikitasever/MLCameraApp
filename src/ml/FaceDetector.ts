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
  performanceMode: 'accurate',
  landmarkMode: 'all',
  classificationMode: 'all',
  contourMode: 'all',
  minFaceSize: 0.1,
};

/**
 * Estimate age range based on face proportions and features.
 * This is a rough heuristic — not a trained model.
 * Uses face size ratio, eye openness, and smile as weak signals.
 */
function estimateAge(face: Face, imageHeight: number): string {
  const faceHeight = face.frame.height;
  const ratio = faceHeight / imageHeight;

  // Larger face relative to image = closer = can analyze better
  // Use face width/height ratio as a weak signal
  const aspectRatio = face.frame.width / face.frame.height;

  // Children tend to have rounder faces (aspect ratio closer to 1)
  // Elderly tend to have longer faces
  if (aspectRatio > 0.9 && ratio > 0.15) {
    return 'Child';
  } else if (aspectRatio > 0.85) {
    return 'Young';
  } else if (aspectRatio > 0.75) {
    return 'Adult';
  } else {
    return 'Senior';
  }
}

/**
 * Estimate gender based on face geometry.
 * Uses face aspect ratio and jaw contour spread.
 * This is a rough heuristic — for accurate results a trained model is needed.
 */
function estimateGender(face: Face): string {
  const aspectRatio = face.frame.width / face.frame.height;

  // Broader faces tend to correlate with male features
  // This is a very rough approximation
  const jawContour = face.contours?.face;
  if (jawContour && jawContour.points.length > 0) {
    const jawPoints = jawContour.points;
    const jawWidth = Math.abs(jawPoints[0].x - jawPoints[jawPoints.length - 1].x);
    const jawToFaceRatio = jawWidth / face.frame.width;

    if (jawToFaceRatio > 0.85 && aspectRatio > 0.82) {
      return 'Male';
    } else if (jawToFaceRatio < 0.75 || aspectRatio < 0.78) {
      return 'Female';
    }
  }

  // Fallback based on aspect ratio alone
  if (aspectRatio > 0.82) {
    return 'Male';
  } else {
    return 'Female';
  }
}

export async function detectFaces(
  imageUri: string,
  imageHeight: number = 1080,
): Promise<DetectedFace[]> {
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
      estimatedAge: estimateAge(face, imageHeight),
      estimatedGender: estimateGender(face),
    };
  });
}
