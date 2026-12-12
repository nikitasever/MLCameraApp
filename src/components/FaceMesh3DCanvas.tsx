import { requireNativeComponent, ViewProps } from 'react-native';

export interface FaceMesh3DCanvasProps extends ViewProps {
  landmarks: number[];
  vertexColors?: number[];
  hairColor?: number[];
  mode?: 'overlay' | 'interactive3d';
  fitMode?: 'cover' | 'contain';
  renderStyle?: 'photo' | 'depth' | 'wireframe' | 'points';
  mirror?: boolean;
  fullHead?: boolean;
  depthScale?: number;
  subdivLevels?: number;
  frameWidth?: number;
  frameHeight?: number;
  autoRotate?: boolean;
  denseMeshId?: string | null;
}

const FaceMesh3DCanvas = requireNativeComponent<FaceMesh3DCanvasProps>('MLFaceMesh3DView');

export default FaceMesh3DCanvas;
