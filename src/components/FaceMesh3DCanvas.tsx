import { requireNativeComponent, ViewProps } from 'react-native';

export interface FaceMesh3DCanvasProps extends ViewProps {
  landmarks: number[];
  mode?: 'overlay' | 'interactive3d';
  fitMode?: 'cover' | 'contain';
  renderStyle?: 'depth' | 'wireframe' | 'points';
  mirror?: boolean;
  fullHead?: boolean;
  frameWidth?: number;
  frameHeight?: number;
  autoRotate?: boolean;
}

const FaceMesh3DCanvas = requireNativeComponent<FaceMesh3DCanvasProps>('MLFaceMesh3DView');

export default FaceMesh3DCanvas;
