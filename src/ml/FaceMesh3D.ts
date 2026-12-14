import { NativeModules } from 'react-native';
import { Dense3DMMInfo, FaceMesh3DResult } from '../types/detection';

export interface ExportMeshResult {
  fileName: string;
  uri: string;
  vertexCount: number;
  triangleCount: number;
  format?: string;
  companionCount?: number;
}

interface NativeFaceMesh3D {
  analyzeFace3D(uri: string): Promise<FaceMesh3DResult | null>;
  lockScanFrame(tag: string): Promise<string | null>;
  startObject3DScan(): Promise<Dense3DMMInfo | null>;
  reconstructDense3DMM(
    imageUri: string | null,
    landmarks: number[],
    fullHead: boolean,
    depthScale: number,
  ): Promise<Dense3DMMInfo>;
  exportDenseModel(
    meshId: string,
    format: 'glb' | 'obj',
    ultraSubdiv: boolean,
  ): Promise<ExportMeshResult>;
  exportObj(
    landmarks: number[],
    vertexColors: number[] | null,
    hairColor: number[] | null,
    aspectRatio: number,
    fullHead: boolean,
    depthScale: number,
    subdivLevels: number,
  ): Promise<ExportMeshResult>;
}

const Native: NativeFaceMesh3D | undefined = NativeModules.MLFaceMesh3D;

export async function analyzeFace3D(imageUri: string): Promise<FaceMesh3DResult | null> {
  if (!Native) return null;
  return Native.analyzeFace3D(imageUri);
}

export async function lockScanFrame(tag: string): Promise<string | null> {
  if (!Native) return null;
  return Native.lockScanFrame(tag);
}

export async function startObject3DScan(): Promise<Dense3DMMInfo | null> {
  if (!Native) {
    throw new Error('Native 3D Object Scanner module is unavailable');
  }
  return Native.startObject3DScan();
}

export async function reconstructDense3DMM(
  mesh: FaceMesh3DResult,
  fullHead = true,
): Promise<Dense3DMMInfo> {
  if (!Native) {
    throw new Error('Native 3DMM module is unavailable');
  }
  return Native.reconstructDense3DMM(
    mesh.sourceImageUri ?? null,
    mesh.landmarks,
    fullHead,
    mesh.depthScale ?? 1.0,
  );
}

export async function exportDense3DModel(
  meshId: string,
  format: 'glb' | 'obj',
  ultraSubdiv = false,
): Promise<ExportMeshResult> {
  if (!Native) {
    throw new Error('Native 3DMM module is unavailable');
  }
  return Native.exportDenseModel(meshId, format, ultraSubdiv);
}

export async function exportFaceObj(
  mesh: FaceMesh3DResult,
  fullHead = true,
  subdivLevels = 1,
): Promise<ExportMeshResult> {
  if (!Native) {
    throw new Error('Native 3D Face Mesh module is unavailable');
  }
  const aspect = mesh.imageWidth > 0 ? mesh.imageHeight / mesh.imageWidth : 1;
  return Native.exportObj(
    mesh.landmarks,
    mesh.vertexColors ?? null,
    mesh.hairColor ?? null,
    aspect,
    fullHead,
    mesh.depthScale ?? 1.0,
    subdivLevels,
  );
}

export function formatBlendshapeName(raw: string): string {
  return raw
    .replace(/Left$/, ' L')
    .replace(/Right$/, ' R')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/^./, (c) => c.toUpperCase());
}

export interface BlendshapeGroup {
  title: string;
  color: string;
  items: { key: string; label: string; score: number }[];
}

export function groupBlendshapes(blendshapes: Record<string, number>): BlendshapeGroup[] {
  const entries = Object.entries(blendshapes).map(([key, score]) => ({
    key,
    label: formatBlendshapeName(key),
    score,
  }));

  const eyes = entries.filter((e) => e.key.startsWith('eye')).sort((a, b) => b.score - a.score);
  const brows = entries.filter((e) => e.key.startsWith('brow')).sort((a, b) => b.score - a.score);
  const mouth = entries
    .filter((e) => e.key.startsWith('mouth') || e.key.startsWith('jaw'))
    .sort((a, b) => b.score - a.score);
  const cheekNose = entries
    .filter((e) => e.key.startsWith('cheek') || e.key.startsWith('nose'))
    .sort((a, b) => b.score - a.score);

  return [
    { title: 'Eyes & Gaze', color: '#00F0FF', items: eyes },
    { title: 'Eyebrows', color: '#00BFFF', items: brows },
    { title: 'Mouth & Jaw', color: '#FFD700', items: mouth },
    { title: 'Cheeks & Nose', color: '#FF6B9D', items: cheekNose },
  ].filter((g) => g.items.length > 0);
}

export function topActiveBlendshapes(
  blendshapes: Record<string, number>,
  limit = 4,
  minScore = 0.12,
): { key: string; label: string; score: number }[] {
  return Object.entries(blendshapes)
    .filter(([, score]) => score >= minScore)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([key, score]) => ({ key, label: formatBlendshapeName(key), score }));
}
