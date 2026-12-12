import { NativeModules } from 'react-native';
import { FaceMesh3DResult } from '../types/detection';

interface ExportObjResult {
  fileName: string;
  uri: string;
  vertexCount: number;
  triangleCount: number;
}

interface NativeFaceMesh3D {
  analyzeFace3D(uri: string): Promise<FaceMesh3DResult | null>;
  exportObj(
    landmarks: number[],
    vertexColors: number[] | null,
    hairColor: number[] | null,
    aspectRatio: number,
    fullHead: boolean,
    depthScale: number,
    subdivLevels: number,
  ): Promise<ExportObjResult>;
}

const Native: NativeFaceMesh3D | undefined = NativeModules.MLFaceMesh3D;

export async function analyzeFace3D(imageUri: string): Promise<FaceMesh3DResult | null> {
  if (!Native) return null;
  return Native.analyzeFace3D(imageUri);
}

export async function exportFaceObj(
  mesh: FaceMesh3DResult,
  fullHead = true,
  subdivLevels = 1,
): Promise<ExportObjResult> {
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
