import React, { useEffect, useMemo, useState } from 'react';
import {
  Modal,
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ScrollView,
  Alert,
  ActivityIndicator,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import FaceMesh3DCanvas from './FaceMesh3DCanvas';
import { Dense3DMMInfo, FaceMesh3DResult } from '../types/detection';
import {
  exportDense3DModel,
  exportFaceObj,
  groupBlendshapes,
  reconstructDense3DMM,
} from '../ml/FaceMesh3D';

interface Face3DStudioModalProps {
  visible: boolean;
  mesh: FaceMesh3DResult | null;
  preloadedDense?: Dense3DMMInfo | null;
  onClose: () => void;
}

type RenderStyle = 'photo' | 'depth' | 'wireframe' | 'points';
type InspectorTab = 'muscles' | 'geometry';

const Face3DStudioModal: React.FC<Face3DStudioModalProps> = ({
  visible,
  mesh,
  preloadedDense = null,
  onClose,
}) => {
  const insets = useSafeAreaInsets();
  const isObjectMode = !mesh && Boolean(preloadedDense);
  const [renderStyle, setRenderStyle] = useState<RenderStyle>('photo');
  const [fullHead, setFullHead] = useState(true);
  const [ultraSubdiv, setUltraSubdiv] = useState(false); // false = base 3DMM/TSDF, true = 1x Loop Subdiv
  const [autoRotate, setAutoRotate] = useState(true);
  const [panelVisible, setPanelVisible] = useState(true);
  const [tab, setTab] = useState<InspectorTab>('muscles');
  const [onlyActive, setOnlyActive] = useState(false);

  const [denseInfo, setDenseInfo] = useState<Dense3DMMInfo | null>(null);
  const [buildingDense, setBuildingDense] = useState(false);
  const [denseError, setDenseError] = useState<string | null>(null);
  const [exportingFmt, setExportingFmt] = useState<'glb' | 'obj' | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const groups = useMemo(
    () => (mesh ? groupBlendshapes(mesh.blendshapes) : []),
    [mesh],
  );

  // Load preloaded 360° object mesh OR reconstruct 41k-vertex 3DDFA-V2 3DMM head when Studio opens
  useEffect(() => {
    if (!visible) {
      setDenseInfo(null);
      setDenseError(null);
      setBuildingDense(false);
      return;
    }

    if (preloadedDense && !mesh) {
      setDenseInfo(preloadedDense);
      setDenseError(null);
      setBuildingDense(false);
      setTab('geometry');
      return;
    }

    if (!mesh) {
      setDenseInfo(null);
      return;
    }

    let cancelled = false;
    setBuildingDense(true);
    setDenseError(null);

    reconstructDense3DMM(mesh, fullHead)
      .then((info) => {
        if (!cancelled) {
          setDenseInfo(info);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setDenseInfo(null);
          setDenseError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setBuildingDense(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [visible, mesh, preloadedDense, fullHead]);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 4500);
  };

  const handleExport = async (format: 'glb' | 'obj') => {
    if ((!mesh && !denseInfo) || exportingFmt) return;
    setExportingFmt(format);
    try {
      if (denseInfo) {
        const res = await exportDense3DModel(denseInfo.meshId, format, ultraSubdiv);
        const vK = (res.vertexCount / 1000).toFixed(1);
        const fK = (res.triangleCount / 1000).toFixed(1);
        const extra =
          format === 'obj' && res.companionCount
            ? ` + .mtl & HD .jpg`
            : format === 'glb'
              ? denseInfo.hasTexture
                ? ' (UV Photo embedded)'
                : ' (360° RGB vertex colors)'
              : '';
        showToast(`Saved ${res.fileName} (${vK}k v / ${fK}k f)${extra}`);
      } else if (mesh && format === 'obj') {
        const res = await exportFaceObj(mesh, fullHead, 2);
        showToast(`Saved ${res.fileName} (${res.vertexCount}v / ${res.triangleCount}f)`);
      } else {
        Alert.alert('3D loading', 'Wait a moment for 3D reconstruction to finish.');
      }
    } catch (err) {
      Alert.alert('Export failed', `${err}`);
    } finally {
      setExportingFmt(null);
    }
  };

  if (!mesh && !preloadedDense) return null;

  const g = mesh?.geometry;
  const pose = mesh?.pose;
  const displayVerts = denseInfo
    ? ultraSubdiv
      ? ((denseInfo.vertexCount * 4) / 1000).toFixed(1)
      : (denseInfo.vertexCount / 1000).toFixed(1)
    : '14';
  const displayTris = denseInfo
    ? ultraSubdiv
      ? ((denseInfo.triangleCount * 4) / 1000).toFixed(1)
      : (denseInfo.triangleCount / 1000).toFixed(1)
    : '28';

  return (
    <Modal visible={visible} animationType="slide" onRequestClose={onClose}>
      <View style={[styles.container, { paddingTop: insets.top + 8, paddingBottom: insets.bottom + 8 }]}>
        {/* Header */}
        <View style={styles.header}>
          <View style={{ flex: 1 }}>
            <Text style={styles.title} numberOfLines={1}>
              {isObjectMode ? '360° Object 3D' : '3DMM Studio'}
            </Text>
            <Text style={styles.sub} numberOfLines={1}>
              {buildingDense
                ? 'Running 3DDFA-V2...'
                : denseInfo
                  ? `${isObjectMode ? 'ARCore TSDF' : '3DDFA-V2'} · ${displayVerts}k v / ${displayTris}k f${denseInfo.hasTexture ? ' · UV' : ' · RGB'}`
                  : denseError
                    ? 'Fallback 478pt mesh'
                    : `${mesh?.landmarkCount ?? 0} base pts`}
            </Text>
          </View>
          <View style={styles.headerActions}>
            <TouchableOpacity
              style={[styles.qualBtn, ultraSubdiv && styles.qualBtnUltra]}
              onPress={() => setUltraSubdiv((v) => !v)}
            >
              <Text style={[styles.qualText, ultraSubdiv && { color: '#000' }]}>
                {ultraSubdiv ? '4x' : '1x'}
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[styles.exportBtn, (exportingFmt !== null || buildingDense) && { opacity: 0.55 }]}
              onPress={() => handleExport('glb')}
              disabled={exportingFmt !== null || buildingDense}
            >
              <Text style={styles.exportText}>{exportingFmt === 'glb' ? '...' : '.GLB'}</Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[styles.exportObjBtn, exportingFmt !== null && { opacity: 0.55 }]}
              onPress={() => handleExport('obj')}
              disabled={exportingFmt !== null}
            >
              <Text style={styles.exportObjText}>{exportingFmt === 'obj' ? '...' : '.OBJ'}</Text>
            </TouchableOpacity>
            <TouchableOpacity style={styles.closeBtn} onPress={onClose}>
              <Text style={styles.closeText}>✕</Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Interactive 360-degree 3D viewport */}
        <View style={[styles.viewport, (!panelVisible || isObjectMode) && styles.viewportFull]}>
          <FaceMesh3DCanvas
            style={StyleSheet.absoluteFill}
            landmarks={mesh?.landmarks ?? []}
            vertexColors={mesh?.vertexColors}
            hairColor={mesh?.hairColor}
            denseMeshId={denseInfo?.meshId ?? null}
            mode="interactive3d"
            renderStyle={renderStyle}
            fullHead={fullHead}
            depthScale={mesh?.depthScale ?? 1.0}
            subdivLevels={1}
            frameWidth={mesh?.imageWidth ?? 720}
            frameHeight={mesh?.imageHeight ?? 1280}
            autoRotate={autoRotate}
          />
          <Text style={styles.gestureHint} pointerEvents="none">
            Drag 360° · Pinch zoom · Double-tap reset
          </Text>

          {buildingDense && (
            <View style={styles.loadingPill} pointerEvents="none">
              <ActivityIndicator size="small" color="#00F0FF" />
              <Text style={styles.loadingText}>Building 3DDFA-V2 3DMM + UV Texture...</Text>
            </View>
          )}

          <View style={styles.styleBar}>
            {!isObjectMode && (
              <TouchableOpacity
                style={[styles.styleChip, fullHead && styles.headActive]}
                onPress={() => setFullHead((v) => !v)}
              >
                <Text style={[styles.styleChipText, fullHead && { color: '#000' }]}>
                  {fullHead ? 'Head' : 'Face'}
                </Text>
              </TouchableOpacity>
            )}
            {(['photo', 'depth', 'wireframe', 'points'] as RenderStyle[]).map((s) => (
              <TouchableOpacity
                key={s}
                style={[styles.styleChip, renderStyle === s && styles.styleChipActive]}
                onPress={() => setRenderStyle(s)}
              >
                <Text style={[styles.styleChipText, renderStyle === s && { color: '#000' }]}>
                  {s === 'photo'
                    ? isObjectMode
                      ? 'Color'
                      : 'UV Photo'
                    : s === 'depth'
                      ? 'Sculpt'
                      : s === 'wireframe'
                        ? 'Wire'
                        : 'Pts'}
                </Text>
              </TouchableOpacity>
            ))}
            <TouchableOpacity
              style={[styles.styleChip, autoRotate && styles.spinActive]}
              onPress={() => setAutoRotate((v) => !v)}
            >
              <Text style={[styles.styleChipText, autoRotate && { color: '#000' }]}>
                {autoRotate ? 'Spin' : 'Stop'}
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[styles.styleChip, !panelVisible && styles.styleChipActive]}
              onPress={() => setPanelVisible((v) => !v)}
            >
              <Text style={[styles.styleChipText, !panelVisible && { color: '#000' }]}>
                {panelVisible ? 'Full' : 'Panel'}
              </Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Inspector tabs & scrollable data (collapsible) */}
        {panelVisible && (
          <>
            {!isObjectMode && (
              <View style={styles.tabRow}>
                <TouchableOpacity
                  style={[styles.tabBtn, tab === 'muscles' && styles.tabBtnActive]}
                  onPress={() => setTab('muscles')}
                >
                  <Text style={[styles.tabText, tab === 'muscles' && styles.tabTextActive]}>
                    52 Facial Muscles
                  </Text>
                </TouchableOpacity>
                <TouchableOpacity
                  style={[styles.tabBtn, tab === 'geometry' && styles.tabBtnActive]}
                  onPress={() => setTab('geometry')}
                >
                  <Text style={[styles.tabText, tab === 'geometry' && styles.tabTextActive]}>
                    3DMM Specs
                  </Text>
                </TouchableOpacity>
                {tab === 'muscles' && (
                  <TouchableOpacity
                    style={[styles.filterChip, onlyActive && styles.filterChipActive]}
                    onPress={() => setOnlyActive((v) => !v)}
                  >
                    <Text style={[styles.filterText, onlyActive && { color: '#000' }]}>
                      {onlyActive ? 'Active' : 'All'}
                    </Text>
                  </TouchableOpacity>
                )}
              </View>
            )}

            <ScrollView
              style={isObjectMode ? styles.objectInspector : styles.inspector}
              contentContainerStyle={{ paddingBottom: 20 }}
            >
              {!isObjectMode && tab === 'muscles' ? (
                groups.map((grp) => {
                  const items = onlyActive ? grp.items.filter((i) => i.score >= 0.08) : grp.items;
                  if (items.length === 0) return null;
                  return (
                    <View key={grp.title} style={styles.groupBlock}>
                      <Text style={[styles.groupTitle, { color: grp.color }]}>{grp.title}</Text>
                      {items.map((item) => {
                        const pct = Math.round(item.score * 100);
                        return (
                          <View key={item.key} style={styles.barRow}>
                            <Text style={styles.barLabel} numberOfLines={1}>
                              {item.label}
                            </Text>
                            <View style={styles.barTrack}>
                              <View
                                style={[
                                  styles.barFill,
                                  { width: `${Math.min(100, Math.max(2, pct))}%`, backgroundColor: grp.color },
                                ]}
                              />
                            </View>
                            <Text style={styles.barPct}>{pct}%</Text>
                          </View>
                        );
                      })}
                    </View>
                  );
                })
              ) : (
                <View style={styles.geomCard}>
                  <GeomRow
                    label="3D Reconstruction Engine"
                    value={
                      denseInfo
                        ? `${denseInfo.engine} (${denseInfo.inferenceMs}ms)`
                        : denseError
                          ? `Fallback (${denseError.slice(0, 28)})`
                          : 'MediaPipe 478pt'
                    }
                  />
                  {denseInfo?.coveragePct != null && (
                    <GeomRow
                      label="360° Scan Coverage"
                      value={`${denseInfo.coveragePct}% (${denseInfo.framesFused ?? 0} depth keyframes)`}
                    />
                  )}
                  {denseInfo && (
                    <GeomRow
                      label="Export Density (.GLB / .OBJ)"
                      value={
                        ultraSubdiv
                          ? `~${(denseInfo.vertexCount * 4).toLocaleString()} v / ~${(denseInfo.triangleCount * 4).toLocaleString()} f (1x Loop)`
                          : `${denseInfo.vertexCount.toLocaleString()} v / ${denseInfo.triangleCount.toLocaleString()} f`
                      }
                    />
                  )}
                  <GeomRow
                    label="Color & Texture Format"
                    value={
                      denseInfo?.hasTexture
                        ? '1024×1024 HD JPEG (embedded in .GLB)'
                        : '360° Fused RGB Vertex Colors (COLOR_0 in .GLB)'
                    }
                  />
                  {mesh?.depthScale != null && (
                    <GeomRow
                      label="3D Depth Calibration"
                      value={`${mesh.depthScale.toFixed(2)}x${mesh.profileCalibrated ? ' (3-angle scan)' : ''}`}
                    />
                  )}
                  {pose && (
                    <GeomRow
                      label="3D Head Orientation"
                      value={`Yaw ${Math.round(pose.yaw ?? 0)}° · Pitch ${Math.round(pose.pitch ?? 0)}° · Roll ${Math.round(pose.roll ?? 0)}°`}
                    />
                  )}
                  {g ? (
                    <>
                      <GeomRow label="Face H/W Ratio" value={g.faceRatio.toFixed(2)} />
                      <GeomRow
                        label="Eye Width (L / R)"
                        value={`${Math.round(g.eyeWidthL * 100)}% / ${Math.round(g.eyeWidthR * 100)}%`}
                      />
                      <GeomRow
                        label="Eye Aperture (L / R)"
                        value={`${Math.round(g.eyeOpenL * 100)}% / ${Math.round(g.eyeOpenR * 100)}%`}
                      />
                      <GeomRow
                        label="Iris Distance (IPD)"
                        value={`${Math.round(g.ipdRatio * 100)}% of face`}
                      />
                      <GeomRow
                        label="Nose (Len / Width)"
                        value={`${Math.round(g.noseLength * 100)}% H / ${Math.round(g.noseWidth * 100)}% W`}
                      />
                      <GeomRow
                        label="Nose 3D Protrusion (Z)"
                        value={`${Math.round(g.noseDepth * 100)}%`}
                      />
                      <GeomRow
                        label="Mouth (Width / Open)"
                        value={`${Math.round(g.mouthWidth * 100)}% W / ${Math.round(g.mouthOpen * 100)}%`}
                      />
                      <GeomRow
                        label="Jaw Width"
                        value={`${Math.round(g.jawWidth * 100)}% of cheeks`}
                      />
                    </>
                  ) : !isObjectMode ? (
                    <Text style={styles.noGeom}>Geometry metrics unavailable for this frame.</Text>
                  ) : null}
                </View>
              )}
            </ScrollView>
          </>
        )}

        {toast && (
          <View style={styles.toast}>
            <Text style={styles.toastText}>{toast}</Text>
          </View>
        )}
      </View>
    </Modal>
  );
};

const GeomRow: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <View style={styles.geomRow}>
    <Text style={styles.geomLabel}>{label}</Text>
    <Text style={styles.geomVal}>{value}</Text>
  </View>
);

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0E1022',
    paddingHorizontal: 14,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 10,
    gap: 6,
  },
  title: {
    color: '#FFF',
    fontSize: 18,
    fontWeight: '800',
  },
  sub: {
    color: '#00F0FF',
    fontSize: 11,
    fontWeight: '600',
    marginTop: 2,
  },
  headerActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  qualBtn: {
    backgroundColor: 'rgba(255, 215, 0, 0.18)',
    borderWidth: 1,
    borderColor: '#FFD700',
    paddingHorizontal: 8,
    paddingVertical: 7,
    borderRadius: 10,
  },
  qualBtnUltra: {
    backgroundColor: '#FFD700',
  },
  qualText: {
    color: '#FFD700',
    fontSize: 11,
    fontWeight: '800',
  },
  exportBtn: {
    backgroundColor: '#00FF88',
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 10,
  },
  exportText: {
    color: '#000',
    fontSize: 11,
    fontWeight: '800',
  },
  exportObjBtn: {
    backgroundColor: 'rgba(0, 240, 255, 0.16)',
    borderWidth: 1,
    borderColor: '#00F0FF',
    paddingHorizontal: 9,
    paddingVertical: 7,
    borderRadius: 10,
  },
  exportObjText: {
    color: '#00F0FF',
    fontSize: 11,
    fontWeight: '800',
  },
  closeBtn: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: 'rgba(255,255,255,0.12)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  closeText: {
    color: '#FFF',
    fontSize: 14,
    fontWeight: '700',
  },
  viewport: {
    height: '48%',
    minHeight: 280,
    backgroundColor: '#070914',
    borderRadius: 16,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: 'rgba(0, 240, 255, 0.30)',
    marginBottom: 12,
  },
  viewportFull: {
    flex: 1,
    height: undefined,
    marginBottom: 4,
  },
  gestureHint: {
    position: 'absolute',
    top: 10,
    alignSelf: 'center',
    color: 'rgba(255,255,255,0.55)',
    fontSize: 11,
    backgroundColor: 'rgba(0,0,0,0.45)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 10,
  },
  loadingPill: {
    position: 'absolute',
    top: 40,
    alignSelf: 'center',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'rgba(10, 14, 34, 0.88)',
    borderWidth: 1,
    borderColor: 'rgba(0, 240, 255, 0.45)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 14,
  },
  loadingText: {
    color: '#00F0FF',
    fontSize: 11,
    fontWeight: '700',
  },
  styleBar: {
    position: 'absolute',
    bottom: 10,
    left: 6,
    right: 6,
    flexDirection: 'row',
    justifyContent: 'center',
    flexWrap: 'wrap',
    gap: 5,
  },
  styleChip: {
    backgroundColor: 'rgba(0,0,0,0.72)',
    paddingHorizontal: 9,
    paddingVertical: 6,
    borderRadius: 13,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.22)',
  },
  styleChipActive: {
    backgroundColor: '#00F0FF',
    borderColor: '#00F0FF',
  },
  spinActive: {
    backgroundColor: '#00FF88',
    borderColor: '#00FF88',
  },
  headActive: {
    backgroundColor: '#FF6B9D',
    borderColor: '#FF6B9D',
  },
  styleChipText: {
    color: '#FFF',
    fontSize: 11,
    fontWeight: '800',
  },
  tabRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 10,
    alignItems: 'center',
  },
  tabBtn: {
    flex: 1,
    paddingVertical: 9,
    borderRadius: 10,
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.07)',
  },
  tabBtnActive: {
    backgroundColor: 'rgba(0, 240, 255, 0.22)',
    borderWidth: 1,
    borderColor: '#00F0FF',
  },
  tabText: {
    color: 'rgba(255,255,255,0.65)',
    fontSize: 13,
    fontWeight: '700',
  },
  tabTextActive: {
    color: '#00F0FF',
  },
  filterChip: {
    paddingHorizontal: 12,
    paddingVertical: 9,
    borderRadius: 10,
    backgroundColor: 'rgba(255,255,255,0.08)',
  },
  filterChipActive: {
    backgroundColor: '#FFD700',
  },
  filterText: {
    color: '#FFF',
    fontSize: 12,
    fontWeight: '800',
  },
  inspector: {
    flex: 1,
  },
  objectInspector: {
    maxHeight: 205,
  },
  groupBlock: {
    marginBottom: 14,
    backgroundColor: 'rgba(255,255,255,0.04)',
    borderRadius: 12,
    padding: 12,
  },
  groupTitle: {
    fontSize: 12,
    fontWeight: '800',
    textTransform: 'uppercase',
    letterSpacing: 0.8,
    marginBottom: 8,
  },
  barRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 6,
  },
  barLabel: {
    color: 'rgba(255,255,255,0.85)',
    fontSize: 12,
    width: 120,
  },
  barTrack: {
    flex: 1,
    height: 7,
    backgroundColor: 'rgba(255,255,255,0.10)',
    borderRadius: 4,
    overflow: 'hidden',
  },
  barFill: {
    height: '100%',
    borderRadius: 4,
  },
  barPct: {
    color: '#FFF',
    fontSize: 11,
    fontWeight: '700',
    width: 34,
    textAlign: 'right',
  },
  geomCard: {
    backgroundColor: 'rgba(255,255,255,0.05)',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 6,
  },
  geomRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 10,
    borderBottomWidth: 1,
    borderBottomColor: 'rgba(255,255,255,0.06)',
    gap: 10,
  },
  geomLabel: {
    color: 'rgba(255,255,255,0.65)',
    fontSize: 12,
  },
  geomVal: {
    color: '#FFF',
    fontSize: 12,
    fontWeight: '700',
    textAlign: 'right',
    flexShrink: 1,
  },
  noGeom: {
    color: 'rgba(255,255,255,0.5)',
    paddingVertical: 16,
    textAlign: 'center',
  },
  toast: {
    position: 'absolute',
    bottom: 24,
    alignSelf: 'center',
    backgroundColor: 'rgba(0, 255, 136, 0.94)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 20,
    maxWidth: '94%',
  },
  toastText: {
    color: '#000',
    fontSize: 12,
    fontWeight: '800',
  },
});

export default Face3DStudioModal;
