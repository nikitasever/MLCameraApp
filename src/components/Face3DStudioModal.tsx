import React, { useMemo, useState } from 'react';
import {
  Modal,
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ScrollView,
  Alert,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import FaceMesh3DCanvas from './FaceMesh3DCanvas';
import { FaceMesh3DResult } from '../types/detection';
import { exportFaceObj, groupBlendshapes } from '../ml/FaceMesh3D';

interface Face3DStudioModalProps {
  visible: boolean;
  mesh: FaceMesh3DResult | null;
  onClose: () => void;
}

type RenderStyle = 'photo' | 'depth' | 'wireframe' | 'points';
type QualityLevel = 0 | 1 | 2; // 0=Std (~2.2k), 1=HD (~8.8k), 2=Ultra (~35k .OBJ)
type InspectorTab = 'muscles' | 'geometry';

const QUALITY_LABELS: Record<QualityLevel, string> = {
  0: 'Std 2k',
  1: 'HD 9k',
  2: 'Ultra 35k',
};

const Face3DStudioModal: React.FC<Face3DStudioModalProps> = ({ visible, mesh, onClose }) => {
  const insets = useSafeAreaInsets();
  const [renderStyle, setRenderStyle] = useState<RenderStyle>('photo');
  const [fullHead, setFullHead] = useState(true);
  const [quality, setQuality] = useState<QualityLevel>(1);
  const [autoRotate, setAutoRotate] = useState(true);
  const [panelVisible, setPanelVisible] = useState(true);
  const [tab, setTab] = useState<InspectorTab>('muscles');
  const [onlyActive, setOnlyActive] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const groups = useMemo(
    () => (mesh ? groupBlendshapes(mesh.blendshapes) : []),
    [mesh],
  );

  const cycleQuality = () => {
    setQuality((q) => ((q + 1) % 3) as QualityLevel);
  };

  const handleExport = async () => {
    if (!mesh || exporting) return;
    setExporting(true);
    try {
      const res = await exportFaceObj(mesh, fullHead, quality);
      setToast(`Saved ${res.fileName} (${res.vertexCount}v / ${res.triangleCount}f)`);
      setTimeout(() => setToast(null), 4000);
    } catch (err) {
      Alert.alert('Export failed', `${err}`);
    } finally {
      setExporting(false);
    }
  };

  if (!mesh) return null;

  const g = mesh.geometry;
  const pose = mesh.pose;

  return (
    <Modal visible={visible} animationType="slide" onRequestClose={onClose}>
      <View style={[styles.container, { paddingTop: insets.top + 8, paddingBottom: insets.bottom + 8 }]}>
        {/* Header */}
        <View style={styles.header}>
          <View style={{ flex: 1 }}>
            <Text style={styles.title}>3D Head Studio</Text>
            <Text style={styles.sub}>
              {QUALITY_LABELS[quality]} · {mesh.profileCalibrated ? '3-Angle Calibrated' : `${mesh.landmarkCount} base pts`}
            </Text>
          </View>
          <View style={styles.headerActions}>
            <TouchableOpacity style={styles.qualBtn} onPress={cycleQuality}>
              <Text style={styles.qualText}>{QUALITY_LABELS[quality]}</Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[styles.exportBtn, exporting && { opacity: 0.6 }]}
              onPress={handleExport}
              disabled={exporting}
            >
              <Text style={styles.exportText}>{exporting ? '...' : '.OBJ'}</Text>
            </TouchableOpacity>
            <TouchableOpacity style={styles.closeBtn} onPress={onClose}>
              <Text style={styles.closeText}>✕</Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Interactive 360-degree 3D viewport */}
        <View style={[styles.viewport, !panelVisible && styles.viewportFull]}>
          <FaceMesh3DCanvas
            style={StyleSheet.absoluteFill}
            landmarks={mesh.landmarks}
            vertexColors={mesh.vertexColors}
            hairColor={mesh.hairColor}
            mode="interactive3d"
            renderStyle={renderStyle}
            fullHead={fullHead}
            depthScale={mesh.depthScale ?? 1.0}
            subdivLevels={quality}
            frameWidth={mesh.imageWidth}
            frameHeight={mesh.imageHeight}
            autoRotate={autoRotate}
          />
          <Text style={styles.gestureHint} pointerEvents="none">
            Drag to rotate 360° · Pinch to zoom · Double-tap to reset
          </Text>

          <View style={styles.styleBar}>
            <TouchableOpacity
              style={[styles.styleChip, fullHead && styles.headActive]}
              onPress={() => setFullHead((v) => !v)}
            >
              <Text style={[styles.styleChipText, fullHead && { color: '#000' }]}>
                {fullHead ? 'Head' : 'Face'}
              </Text>
            </TouchableOpacity>
            {(['photo', 'depth', 'wireframe', 'points'] as RenderStyle[]).map((s) => (
              <TouchableOpacity
                key={s}
                style={[styles.styleChip, renderStyle === s && styles.styleChipActive]}
                onPress={() => setRenderStyle(s)}
              >
                <Text style={[styles.styleChipText, renderStyle === s && { color: '#000' }]}>
                  {s === 'photo' ? 'Photo' : s === 'depth' ? '3D' : s === 'wireframe' ? 'Wire' : 'Pts'}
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
                  3D Anatomy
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

            <ScrollView style={styles.inspector} contentContainerStyle={{ paddingBottom: 24 }}>
              {tab === 'muscles' ? (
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
                    label="Mesh Density (.OBJ)"
                    value={`${QUALITY_LABELS[quality]} (${quality === 2 ? '2x' : quality === 1 ? '1x' : '0x'} Loop Subdiv + vn + RGB)`}
                  />
                  {mesh.depthScale != null && (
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
                  ) : (
                    <Text style={styles.noGeom}>Geometry metrics unavailable for this frame.</Text>
                  )}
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
    gap: 8,
  },
  title: {
    color: '#FFF',
    fontSize: 20,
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
    gap: 6,
  },
  qualBtn: {
    backgroundColor: 'rgba(255, 215, 0, 0.18)',
    borderWidth: 1,
    borderColor: '#FFD700',
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 10,
  },
  qualText: {
    color: '#FFD700',
    fontSize: 11,
    fontWeight: '800',
  },
  exportBtn: {
    backgroundColor: '#00FF88',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 10,
  },
  exportText: {
    color: '#000',
    fontSize: 12,
    fontWeight: '800',
  },
  closeBtn: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: 'rgba(255,255,255,0.12)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  closeText: {
    color: '#FFF',
    fontSize: 15,
    fontWeight: '700',
  },
  viewport: {
    height: '46%',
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
    backgroundColor: 'rgba(0,0,0,0.70)',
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
    maxWidth: '92%',
  },
  toastText: {
    color: '#000',
    fontSize: 12,
    fontWeight: '800',
  },
});

export default Face3DStudioModal;
