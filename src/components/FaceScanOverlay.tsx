import React, { useMemo } from 'react';
import { View, Text, StyleSheet, TouchableOpacity } from 'react-native';

export type GuidedScanStage = 'idle' | 'front' | 'left' | 'right' | 'up' | 'down' | 'done';

export interface FaceScanOverlayProps {
  stage: GuidedScanStage;
  progress: number; // 0..100 overall scan completion
  stageProgress: number; // 0..1 progress within active stage
  faceDetected: boolean;
  hintOverride?: string | null;
  topInset: number;
  bottomInset: number;
  onCancel: () => void;
}

const OVAL_W = 252;
const OVAL_H = 332;
const MASK_BORDER = 650;
const TICK_COUNT = 60;
const RING_RX = OVAL_W / 2 + 20;
const RING_RY = OVAL_H / 2 + 20;

const STAGE_META: Record<
  Exclude<GuidedScanStage, 'idle'>,
  { step: number; title: string; subtitle: string; arrow: string }
> = {
  front: {
    step: 1,
    title: 'Смотрите прямо',
    subtitle: 'Удерживайте лицо по центру овала',
    arrow: '◎',
  },
  left: {
    step: 2,
    title: 'Поверните голову влево',
    subtitle: 'Медленно поверните лицо влево',
    arrow: '←',
  },
  right: {
    step: 3,
    title: 'Поверните голову вправо',
    subtitle: 'Медленно поверните лицо вправо',
    arrow: '→',
  },
  up: {
    step: 4,
    title: 'Поднимите голову вверх',
    subtitle: 'Слегка приподнимите подбородок',
    arrow: '↑',
  },
  down: {
    step: 5,
    title: 'Наклоните голову вниз',
    subtitle: 'Слегка опустите подбородок',
    arrow: '↓',
  },
  done: {
    step: 5,
    title: 'Сканирование завершено',
    subtitle: 'Открываем 3DMM модель головы...',
    arrow: '✓',
  },
};

const STEP_LABELS = ['Прямо', 'Влево', 'Вправо', 'Вверх', 'Вниз'];

/**
 * Bank KYC / Apple Face ID style circular oval progress scanner overlay:
 * - Darkened vignette with smooth oval face cutout
 * - 60 radial progress ticks around the oval perimeter lighting up emerald green sector-by-sector
 * - Live 0%..100% progress bar, directional arrow cue, and 5-step tracker
 */
const FaceScanOverlay: React.FC<FaceScanOverlayProps> = ({
  stage,
  progress,
  stageProgress,
  faceDetected,
  hintOverride,
  topInset,
  bottomInset,
  onCancel,
}) => {
  const ticks = useMemo(() => {
    const arr: { idx: number; x: number; y: number; deg: number; sector: Exclude<GuidedScanStage, 'idle' | 'done'> }[] = [];
    for (let i = 0; i < TICK_COUNT; i++) {
      // Start at 12 o'clock (-PI/2) going clockwise
      const theta = (i / TICK_COUNT) * Math.PI * 2 - Math.PI / 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const x = RING_RX * cosT;
      const y = RING_RY * sinT;
      // Radial outward angle normal to the ellipse
      const normalRad = Math.atan2(sinT / RING_RY, cosT / RING_RX);
      const deg = (normalRad * 180) / Math.PI + 90;

      // Map 60 ticks to anatomical scan sectors around the oval:
      // Top (53..59, 0..6) = up | Right (7..22) = right | Bottom (23..36) = down | Left (37..52) = left
      let sector: Exclude<GuidedScanStage, 'idle' | 'done'> = 'up';
      if (i >= 7 && i <= 22) sector = 'right';
      else if (i >= 23 && i <= 36) sector = 'down';
      else if (i >= 37 && i <= 52) sector = 'left';
      arr.push({ idx: i, x, y, deg, sector });
    }
    return arr;
  }, []);

  if (stage === 'idle') return null;

  const meta = STAGE_META[stage];
  const pct = Math.max(0, Math.min(100, Math.round(progress)));
  const filledTicks = Math.round((pct / 100) * TICK_COUNT);

  const stageOrder: GuidedScanStage[] = ['front', 'left', 'right', 'up', 'down', 'done'];
  const currentRank = stageOrder.indexOf(stage);

  // Determine visual state for each of the 60 perimeter ticks
  const getTickState = (idx: number, sector: Exclude<GuidedScanStage, 'idle' | 'done'>) => {
    if (stage === 'done') return 'done';
    if (stage === 'front') {
      // Fill evenly around the ring while holding frontal alignment (0..20% = subtle pulse)
      const frontFill = Math.round(stageProgress * 12);
      if (idx % 5 === 0 && idx / 5 < frontFill) return 'done';
      return faceDetected ? 'active_soft' : 'pending';
    }
    const sectorRank = stageOrder.indexOf(sector);
    if (sectorRank < currentRank) return 'done';
    if (sector === stage) {
      // Progressively fill ticks inside the active directional sector
      let localIdx = 0;
      let localLen = 16;
      if (sector === 'left') {
        localIdx = idx - 37;
        localLen = 16;
      } else if (sector === 'right') {
        localIdx = idx - 7;
        localLen = 16;
      } else if (sector === 'down') {
        localIdx = idx - 23;
        localLen = 14;
      } else {
        localIdx = idx >= 53 ? idx - 53 : idx + 7;
        localLen = 14;
      }
      const litInSector = Math.round(stageProgress * localLen);
      if (localIdx < litInSector) return 'done';
      return 'active';
    }
    if (idx < filledTicks && currentRank >= 5) return 'done';
    return 'pending';
  };

  const ovalBorderColor =
    stage === 'done'
      ? '#00FF88'
      : !faceDetected
        ? '#FFB300'
        : stage === 'front'
          ? '#00F0FF'
          : 'rgba(0, 240, 255, 0.85)';

  return (
    <View style={styles.root} pointerEvents="box-none">
      {/* Smooth darkened vignette with true oval cutout */}
      <View style={styles.maskHost} pointerEvents="none">
        <View style={styles.vignetteRing} />
      </View>

      {/* Top instruction & percentage progress card */}
      <View style={[styles.topCard, { top: topInset + 14 }]} pointerEvents="none">
        <View style={styles.topHeaderRow}>
          <Text style={styles.badgeText}>
            {stage === 'done' ? '3D SCAN · ГОТОВО' : `3D СКАН · ШАГ ${meta.step}/5`}
          </Text>
          <Text style={[styles.pctText, stage === 'done' && { color: '#00FF88' }]}>{pct}%</Text>
        </View>

        <Text style={styles.instructionTitle}>
          {!faceDetected && stage !== 'done' ? 'Поместите лицо в овал' : meta.title}
        </Text>
        <Text style={styles.instructionSub}>
          {hintOverride ||
            (!faceDetected && stage !== 'done'
              ? 'Наведите камеру так, чтобы лицо было внутри рамки'
              : meta.subtitle)}
        </Text>

        {/* Smooth horizontal KYC progress bar */}
        <View style={styles.progressTrack}>
          <View
            style={[
              styles.progressFill,
              {
                width: `${pct}%`,
                backgroundColor: stage === 'done' ? '#00FF88' : '#00F0FF',
              },
            ]}
          />
        </View>
      </View>

      {/* Central oval frame + 60 radial progress ticks + directional arrow cue */}
      <View style={styles.ovalCenterWrap} pointerEvents="none">
        <View style={[styles.ovalBorder, { borderColor: ovalBorderColor }]} />

        {/* 60 radial FaceID / KYC progress ticks */}
        <View style={styles.ticksAnchor}>
          {ticks.map((t) => {
            const st = getTickState(t.idx, t.sector);
            const isDone = st === 'done';
            const isActive = st === 'active';
            const isSoft = st === 'active_soft';
            const h = isDone ? 18 : isActive ? 14 : 10;
            const w = isDone ? 3.5 : isActive ? 3 : 2.5;
            const bg = isDone
              ? '#00FF88'
              : isActive
                ? '#00F0FF'
                : isSoft
                  ? 'rgba(0, 240, 255, 0.55)'
                  : 'rgba(255, 255, 255, 0.22)';
            return (
              <View
                key={t.idx}
                style={[
                  styles.tick,
                  {
                    width: w,
                    height: h,
                    borderRadius: w / 2,
                    backgroundColor: bg,
                    transform: [
                      { translateX: t.x - w / 2 },
                      { translateY: t.y - h / 2 },
                      { rotate: `${t.deg}deg` },
                    ],
                  },
                ]}
              />
            );
          })}
        </View>

        {/* Directional cue badge */}
        {stage === 'done' ? (
          <View style={styles.doneBadge}>
            <Text style={styles.doneCheck}>✓</Text>
          </View>
        ) : (
          faceDetected && (
            <View
              style={[
                styles.arrowPill,
                stage === 'left' && styles.arrowLeft,
                stage === 'right' && styles.arrowRight,
                stage === 'up' && styles.arrowUp,
                stage === 'down' && styles.arrowDown,
              ]}
            >
              <Text style={styles.arrowText}>{meta.arrow}</Text>
            </View>
          )
        )}
      </View>

      {/* Bottom 5-step tracker + Cancel button */}
      <View style={[styles.bottomBar, { bottom: bottomInset + 22 }]}>
        <View style={styles.stepRow}>
          {STEP_LABELS.map((label, idx) => {
            const stepRank = idx;
            const completed = currentRank > stepRank || stage === 'done';
            const active = currentRank === stepRank && stage !== 'done';
            return (
              <View key={label} style={styles.stepItem}>
                <View
                  style={[
                    styles.stepDot,
                    completed && styles.stepDotDone,
                    active && styles.stepDotActive,
                  ]}
                />
                <Text
                  style={[
                    styles.stepLabel,
                    completed && styles.stepLabelDone,
                    active && styles.stepLabelActive,
                  ]}
                >
                  {label}
                </Text>
              </View>
            );
          })}
        </View>

        {stage !== 'done' && (
          <TouchableOpacity style={styles.cancelBtn} onPress={onCancel} activeOpacity={0.8}>
            <Text style={styles.cancelText}>Отмена</Text>
          </TouchableOpacity>
        )}
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  root: {
    ...StyleSheet.absoluteFillObject,
    zIndex: 40,
    justifyContent: 'center',
    alignItems: 'center',
  },
  maskHost: {
    ...StyleSheet.absoluteFillObject,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
  },
  vignetteRing: {
    width: OVAL_W + MASK_BORDER * 2,
    height: OVAL_H + MASK_BORDER * 2,
    borderRadius: OVAL_W / 2 + MASK_BORDER,
    borderWidth: MASK_BORDER,
    borderColor: 'rgba(6, 10, 22, 0.76)',
    backgroundColor: 'transparent',
  },
  topCard: {
    position: 'absolute',
    left: 20,
    right: 20,
    backgroundColor: 'rgba(12, 16, 34, 0.86)',
    borderRadius: 18,
    paddingHorizontal: 16,
    paddingVertical: 13,
    borderWidth: 1,
    borderColor: 'rgba(0, 240, 255, 0.30)',
  },
  topHeaderRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 4,
  },
  badgeText: {
    color: '#00F0FF',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.7,
  },
  pctText: {
    color: '#FFF',
    fontSize: 17,
    fontWeight: '900',
  },
  instructionTitle: {
    color: '#FFF',
    fontSize: 18,
    fontWeight: '800',
    textAlign: 'center',
  },
  instructionSub: {
    color: 'rgba(255,255,255,0.72)',
    fontSize: 12,
    textAlign: 'center',
    marginTop: 3,
    marginBottom: 10,
  },
  progressTrack: {
    height: 6,
    borderRadius: 3,
    backgroundColor: 'rgba(255,255,255,0.14)',
    overflow: 'hidden',
  },
  progressFill: {
    height: '100%',
    borderRadius: 3,
  },
  ovalCenterWrap: {
    width: OVAL_W,
    height: OVAL_H,
    alignItems: 'center',
    justifyContent: 'center',
  },
  ovalBorder: {
    width: OVAL_W,
    height: OVAL_H,
    borderRadius: OVAL_W / 2,
    borderWidth: 2.5,
  },
  ticksAnchor: {
    position: 'absolute',
    left: OVAL_W / 2,
    top: OVAL_H / 2,
    width: 0,
    height: 0,
  },
  tick: {
    position: 'absolute',
    left: 0,
    top: 0,
  },
  arrowPill: {
    position: 'absolute',
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(0, 240, 255, 0.24)',
    borderWidth: 1.5,
    borderColor: '#00F0FF',
    alignItems: 'center',
    justifyContent: 'center',
  },
  arrowLeft: {
    left: -14,
  },
  arrowRight: {
    right: -14,
  },
  arrowUp: {
    top: -14,
  },
  arrowDown: {
    bottom: -14,
  },
  arrowText: {
    color: '#FFF',
    fontSize: 22,
    fontWeight: '900',
  },
  doneBadge: {
    position: 'absolute',
    width: 72,
    height: 72,
    borderRadius: 36,
    backgroundColor: 'rgba(0, 255, 136, 0.92)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  doneCheck: {
    color: '#000',
    fontSize: 40,
    fontWeight: '900',
  },
  bottomBar: {
    position: 'absolute',
    left: 20,
    right: 20,
    alignItems: 'center',
    gap: 14,
  },
  stepRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    width: '100%',
    backgroundColor: 'rgba(12, 16, 34, 0.82)',
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.12)',
  },
  stepItem: {
    alignItems: 'center',
    gap: 4,
  },
  stepDot: {
    width: 10,
    height: 10,
    borderRadius: 5,
    backgroundColor: 'rgba(255,255,255,0.22)',
  },
  stepDotActive: {
    backgroundColor: '#00F0FF',
    transform: [{ scale: 1.25 }],
  },
  stepDotDone: {
    backgroundColor: '#00FF88',
  },
  stepLabel: {
    color: 'rgba(255,255,255,0.50)',
    fontSize: 10,
    fontWeight: '700',
  },
  stepLabelActive: {
    color: '#00F0FF',
  },
  stepLabelDone: {
    color: '#00FF88',
  },
  cancelBtn: {
    backgroundColor: 'rgba(255, 255, 255, 0.14)',
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.28)',
    paddingHorizontal: 28,
    paddingVertical: 11,
    borderRadius: 22,
  },
  cancelText: {
    color: '#FFF',
    fontSize: 14,
    fontWeight: '800',
  },
});

export default FaceScanOverlay;
