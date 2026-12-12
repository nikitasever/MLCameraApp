import React, { useState, useCallback } from 'react';
import {
  View,
  Text,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  Image,
  Alert,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { launchImageLibrary } from 'react-native-image-picker';
import { detectObjects } from '../ml/ObjectDetector';
import { recognizeText } from '../ml/TextRecognizer';
import { detectFaces } from '../ml/FaceDetector';
import { useAppSettings } from '../context/SettingsContext';
import {
  DetectedObject,
  DetectedText,
  DetectedFace,
  DetectionMode,
  DETECTION_COLORS,
} from '../types/detection';

type AnalysisItem = DetectedObject | DetectedText | DetectedFace;

type AnalysisResult = {
  mode: DetectionMode;
  items: AnalysisItem[];
  imageUri: string;
};

const ResultsScreen: React.FC = () => {
  const insets = useSafeAreaInsets();
  const { confidenceThreshold, maxResults } = useAppSettings();
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);

  const pickAndAnalyze = useCallback(
    async (mode: DetectionMode) => {
      try {
        const response = await launchImageLibrary({
          mediaType: 'photo',
          quality: 1,
        });

        if (response.didCancel || !response.assets?.[0]?.uri) return;

        const uri = response.assets[0].uri;
        setLoading(true);

        let items: AnalysisItem[];
        if (mode === 'objects') {
          items = await detectObjects(uri, confidenceThreshold, maxResults);
        } else if (mode === 'text') {
          items = await recognizeText(uri);
        } else {
          items = await detectFaces(uri);
        }

        setResult({ mode, items, imageUri: uri });
      } catch (err) {
        Alert.alert('Error', `Analysis failed: ${err}`);
      } finally {
        setLoading(false);
      }
    },
    [confidenceThreshold, maxResults],
  );

  const renderItem = ({ item }: { item: AnalysisItem }) => {
    if ('label' in item) {
      return (
        <View style={styles.resultItem}>
          <Text style={[styles.resultLabel, { color: DETECTION_COLORS.objects }]}>
            Object
          </Text>
          <Text style={styles.resultValue}>
            {item.label} ({Math.round(item.confidence * 100)}%)
          </Text>
        </View>
      );
    }
    if ('text' in item) {
      return (
        <View style={styles.resultItem}>
          <Text
            style={[
              styles.resultLabel,
              {
                color: item.isLicensePlate
                  ? DETECTION_COLORS.licensePlate
                  : DETECTION_COLORS.text,
              },
            ]}
          >
            {item.isLicensePlate ? 'Plate' : 'Text'}
          </Text>
          <Text style={styles.resultValue}>{item.text}</Text>
        </View>
      );
    }
    const parts: string[] = [];
    if (item.smilingProbability != null) {
      parts.push(`Smile: ${Math.round(item.smilingProbability * 100)}%`);
    }
    if (item.leftEyeOpenProbability != null && item.rightEyeOpenProbability != null) {
      const avg = (item.leftEyeOpenProbability + item.rightEyeOpenProbability) / 2;
      parts.push(`Eyes open: ${Math.round(avg * 100)}%`);
    }
    return (
      <View style={styles.resultItem}>
        <Text style={[styles.resultLabel, { color: DETECTION_COLORS.faces }]}>
          Face
        </Text>
        <Text style={styles.resultValue}>
          {parts.length > 0 ? parts.join(' \u00B7 ') : 'Detected'}
        </Text>
      </View>
    );
  };

  const countLabel =
    result?.mode === 'objects'
      ? 'objects'
      : result?.mode === 'text'
        ? 'lines'
        : 'faces';

  return (
    <View style={[styles.container, { paddingTop: insets.top + 16 }]}>
      <Text style={styles.title}>Analyze Image</Text>
      <Text style={styles.subtitle}>
        Pick a photo from gallery for detailed analysis
      </Text>

      <View style={styles.buttonRow}>
        <TouchableOpacity
          style={[styles.analyzeButton, { backgroundColor: DETECTION_COLORS.objects }]}
          onPress={() => pickAndAnalyze('objects')}
          disabled={loading}
        >
          <Text style={styles.buttonText}>Objects</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.analyzeButton, { backgroundColor: DETECTION_COLORS.text }]}
          onPress={() => pickAndAnalyze('text')}
          disabled={loading}
        >
          <Text style={styles.buttonText}>OCR Text</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.analyzeButton, { backgroundColor: DETECTION_COLORS.faces }]}
          onPress={() => pickAndAnalyze('faces')}
          disabled={loading}
        >
          <Text style={styles.buttonText}>Faces</Text>
        </TouchableOpacity>
      </View>

      {loading && <Text style={styles.loading}>Analyzing...</Text>}

      {result && (
        <>
          <Image
            source={{ uri: result.imageUri }}
            style={styles.preview}
            resizeMode="contain"
          />
          <Text style={styles.resultCount}>
            Found {result.items.length} {countLabel}
          </Text>
          <FlatList
            data={result.items}
            renderItem={renderItem}
            keyExtractor={(item) => item.id}
            style={styles.list}
          />
        </>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#1A1A2E',
    paddingHorizontal: 20,
  },
  title: {
    color: '#FFF',
    fontSize: 28,
    fontWeight: '800',
  },
  subtitle: {
    color: 'rgba(255,255,255,0.6)',
    fontSize: 14,
    marginTop: 4,
    marginBottom: 20,
  },
  buttonRow: {
    flexDirection: 'row',
    gap: 10,
    marginBottom: 20,
  },
  analyzeButton: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: 12,
    alignItems: 'center',
  },
  buttonText: {
    color: '#000',
    fontSize: 14,
    fontWeight: '700',
  },
  loading: {
    color: '#FFD700',
    textAlign: 'center',
    fontSize: 16,
    marginVertical: 20,
  },
  preview: {
    width: '100%',
    height: 220,
    borderRadius: 12,
    marginBottom: 12,
    backgroundColor: 'rgba(0,0,0,0.3)',
  },
  resultCount: {
    color: 'rgba(255,255,255,0.7)',
    fontSize: 13,
    marginBottom: 8,
  },
  list: {
    flex: 1,
  },
  resultItem: {
    backgroundColor: 'rgba(255,255,255,0.08)',
    padding: 14,
    borderRadius: 10,
    marginBottom: 8,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  resultLabel: {
    color: '#FFD700',
    fontSize: 12,
    fontWeight: '700',
    minWidth: 48,
  },
  resultValue: {
    color: '#FFF',
    fontSize: 14,
    flex: 1,
  },
});

export default ResultsScreen;
