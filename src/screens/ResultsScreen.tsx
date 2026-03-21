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
import { launchImageLibrary } from 'react-native-image-picker';
import { recognizeText } from '../ml/TextRecognizer';
import { detectFaces } from '../ml/FaceDetector';
import { DetectedText, DetectedFace, DetectionMode } from '../types/detection';

type AnalysisResult = {
  mode: DetectionMode;
  items: (DetectedText | DetectedFace)[];
  imageUri: string;
};

const ResultsScreen: React.FC = () => {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);

  const pickAndAnalyze = useCallback(async (mode: DetectionMode) => {
    try {
      const response = await launchImageLibrary({
        mediaType: 'photo',
        quality: 1,
      });

      if (response.didCancel || !response.assets?.[0]?.uri) return;

      const uri = response.assets[0].uri;
      setLoading(true);

      let items: (DetectedText | DetectedFace)[];
      if (mode === 'text') {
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
  }, []);

  const renderItem = ({ item }: { item: DetectedText | DetectedFace }) => {
    if ('text' in item) {
      return (
        <View style={styles.resultItem}>
          <Text style={styles.resultLabel}>Text</Text>
          <Text style={styles.resultValue}>{item.text}</Text>
        </View>
      );
    }
    return (
      <View style={styles.resultItem}>
        <Text style={styles.resultLabel}>Face</Text>
        <Text style={styles.resultValue}>
          {item.smilingProbability != null
            ? `Smile: ${Math.round(item.smilingProbability * 100)}%`
            : 'Detected'}
        </Text>
      </View>
    );
  };

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Analyze Image</Text>
      <Text style={styles.subtitle}>
        Pick a photo from gallery for detailed analysis
      </Text>

      <View style={styles.buttonRow}>
        <TouchableOpacity
          style={[styles.analyzeButton, { backgroundColor: '#FFD700' }]}
          onPress={() => pickAndAnalyze('text')}
          disabled={loading}
        >
          <Text style={styles.buttonText}>OCR Text</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.analyzeButton, { backgroundColor: '#FF6B9D' }]}
          onPress={() => pickAndAnalyze('faces')}
          disabled={loading}
        >
          <Text style={styles.buttonText}>Detect Faces</Text>
        </TouchableOpacity>
      </View>

      {loading && <Text style={styles.loading}>Analyzing...</Text>}

      {result && (
        <>
          <Image source={{ uri: result.imageUri }} style={styles.preview} />
          <Text style={styles.resultCount}>
            Found {result.items.length} {result.mode === 'text' ? 'lines' : 'faces'}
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
    paddingTop: 60,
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
    gap: 12,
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
    fontSize: 15,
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
    height: 200,
    borderRadius: 12,
    marginBottom: 12,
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
    minWidth: 40,
  },
  resultValue: {
    color: '#FFF',
    fontSize: 14,
    flex: 1,
  },
});

export default ResultsScreen;
