import React from 'react';
import { StatusBar, View, StyleSheet } from 'react-native';
import { NavigationContainer } from '@react-navigation/native';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import CameraScreen from './screens/CameraScreen';
import ResultsScreen from './screens/ResultsScreen';
import SettingsScreen from './screens/SettingsScreen';
import { SettingsProvider } from './context/SettingsContext';

const Tab = createBottomTabNavigator();

const CameraIcon: React.FC<{ color: string }> = ({ color }) => (
  <View style={[iconStyles.cameraBody, { borderColor: color }]}>
    <View style={[iconStyles.cameraLens, { borderColor: color }]} />
  </View>
);

const AnalyzeIcon: React.FC<{ color: string }> = ({ color }) => (
  <View style={[iconStyles.scanFrame, { borderColor: color }]}>
    <View style={[iconStyles.scanLine, { backgroundColor: color }]} />
    <View style={[iconStyles.scanLineShort, { backgroundColor: color }]} />
  </View>
);

const SettingsIcon: React.FC<{ color: string }> = ({ color }) => (
  <View style={iconStyles.sliders}>
    <View style={iconStyles.sliderRow}>
      <View style={[iconStyles.sliderTrack, { backgroundColor: color }]} />
      <View style={[iconStyles.sliderDot, { backgroundColor: color, left: 4 }]} />
    </View>
    <View style={iconStyles.sliderRow}>
      <View style={[iconStyles.sliderTrack, { backgroundColor: color }]} />
      <View style={[iconStyles.sliderDot, { backgroundColor: color, right: 4 }]} />
    </View>
    <View style={iconStyles.sliderRow}>
      <View style={[iconStyles.sliderTrack, { backgroundColor: color }]} />
      <View style={[iconStyles.sliderDot, { backgroundColor: color, left: 8 }]} />
    </View>
  </View>
);

const App: React.FC = () => {
  return (
    <SafeAreaProvider>
      <SettingsProvider>
        <NavigationContainer>
          <StatusBar barStyle="light-content" backgroundColor="transparent" translucent />
          <Tab.Navigator
            screenOptions={{
              headerShown: false,
              tabBarStyle: {
                backgroundColor: '#1A1A2E',
                borderTopColor: 'rgba(255,255,255,0.08)',
              },
              tabBarActiveTintColor: '#00FF88',
              tabBarInactiveTintColor: 'rgba(255,255,255,0.4)',
              tabBarLabelStyle: {
                fontSize: 12,
                fontWeight: '600',
              },
            }}
          >
            <Tab.Screen
              name="Camera"
              component={CameraScreen}
              options={{
                tabBarLabel: 'Camera',
                tabBarIcon: ({ color }) => <CameraIcon color={color} />,
              }}
            />
            <Tab.Screen
              name="Results"
              component={ResultsScreen}
              options={{
                tabBarLabel: 'Analyze',
                tabBarIcon: ({ color }) => <AnalyzeIcon color={color} />,
              }}
            />
            <Tab.Screen
              name="Settings"
              component={SettingsScreen}
              options={{
                tabBarLabel: 'Settings',
                tabBarIcon: ({ color }) => <SettingsIcon color={color} />,
              }}
            />
          </Tab.Navigator>
        </NavigationContainer>
      </SettingsProvider>
    </SafeAreaProvider>
  );
};

const iconStyles = StyleSheet.create({
  cameraBody: {
    width: 22,
    height: 16,
    borderRadius: 4,
    borderWidth: 2,
    alignItems: 'center',
    justifyContent: 'center',
  },
  cameraLens: {
    width: 8,
    height: 8,
    borderRadius: 4,
    borderWidth: 2,
  },
  scanFrame: {
    width: 18,
    height: 20,
    borderRadius: 3,
    borderWidth: 2,
    justifyContent: 'center',
    paddingHorizontal: 3,
    gap: 3,
  },
  scanLine: {
    height: 2,
    borderRadius: 1,
    width: '100%',
  },
  scanLineShort: {
    height: 2,
    borderRadius: 1,
    width: '65%',
  },
  sliders: {
    width: 20,
    height: 18,
    justifyContent: 'space-between',
    paddingVertical: 2,
  },
  sliderRow: {
    height: 4,
    justifyContent: 'center',
  },
  sliderTrack: {
    height: 2,
    width: '100%',
    borderRadius: 1,
  },
  sliderDot: {
    position: 'absolute',
    width: 5,
    height: 5,
    borderRadius: 2.5,
  },
});

export default App;
