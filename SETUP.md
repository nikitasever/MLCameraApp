# ML Camera App — Setup Guide

## Prerequisites
- Node.js 18+
- JDK 17 (for Android)
- Android Studio with SDK 34
- Xcode 15+ (for iOS, macOS only)

## Installation

```bash
cd MLCameraApp

# Install dependencies
npm install

# Download TFLite model
# Place ssd_mobilenet_v2.tflite into assets/models/ssd_mobilenet.tflite
# Download from: https://tfhub.dev/tensorflow/lite-model/ssd_mobilenet_v1/1/metadata/2

# Android
npx react-native run-android

# iOS (macOS only)
cd ios && pod install && cd ..
npx react-native run-ios
```

## Additional dependencies to install manually

```bash
npm install react-native-image-picker @react-native-community/slider
```

## Model Setup
The app expects a TFLite model at `assets/models/ssd_mobilenet.tflite`.
You can download a pre-trained SSD MobileNet model from TensorFlow Hub.

## Architecture
- **Camera**: react-native-vision-camera v4 with frame processors
- **Object Detection**: TensorFlow Lite (SSD MobileNet, 80 COCO categories)
- **Text Recognition**: Google ML Kit OCR (on-device)
- **Face Detection**: Google ML Kit Face Detection (on-device)
- All ML runs entirely on-device — no internet required
