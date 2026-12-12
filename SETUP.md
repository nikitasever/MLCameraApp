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

# Android
npx react-native run-android

# iOS (macOS only)
cd ios && pod install && cd ..
npx react-native run-ios
```

## Notes
- The JS bundle is embedded into every APK (including debug), so the app starts without Metro.
  For live-reload development set `debuggableVariants` back to the default in `android/app/build.gradle`
  and run `npm start` + `adb reverse tcp:8081 tcp:8081`.
- Type check: `npm run typecheck`.
- Regression tests: `npm test`. Android EXIF test commands and device smoke checks are documented in [docs/TESTING.md](docs/TESTING.md).

## Architecture
- **Camera**: react-native-vision-camera v4 (periodic silent snapshots → ML Kit)
- **Objects**: ML Kit Object Detection (boxes) + Image Labeling per crop, native module `ObjectDetectionModule.kt`
- **Text Recognition**: Google ML Kit OCR (on-device)
- **Face Detection**: Google ML Kit Face Detection (on-device)
- All ML runs entirely on-device — no internet required
