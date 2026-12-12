const fs = require('fs');
const path = require('path');

const file = path.join(
  __dirname,
  '..',
  'node_modules',
  'react-native-vision-camera',
  'android',
  'src',
  'main',
  'java',
  'com',
  'mrousavy',
  'camera',
  'react',
  'CameraDevicesManager.kt',
);

if (!fs.existsSync(file)) {
  console.log('CameraDevicesManager.kt not found, skipping patch.');
  process.exit(0);
}

let src = fs.readFileSync(file, 'utf8');
let changed = false;

const initTarget = '        Log.i(TAG, "Successfully initialized!")';
const initReplacement =
  '        Log.i(TAG, "Successfully initialized!")\n' +
  '        if (reactContext.hasActiveReactInstance()) {\n' +
  '          sendAvailableDevicesChangedEvent()\n' +
  '        }';

if (!src.includes('if (reactContext.hasActiveReactInstance())') && src.includes(initTarget)) {
  src = src.replace(initTarget, initReplacement);
  changed = true;
}

const listenerTarget = '  fun addListener(eventName: String) {}';
const listenerReplacement =
  '  fun addListener(eventName: String) {\n' +
  '    if (cameraProvider != null && extensionsManager != null && reactContext.hasActiveReactInstance()) {\n' +
  '      sendAvailableDevicesChangedEvent()\n' +
  '    }\n' +
  '  }';

if (src.includes(listenerTarget)) {
  src = src.replace(listenerTarget, listenerReplacement);
  changed = true;
}

if (changed) {
  fs.writeFileSync(file, src, 'utf8');
  console.log('Patched CameraDevicesManager.kt for RN New Architecture async device init.');
} else {
  console.log('CameraDevicesManager.kt already patched.');
}
