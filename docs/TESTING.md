# Privacy and camera regression checks

## Automated checks

Use Node >=22.11, install the locked dependencies, then run:

```sh
npm ci
npm run typecheck
npm test
```

The Jest suite covers:
- Privacy Blur: no save on either/both detector failures, wait for both detectors,
  face-only/plate-only/empty results, invalid boxes, both censor styles and save errors.
- Camera capture serialization: live, freeze and Analyze calls cannot overlap;
  a failed capture does not block later captures.
- Detection hook: frozen requests wait for live inference, latest queued mode wins,
  old camera/mode results cannot publish, resume cancels pending work, owned files
  are not deleted during inference, failures recover, and unmount suppresses updates.

Android bitmap/EXIF tests require JDK 17 and the Android SDK/NDK configured for this
project (see `android/build.gradle`). They use Robolectric, not an emulator:

```sh
cd android
./gradlew :app:testDebugUnitTest --tests com.mlcameraapptemp.UprightImageTest \
  --no-daemon -PreactNativeArchitectures=x86_64
```

The tests generate asymmetric images for all eight EXIF orientations, check exact
pixel placement, write/read real JPEG EXIF tags, and verify that downsampled detection
coordinates map back to the same pixels used for censoring. They do not require the
3DDFA model-preparation step. Initial execution downloads Gradle, Android build
dependencies, and Robolectric's Android runtime.

Both sets of checks run in `.github/workflows/regression-tests.yml` for pull requests.

## Device smoke checks (still required before release)

1. In Camera, repeatedly freeze during a slow analysis. The image must remain
   frozen; previous live results must not appear on it. The current mode must
   eventually produce results even if inference was busy at the moment of freezing.
2. While frozen, rapidly switch Objects -> OCR -> Faces -> Objects. Only the final
   mode's results should remain. Resume and flip the camera; no old results should
   reappear. Repeat while a detector is slow or returns an error.
3. Alternate Freeze, Resume and capture-to-Analyze. Check native logs for overlapping
   `takePhoto` errors, and verify front-camera mirroring on the frozen image.
4. Use photos containing both faces and readable license plates, including mirrored
   and transposed EXIF variants. Inspect saved gallery images: masks should follow
   the same upright coordinates as the displayed detections.
5. In a debug build, temporarily make either privacy detector reject. Privacy Blur
   must show an error and must not call the save operation, even if the other
   detector finds sensitive content. Remove fault injection afterward.
6. Verify legitimate empty results show a no-detections notice, not a success toast;
   ordinary successful exports should still save both faces and plates.

## Privacy limits and scope

Successful inference does **not** guarantee that every face or plate was detected,
that a license-plate pattern covers every country, or that blur/pixelation makes a
person unidentifiable. Inspect every export before sharing it. Fail-closed handling
prevents a detector error from being mistaken for a successful empty result; it does
not turn automatic detection into a privacy guarantee.

These changes do not add iOS native feature parity, production signing, a full
MediaStore reliability overhaul, or a new temporary-file retention policy.
