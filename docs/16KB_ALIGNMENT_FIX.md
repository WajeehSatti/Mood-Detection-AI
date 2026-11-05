# 16 KB Alignment — SmartMood Fix

**Previous package:** `org.tensorflow:tensorflow-lite:2.17.0` uses `libtensorflowlite_jni.so`, for which 4 KB ELF LOAD alignment is a known issue.

**This package:** replaces that dependency in `app/build.gradle` with:

```groovy
implementation 'com.google.ai.edge.litert:litert:1.4.2'
implementation 'com.google.ai.edge.litert:litert-api:1.4.2'
```

This is the maintained LiteRT 1.x Interpreter API and retains the original `org.tensorflow.lite.Interpreter` import. The model file, input tensor format and Java implementation stay the same. Build with Android Gradle Plugin 8.7.3 (already in project).

16 KB requirements concern two separate details:

1. **ELF LOAD alignment** inside `.so` files: must be 0x4000 / 2**14 or greater.
2. **APK ZIP alignment** for uncompressed .so entries: must be 16 KB on disk.

Upgrading AGP alone cannot fix a 4 KB-aligned precompiled .so, so the runtime migration is necessary. Compressed native-lib packaging or `android:pageSizeCompat` do not truly repair ELF alignment.

## On Windows 11

1. Extract and open the NEW ZIP; don't reuse the old project folder.
2. File > Sync Project with Gradle Files; Build > Clean Project; Build > Rebuild Project.
3. Build > Analyze APK > `app/build/outputs/apk/debug/app-debug.apk`; inspect alignment for every file inside `lib/`.
4. With Android Build Tools 35+: `zipalign -v -c -P 16 4 app/build/outputs/apk/debug/app-debug.apk`.
5. Optionally test on a 16 KB emulator; `adb shell getconf PAGE_SIZE` should be `16384`.

**Status:** Dependency-level issue corrected in the sources; APK/device compatibility NOT directly verified because no Android build environment is available here.

References:
- https://developer.android.com/guide/practices/page-sizes
- https://github.com/tensorflow/tensorflow/issues/96602
- https://github.com/google-ai-edge/LiteRT/issues/2752
- https://ai.google.dev/edge/litert/android
