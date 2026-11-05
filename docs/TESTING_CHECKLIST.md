# SmartMood — Android Testing Checklist (to complete on your device)

**No Android emulator was run in the code-generation environment.** The items below are TEST PLANS, not claimed results. Fill them out after installing and launching on Windows 11.

| # | Test action | Expected behavior | Actual result / Pass? |
|---|---|---|---|
| 1 | Open root in Android Studio, sync Gradle | Gradle sync succeeds; no missing SDK | [ ] |
| 2 | Tap Run on emulator | SmartMood opens; AI model ready | [ ] |
| 3 | Tap Positive example + Analyze | Positive label likely; 3 score bars shown | [ ] |
| 4 | Tap Neutral example + Analyze | Neutral label likely; 3 bars | [ ] |
| 5 | Tap Negative example + Analyze | Negative label likely; 3 bars | [ ] |
| 6 | Analyze completely blank field | Prompt to enter a sentence | [ ] |
| 7 | Type a sentence, analyze, then edit | Old result panel disappears | [ ] |
| 8 | Tap Clear | Field empty and result hidden | [ ] |
| 9 | Disable Wi-Fi/mobile data and analyze | Predictions work offline | [ ] |
| 10 | Close/reopen app and analyze | No model loading crash | [ ] |
| 11 | Enter Roman Urdu / unknown vocabulary | May warn about unknown features / may misclassify; document actual behavior | [ ] |
| 12 | Portrait small-screen emulator | Input, buttons, result accessible by scrolling | [ ] |

## Screenshot evidence to capture

1. `01_android_studio_gradle_sync.png` — Project tree and successful sync/build.
2. `02_home_screen.png` — Initial SmartMood UI.
3. `03_positive_prediction.png` — Real positive inference.
4. `04_neutral_prediction.png` — Real neutral inference.
5. `05_negative_prediction.png` — Real negative inference.
6. `06_empty_input.png` — Error shown for blank input.
7. `07_offline_test.png` — Airplane mode and prediction visible.

You can capture an emulator screenshot from the emulator toolbar camera button or `adb exec-out screencap -p > screenshot.png` in PowerShell.

For any wrong predictions, record the input and model score instead of asserting full accuracy. The synthetic training dataset is NOT a reliable real-world benchmark.


## Android 16 KB memory-page compatibility (must verify after build)

- [ ] Confirm Gradle resolved `com.google.ai.edge.litert:litert:1.4.2`, not legacy `org.tensorflow:tensorflow-lite:2.17.0`.
- [ ] Analyze the generated debug APK in Android Studio (`Build > Analyze APK`). No native library should report 4 KB alignment.
- [ ] Check `zipalign -v -c -P 16 4 app/build/outputs/apk/debug/app-debug.apk` with Android Build Tools 35 or newer.
- [ ] Test on a 16 KB emulator if available (`adb shell getconf PAGE_SIZE` -> `16384`) and run three predictions.
- [ ] If any native .so still fails, record its filename and version before marking compliance complete.
