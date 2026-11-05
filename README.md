# SmartMood — Offline Sentiment Analyzer (Java + TensorFlow Lite)

**Android Assignment No. 2 | AI-Based Mini Application Development**  
**Student:** Wajeeh Satti | **Registration:** 242201074  
**Submitted to:** Sir Uzair

SmartMood is a beginner-to-intermediate Android mini-project. Users type a short **English** sentence and tap **Analyze sentiment**. A real on-device **TensorFlow Lite neural-network** model returns three class scores: **negative, neutral, and positive**. The app displays the top class with colorful score bars. It has example buttons, an empty-input warning, and Clear.

**Status:** All source files, Java/XML interface, trained `.tflite` file and Gradle configuration are included. The model structure and training weights have been checked offline. **The Android Studio Gradle build, app launch, and device inference have NOT been verified in the packaging environment.** Run the app on your Windows 11 PC before submission and capture genuine screenshots. No screenshots are fabricated or represented as completed tests.

## 1. Prerequisites on Windows 11

- Android Studio with Android SDK **API 35** installed. The app's target SDK is 34; minimum Android version is API 26 (Android 8.0).
- Android Studio **Gradle JDK 17** (File → Settings → Build, Execution, Deployment → Build Tools → Gradle → Gradle JDK).
- Internet **for the first Gradle dependency download**. No internet permission or connection is needed for **sentiment inference** after the app is installed.
- Android emulator (e.g. Pixel phone, API 30+) or USB-debugging-enabled physical phone.
- Gradle version **8.9**; Android Gradle Plugin **8.7.3**; TensorFlow Lite library **2.17.0**.

## 2. Open and run in Android Studio

1. Extract `SmartMood_Java_TFLite_AndroidStudio_Project.zip` with **Extract All**.
2. In **Android Studio → File → Open**, select the extracted **`SmartMood_Android_Project`** folder (the one containing `settings.gradle`, **not** the `app` directory).
3. If asked, select **Trust Project**. Make sure Android Studio is online for Gradle dependency resolution.
4. Run **File → Sync Project with Gradle Files** (or **Ctrl+Shift+A** → search that exact action).
5. If SDK 35 is missing, Android Studio will ask to install it. Confirm. Set **Gradle JDK = 17** if synchronization fails due to Java version.
6. Create an emulator in **Tools → Device Manager**, or connect a physical phone via USB debugging.
7. Select the `app` run configuration, then press **▶ Run (Shift+F10)**.
8. Tap **Positive**, **Neutral**, or **Negative** for an example; tap **Analyze sentiment** to run the actual TFLite neural network. Then try your own short sentence, Clear, and airplane mode.

### If Gradle sync fails

- Confirm you opened the **root** `SmartMood_Android_Project` folder.
- Confirm SDK Platform 35 is installed via **Tools → SDK Manager**.
- Confirm Gradle JDK is **17** (Android Studio's embedded JDK may also work).
- Switch Gradle **Offline work** off for first download.
- Open **Build → Build Output** and copy the **first full error**, not only the preview-pane warning.
- If Android Studio says *“Design editor is unavailable until next Gradle sync”*, sync with **Ctrl+Shift+A → Sync Project with Gradle Files**; it is not necessarily an XML error.
- If using a corporate network, ensure Gradle and Maven URLs are reachable.

**Gradle wrapper note:** This ZIP contains a transparent **nonstandard** minimal Gradle bootstrap JAR plus its source at `gradle/wrapper/GradleWrapperMain.java`, because the generation environment lacks the official wrapper binary. It downloads the *official Gradle 8.9 distribution* from `services.gradle.org`. After installing Gradle, replace the bootstrap with the official wrapper by running `gradle wrapper --gradle-version 8.9` from the project directory. See `gradle/wrapper/README.txt`. For security, review any wrapper code before running it.


## 2A. Android 16 KB Page-Size Compatibility (important)

The first SmartMood package used `org.tensorflow:tensorflow-lite:2.17.0`. That
older runtime includes native `libtensorflowlite_jni.so` builds with 4 KB ELF
LOAD alignment. Android Studio may warn **'APK app-debug.apk is not compatible
with 16 KB devices'**, even if Gradle sync and regular emulators work.

**Fixed in this revision:** `app/build.gradle` replaces TensorFlow Lite 2.17.0
with Google's LiteRT **1.4.2** (`litert` and `litert-api`). LiteRT's 1.4.x
Interpreter runtime supports 16 KB page alignment and retains the existing
`org.tensorflow.lite.Interpreter` Java API, so all Java code and the `.tflite`
model remain unchanged. Android Gradle Plugin **8.7.3** already supports
16 KB-aligned ZIP packaging; we explicitly select uncompressed JNI packaging.
We do **not** suppress the warning with a manifest compatibility flag, and
we do **not** mix the old and new runtimes (which would risk duplicate classes).

**Check on Windows 11 after opening this UPDATED ZIP:**

1. Use **File → Sync Project with Gradle Files** and make sure downloads finish.
2. Use **Build → Clean Project**, then **Build → Rebuild Project**.
3. Open **Build → Analyze APK...** and select `app/build/outputs/apk/debug/app-debug.apk`.
   Expand `lib` and inspect the **Alignment** column for every native `.so` file.
4. For a stronger package check (Build Tools 35+ installed), open **Terminal**
   and run (adjust your installed Android SDK path/version if needed):

   ```powershell
   & "$env:LOCALAPPDATA\Android\Sdk\build-tools\35.0.0\zipalign.exe" -v -c -P 16 4 "app\build\outputs\apk\debug\app-debug.apk"
   ```

   The expected result is **Verification successful**. This checks APK ZIP
   alignment; checking the ELF **LOAD** alignments in APK Analyzer or with
   `llvm-objdump -p` is also important. Ideally run it on a **16 KB page-size
   Android emulator** and confirm `adb shell getconf PAGE_SIZE` prints `16384`.
5. If the warning still appears, share the APK Analyzer `lib/` list and the
   build output; another transitive library may be responsible.

**Verification limitation:** The 16 KB issue and the compatibility of LiteRT
1.4.x are independently documented by the framework developers, but an
Android SDK, compiled APK and 16 KB emulator are not available in this
project-generation environment. Device compatibility therefore requires the
above checks on your Windows 11 machine; we do not claim it has passed yet.

Sources: https://developer.android.com/guide/practices/page-sizes ;
https://github.com/tensorflow/tensorflow/issues/96602 ;
https://ai.google.dev/edge/litert/android ;
https://github.com/google-ai-edge/LiteRT/issues/2752

## 3. Features

| Feature | Behavior |
|---|---|
| 3-class AI sentiment | Predicts Negative, Neutral or Positive from text |
| Model scores | Shows softmax outputs for all three labels |
| Local inference | `Interpreter.run()` executes locally; no server/API key |
| Sample messages | Three quick demo messages loaded into the text field |
| Text validation | Rejects blank input or text with no learned features |
| Clear & edit | Clears input, hides stale predictions when text changes |
| Input limit | 280 characters for a short-sentence demonstration |
| Privacy | No INTERNET, SMS, storage, microphone or camera permissions |

> **Not a mental health assessment.** The app classifies surface sentiment in short English text; it cannot reliably infer someone’s real mood, intentions or wellbeing. Confidence bars are model output scores, not scientifically calibrated certainty.

## 4. Folder structure

```text
SmartMood_Android_Project/
├── app/
│   ├── build.gradle
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml
│       │   ├── assets/
│       │   │   ├── smartmood_sentiment.tflite   # real trained model
│       │   │   └── vocabulary.txt               # EXACT training vocabulary
│       │   ├── java/com/ubaid/smartmood/
│       │   │   ├── MainActivity.java            # text input, buttons, result UI
│       │   │   ├── SentimentClassifier.java     # TFLite Interpreter and inference
│       │   │   └── TextVectorizer.java          # word + bigram feature encoding
│       │   └── res/
│       │       ├── drawable/                    # UI shapes and gradients
│       │       ├── layout/activity_main.xml     # the complete XML screen
│       │       └── values/                      # theme, colors and strings
│       └── test/java/com/ubaid/smartmood/TextVectorizerTest.java
├── ml/
│   ├── train_export.py           # creates own example data, trains, exports
│   ├── trained_weights.npz       # learned numeric weights
│   ├── independent_examples.json # separate educational spot-check examples
│   ├── tensorflow_conversion.py  # optional conventional TF->TFLite conversion
│   └── validate_model.py         # static FlatBuffer / weight parity checks
├── docs/
│   ├── ARCHITECTURE.md
│   ├── REFERENCE_REPOSITORY.md
│   ├── TESTING_CHECKLIST.md
│   ├── GITHUB_UPLOAD.md
│   └── screenshots/              # user adds genuine Android screenshots
├── MODEL_CARD.json
├── build.gradle
├── settings.gradle
└── gradle/ ...
```

## 5. AI integration — exact steps

1. **Model training:** `ml/train_export.py` creates transparent author-written labeled sentence examples using phrases and varied sentence templates. It trains a PyTorch neural network with architecture **1,024 binary unigram/bigram inputs → 48 ReLU neurons → 3-class softmax output**. The dataset is *synthetic*, not UCI or IMDb; see limitations below.
2. **Model packaging:** The trained weights were exported as a TFLite version-3 FlatBuffer with supported `FULLY_CONNECTED`, `RELU`, and `SOFTMAX` operations. This is a real neural-network model, not a keyword-only sentiment lookup. The packaging environment had no TensorFlow library available. For the *standard TensorFlow → .tflite procedure required by the assignment*, `ml/tensorflow_conversion.py` shows how to restore those same weights into a TensorFlow/Keras model and call `tf.lite.TFLiteConverter.from_keras_model(...)` when TensorFlow is installed.
3. **Assets & dependency:** `smartmood_sentiment.tflite` and `vocabulary.txt` live in `app/src/main/assets/`. `app/build.gradle` includes Google LiteRT `1.4.2` (`litert` + `litert-api`), the 16 KB-capable replacement for the old TensorFlow Lite `2.17.0` package.
4. **Load the model:** `SentimentClassifier` reads both assets into memory and constructs a TensorFlow Lite `Interpreter` from a direct `ByteBuffer`.
5. **Prepare input:** `TextVectorizer` lowercases and tokenizes the sentence, then produces exactly the same **binary unigram and bigram features in the same order as training**. This yields a `[1,1024]` float32 input tensor.
6. **Run inference:** `interpreter.run(input, output)` computes the on-device model prediction.
7. **Interpret results:** The `[1,3]` float32 softmax tensor represents **Negative, Neutral, Positive** (in that order). The top score selects the displayed label; all three scores appear as bars on screen.

## 6. Model evaluation and limitations

This is a small educational demonstration built from **author-curated English phrases and automatically varied templates**, not a large, independently gathered human-labeled corpus. The test split shares template families with training, so it does **not** establish real-world generalization. A small separate manual spot-check is also reported in `MODEL_CARD.json`; it is **not** a representative benchmark. Avoid stating either score as universal accuracy. It can struggle with sarcasm, nuanced emotions, unknown vocabulary, Urdu/Roman Urdu, conflicting sentiment, slang, long contexts and complicated negations. This is a **three-way sentiment classifier**, not a psychological mood detector.

If you have Python, NumPy, PyTorch and scikit-learn installed, reproduce the synthetic training pipeline with:

```powershell
python -m pip install numpy torch scikit-learn
python ml/train_export.py
python ml/validate_model.py
```

To show the **official TensorFlow conversion workflow** on a machine with TensorFlow installed:

```powershell
python -m pip install tensorflow numpy
python ml/tensorflow_conversion.py
```

This writes a separate `smartmood_sentiment_converted.tflite` for model-comparison purposes, not an automatically deployed replacement. Gradle/Android Studio does not need any of the Python tools to run the bundled model.

## 7. What to test on a REAL Android device

Use `docs/TESTING_CHECKLIST.md` and save **your own** screenshots in `docs/screenshots/`:
- Android Studio project open with Gradle sync successful.
- SmartMood home screen.
- Positive, neutral, and negative test message outputs.
- Empty input warning, clear button, and airplane-mode inference.
- Run app at least twice to confirm interpreter lifecycle is stable.

If the app fails to build or crashes, document the message and resolve it before making submission claims.

## 8. Instructor's original reference repository

Original repository: https://github.com/Uzair390-Del/NumberGuessingAppTflite.git

This project is a **separate implementation**. It credits that repository as the assignment starting/reference point, but **does not claim to have cloned, executed or reused its exact implementation**. Your assignment independently requires you to clone, run, and analyze it in Android Studio and collect screenshots. Instructions and an observation worksheet are provided in `docs/REFERENCE_REPOSITORY.md`.

## 9. Submissions due after successful app verification

1. **Theory Assignment No. 2 PDF:** conceptual ML/DL & TFLite, original repository analysis, SmartMood workflow, tests and references.
2. **Practical report PDF:** real implementation details, source, execution and actual screenshots.
3. **Code explanation PDF:** key commented Java/XML/model conversion snippets.
4. **Project ZIP + GitHub repository link:** include assets, Gradle configuration, source, README and screenshots.

Do not include fabricated screenshots or describe an unrun project as verified on Android.

## 10. Attribution

- Google LiteRT 1.4.2 Interpreter runtime and API: https://ai.google.dev/edge/litert/android and https://github.com/google-ai-edge/LiteRT
- Instructor-provided reference: https://github.com/Uzair390-Del/NumberGuessingAppTflite
- SmartMood neural network training data: **original, locally generated, author-curated examples** in `ml/train_export.py`, not a downloaded external dataset.
- PyTorch, NumPy, scikit-learn used for model training. TensorFlow conversion provided as an optional runnable reproducibility example.

**License note:** Source code in this educational example may be studied and adapted with acknowledgment of upstream libraries and their licenses. No third-party training dataset has been redistributed.
