# Original assignment repository — student verification worksheet

Instructor-provided GitHub URL: https://github.com/Uzair390-Del/NumberGuessingAppTflite.git

The online repository has an Android project structure with `app/`, `gradle/`, `build.gradle`, `settings.gradle` and Gradle wrapper entries. **This document does not claim the original app has been cloned or run locally.** The student must complete the following in Android Studio on Windows 11 before filling out the theory/practical reports.

## 1. Clone separately

```powershell
git clone https://github.com/Uzair390-Del/NumberGuessingAppTflite.git
```

Open that cloned root folder in Android Studio (do not confuse it with SmartMood), sync Gradle, run the original app on your emulator, then capture a real screenshot of the repository tree and running app.

## 2. Inspect and write your observations

Fill in **actual** file names and methods after reading the repository, rather than guessing them.

| Question from assignment | Your findings |
|---|---|
| Original app's Main Activity file | [inspect and write exact path] |
| `.tflite` model file location | [inspect assets or raw resources] |
| TFLite Gradle dependency | [copy actual dependency] |
| Interpreter initialization method | [note Java/Kotlin method] |
| Input tensor shape/data type | [inspect model/data prep] |
| Output tensor shape/data type | [inspect output allocation] |
| How inference is called | [method and code excerpt] |
| How result appears in UI | [identify views] |
| Run verified, screenshot filename | [add after real run] |

## 3. Relationship to SmartMood

Both apps illustrate **on-device TFLite inference**. SmartMood is a **new Java/XML implementation** trained for short English text, not number guessing, and has its own model and vocabulary. The original repository is acknowledged as the assignment's reference, not represented as reused code.

## 4. Evidence

Save your genuine images under `docs/screenshots/`, for example:

- `original_repo_structure.png`
- `original_app_running.png`
- `smartmood_gradle_sync.png`

These are requested evidence names, not existing screenshots.
