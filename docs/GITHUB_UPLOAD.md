# Upload SmartMood to GitHub after a verified run

Create an empty GitHub repository named `SmartMood-Java-TFLite-Android`.

Open Terminal in the root `SmartMood_Android_Project` folder:

```powershell
git init
git add .
git commit -m "Create SmartMood Java TFLite sentiment analyzer"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/SmartMood-Java-TFLite-Android.git
git push -u origin main
```

Replace `YOUR_USERNAME`. GitHub may ask for browser/credential authorization. Do not put passwords or access tokens in files.

Before sharing, verify the GitHub web page contains:

- `app/src/main/assets/smartmood_sentiment.tflite`
- `app/src/main/assets/vocabulary.txt`
- Java and XML files, Gradle scripts and settings, `README.md`
- Actual screenshot evidence in `docs/screenshots/`
- The original instructor repository credited in README

Do not upload `local.properties`, generated `.gradle`, `build/`, `.idea/` or a personal Android SDK path; `.gitignore` handles these.

The original instructor repository remains **separate**: https://github.com/Uzair390-Del/NumberGuessingAppTflite.git
