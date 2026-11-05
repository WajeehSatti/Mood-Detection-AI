package com.ubaid.smartmood;

import android.app.Activity;
import android.content.Context;
import android.os.Bundle;
import android.text.Editable;
import android.text.TextWatcher;
import android.view.View;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import java.util.Locale;

/**
 * SmartMood's primary screen. It demonstrates the complete Android + TFLite
 * inference pipeline without cloud services, login or sensitive permissions.
 */
public final class MainActivity extends Activity {
    private EditText inputText;
    private TextView counter, resultEmoji, resultTitle, resultDetail;
    private TextView negativePercent, neutralPercent, positivePercent, modelNote;
    private ProgressBar negativeBar, neutralBar, positiveBar;
    private View resultPanel;
    private SentimentClassifier classifier;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.activity_main);

        inputText = findViewById(R.id.sentenceInput);
        counter = findViewById(R.id.counter);
        TextView modelStatus = findViewById(R.id.modelStatus);
        resultPanel = findViewById(R.id.resultPanel);
        resultEmoji = findViewById(R.id.resultEmoji);
        resultTitle = findViewById(R.id.resultTitle);
        resultDetail = findViewById(R.id.resultDetail);
        modelNote = findViewById(R.id.modelNote);
        negativePercent = findViewById(R.id.negativePercent);
        neutralPercent = findViewById(R.id.neutralPercent);
        positivePercent = findViewById(R.id.positivePercent);
        negativeBar = findViewById(R.id.negativeBar);
        neutralBar = findViewById(R.id.neutralBar);
        positiveBar = findViewById(R.id.positiveBar);
        Button analyzeButton = findViewById(R.id.analyzeButton);
        Button clearButton = findViewById(R.id.clearButton);

        try {
            classifier = new SentimentClassifier(this);
            modelStatus.setText(R.string.model_status_ready);
            analyzeButton.setEnabled(true);
        } catch (Exception e) {
            // A failed model load should show an actionable error, not crash the app.
            modelStatus.setText(R.string.model_status_unavailable);
            analyzeButton.setEnabled(false);
            Toast.makeText(this, getString(R.string.error_could_not_load_model, e.getMessage()), Toast.LENGTH_LONG).show();
        }

        inputText.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) { }
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {
                counter.setText(getString(R.string.counter_format, s.length(), 280));
                resultPanel.setVisibility(View.GONE); // Avoid showing a stale prediction.
            }
            @Override public void afterTextChanged(Editable s) { }
        });
        findViewById(R.id.positiveExample).setOnClickListener(v ->
            fillExample("I had a wonderful day and everything went really well!"));
        findViewById(R.id.neutralExample).setOnClickListener(v ->
            fillExample("The meeting starts at nine and the documents are on the desk."));
        findViewById(R.id.negativeExample).setOnClickListener(v ->
            fillExample("This service is terrible and the experience was disappointing."));
        analyzeButton.setOnClickListener(v -> analyze());
        clearButton.setOnClickListener(v -> {
            inputText.setText("");
            inputText.clearFocus();
            resultPanel.setVisibility(View.GONE);
        });
    }

    private void fillExample(String example) {
        inputText.setText(example);
        inputText.setSelection(inputText.getText().length());
        inputText.clearFocus();
        hideKeyboard();
    }

    private void analyze() {
        String sentence = inputText.getText().toString().trim();
        if (sentence.isEmpty()) {
            inputText.setError(getString(R.string.error_empty_input));
            inputText.requestFocus();
            return;
        }
        if (classifier == null) {
            Toast.makeText(this, R.string.error_model_unavailable, Toast.LENGTH_SHORT).show();
            return;
        }
        hideKeyboard();
        try {
            // This calls the trained TensorFlow Lite model via Interpreter.run().
            SentimentClassifier.Result result = classifier.predict(sentence);
            showResult(result);
        } catch (IllegalArgumentException e) {
            inputText.setError(e.getMessage());
        } catch (Exception e) {
            Toast.makeText(this, getString(R.string.error_prediction, e.getMessage()), Toast.LENGTH_LONG).show();
        }
    }

    private void showResult(SentimentClassifier.Result result) {
        int mood = result.classIndex;
        String emoji = mood == SentimentClassifier.POSITIVE ? "😊" :
                       mood == SentimentClassifier.NEGATIVE ? "😕" : "😐";
        resultEmoji.setText(emoji);
        resultTitle.setText(getString(R.string.tone_format, result.label()));
        int confidence = Math.round(result.topScore() * 100f);
        resultDetail.setText(getString(R.string.result_detail_format, confidence, result.label().toLowerCase(Locale.ROOT)));
        String uncertainText = confidence < 55 ? getString(R.string.uncertain_note) : "";
        modelNote.setText(getString(R.string.model_note_format, result.recognizedFeatures, uncertainText));

        int negative = Math.round(result.scores[SentimentClassifier.NEGATIVE] * 100);
        int neutral = Math.round(result.scores[SentimentClassifier.NEUTRAL] * 100);
        int positive = Math.round(result.scores[SentimentClassifier.POSITIVE] * 100);
        negativeBar.setProgress(negative);
        neutralBar.setProgress(neutral);
        positiveBar.setProgress(positive);
        negativePercent.setText(getString(R.string.percent_format, negative));
        neutralPercent.setText(getString(R.string.percent_format, neutral));
        positivePercent.setText(getString(R.string.percent_format, positive));
        resultPanel.setVisibility(View.VISIBLE);
    }

    private void hideKeyboard() {
        InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null) imm.hideSoftInputFromWindow(inputText.getWindowToken(), 0);
    }

    @Override protected void onDestroy() {
        if (classifier != null) {
            classifier.close();
            classifier = null;
        }
        super.onDestroy();
    }
}
