package com.ubaid.smartmood;

import android.content.Context;
import android.content.res.AssetManager;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs genuine TensorFlow Lite neural-network inference entirely on the phone.
 * <p>
 * Data flow:
 * User's sentence -> TextVectorizer -> float32 [1, 1024] -> Interpreter.run()
 * -> float32 [1,3] softmax scores in NEGATIVE, NEUTRAL, POSITIVE order.
 * <p>
 * No network calls or remote APIs are used to analyze the user's text.
 */
public final class SentimentClassifier implements AutoCloseable {
    public static final int NEGATIVE = 0;
    public static final int NEUTRAL = 1;
    public static final int POSITIVE = 2;
    public static final String[] LABELS = {"Negative", "Neutral", "Positive"};

    private final TextVectorizer vectorizer;
    private final Interpreter interpreter;

    public SentimentClassifier(Context context) throws IOException {
        AssetManager assets = context.getAssets();
        List<String> words = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                assets.open("vocabulary.txt"), StandardCharsets.UTF_8))) {
            for (String line = reader.readLine(); line != null; line = reader.readLine()) {
                words.add(line);
            }
        }
        vectorizer = new TextVectorizer(words);

        // ByteBuffer approach works whether Android compressed the model asset or not.
        // Interpreter needs a direct ByteBuffer in native byte order.
        ByteBuffer buffer;
        try (InputStream stream = assets.open("smartmood_sentiment.tflite");
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            byte[] block = new byte[8192];
            int count;
            while ((count = stream.read(block)) != -1) {
                output.write(block, 0, count);
            }
            byte[] data = output.toByteArray();
            buffer = ByteBuffer.allocateDirect(data.length).order(ByteOrder.nativeOrder());
            buffer.put(data);
            buffer.rewind();
        }
        interpreter = new Interpreter(buffer, new Interpreter.Options().setNumThreads(2));

        // Guard against using a vocabulary that doesn't match the model.
        int[] shapeIn = interpreter.getInputTensor(0).shape();
        int[] shapeOut = interpreter.getOutputTensor(0).shape();
        if (shapeIn.length != 2 || shapeIn[0] != 1 || shapeIn[1] != vectorizer.dimensions()
                || shapeOut.length != 2 || shapeOut[0] != 1 || shapeOut[1] != 3) {
            interpreter.close();
            throw new IOException("Incompatible model/vocabulary tensor dimensions");
        }
    }

    /** Returns a prediction based on the trained AI model, not text rules. */
    public Result predict(String sentence) {
        TextVectorizer.FeatureVector features = vectorizer.vectorize(sentence);
        if (features.matchedFeatures == 0) {
            throw new IllegalArgumentException("No recognized English words. Please try another sentence.");
        }
        float[][] input = new float[1][vectorizer.dimensions()];
        System.arraycopy(features.values, 0, input[0], 0, features.values.length);
        float[][] output = new float[1][3];
        interpreter.run(input, output);
        int best = 0;
        for (int i = 1; i < 3; i++) {
            if (output[0][i] > output[0][best]) {
                best = i;
            }
        }
        return new Result(best, output[0].clone(), features.matchedFeatures);
    }

    @Override public void close() { interpreter.close(); }

    public static final class Result {
        public final int classIndex;
        public final float[] scores; // Negative, Neutral, Positive; sum approximately 1.
        public final int recognizedFeatures;
        Result(int classIndex, float[] scores, int recognizedFeatures) {
            this.classIndex = classIndex;
            this.scores = scores;
            this.recognizedFeatures = recognizedFeatures;
        }
        public String label() { return LABELS[classIndex]; }
        public float topScore() { return scores[classIndex]; }
    }
}
