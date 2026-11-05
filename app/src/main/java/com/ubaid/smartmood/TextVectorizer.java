package com.ubaid.smartmood;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Converts short English text into exactly the features used while training.
 * <p>
 * Training uses a binary bag of WORD UNIGRAMS and ADJACENT BIGRAMS.
 * A feature is 1.0 when a vocabulary entry is present, otherwise 0.0.
 * This class deliberately does NOT use a hardcoded positive/negative word rule:
 * the neural network in smartmood_sentiment.tflite makes the prediction.
 * <p>
 * No Android imports means this class can be unit-tested using plain Java.
 */
public final class TextVectorizer {
    private static final Pattern WORD = Pattern.compile("[a-z]+(?:'[a-z]+)?");
    private final Map<String, Integer> vocabulary;
    private final int dimensions;

    public TextVectorizer(List<String> vocabularyLines) {
        vocabulary = new HashMap<>();
        int position = 0;
        for (String entry : vocabularyLines) {
            String feature = entry.trim();
            if (feature.isEmpty()) {
                continue;
            }
            if (vocabulary.containsKey(feature)) {
                throw new IllegalArgumentException("Repeated vocabulary feature: " + feature);
            }
            vocabulary.put(feature, position++);
        }
        dimensions = position;
        if (dimensions == 0) {
            throw new IllegalArgumentException("Vocabulary is empty");
        }
    }

    /** Return vector and number of matched (non-zero) features. */
    public FeatureVector vectorize(String sentence) {
        float[] vector = new float[dimensions];
        if (sentence == null) {
            return new FeatureVector(vector, 0);
        }

        // Keep apostrophes as sklearn's training tokenizer does, e.g. "don't".
        Matcher matcher = WORD.matcher(sentence.toLowerCase(Locale.ROOT));
        List<String> tokens = new ArrayList<>();
        while (matcher.find()) {
            tokens.add(matcher.group());
        }

        int found = 0;
        int count = tokens.size();
        for (int i = 0; i < count; i++) {
            found += mark(tokens.get(i), vector);
            if (i + 1 < count) {
                found += mark(tokens.get(i) + " " + tokens.get(i + 1), vector);
            }
        }
        return new FeatureVector(vector, found);
    }

    private int mark(String text, float[] vector) {
        Integer index = vocabulary.get(text);
        if (index == null || vector[index] == 1.0f) {
            return 0;
        }
        vector[index] = 1.0f;
        return 1;
    }

    public int dimensions() { return dimensions; }

    public static final class FeatureVector {
        public final float[] values;
        public final int matchedFeatures;
        private FeatureVector(float[] values, int matchedFeatures) {
            this.values = values;
            this.matchedFeatures = matchedFeatures;
        }
    }
}
