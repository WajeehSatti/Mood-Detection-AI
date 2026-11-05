package com.ubaid.smartmood;

import org.junit.Test;
import java.util.Arrays;
import static org.junit.Assert.*;

public class TextVectorizerTest {
    @Test public void marksKnownUnigramsAndBigrams() {
        TextVectorizer vectorizer = new TextVectorizer(
            Arrays.asList("good", "not", "not good", "day"));
        TextVectorizer.FeatureVector f = vectorizer.vectorize("Not GOOD, day!");
        assertArrayEquals(new float[] {1f, 1f, 1f, 1f}, f.values, 0f);
        assertEquals(4, f.matchedFeatures);
    }

    @Test public void hasBinaryFeaturesNotWordCounts() {
        TextVectorizer v = new TextVectorizer(Arrays.asList("good", "good good"));
        TextVectorizer.FeatureVector f = v.vectorize("Good good good");
        assertArrayEquals(new float[] {1f, 1f}, f.values, 0f);
    }

    @Test public void handlesEmptyAndUnknown() {
        TextVectorizer v = new TextVectorizer(Arrays.asList("great", "very good"));
        assertEquals(0, v.vectorize(" ").matchedFeatures);
        assertEquals(0, v.vectorize("xyzzy qwerty").matchedFeatures);
    }
}
