# SmartMood — Architecture / Code Walkthrough

## Pipeline

```text
Android EditText (user types a sentence)
    |
    v
MainActivity.java (validates nonempty input, catches errors)
    |
    v
TextVectorizer.java (lowercase + regex tokenize + binary unigrams/bigrams)
    |
    v
1024-element FLOAT32 input tensor [1, 1024]
    |
    v
SentimentClassifier.java -> TensorFlow Lite Interpreter.run()
    |
    v
Model: FullyConnected(1024->48)+ReLU -> FullyConnected(48->3)+Softmax
    |
    v
3-element FLOAT32 result: [negative, neutral, positive]
    |
    v
MainActivity.showResult() (label, score bars, caution message)
```

## File responsibilities

- `app/src/main/res/layout/activity_main.xml`: Home UI, examples, result panel, score bars.
- `MainActivity.java`: Activity lifecycle, buttons, text validation, result rendering and cleanup.
- `TextVectorizer.java`: Training-compatible tokenizer and vocabulary vector mapping.
- `SentimentClassifier.java`: Load model/vocabulary, check shape, run TensorFlow Lite, read three scores, close Interpreter on Activity destruction.
- `ml/train_export.py`: Deterministic educational dataset generation, neural network training and manual FlatBuffer export.
- `ml/tensorflow_conversion.py`: Optional standard TF/Keras -> TFLite converter demonstration.
- `MODEL_CARD.json`: Disclosure of training scope, evaluation, inputs and limitations.

## Tensor contracts

- Input: `[1, 1024]`, `FLOAT32`, **binary** word/unigram-and-adjacent-bigram features in the exact order of `assets/vocabulary.txt`.
- Output: `[1, 3]`, `FLOAT32`, softmax scores in **Negative, Neutral, Positive** order.
- No internet, cloud APIs, model downloading or SMS permissions. The packaged model runs locally.
- This is **sentiment classification** of text, not a validated estimate of someone's feelings.

## Safety and common errors

- A wrong `vocabulary.txt` causes mismatched predictions; always distribute vocabulary **together** with model.
- Wrong input shape leads to an Interpreter tensor error; the constructor checks shapes.
- Pressing Predict with no recognized terms displays a helpful input error.
- Text edits hide stale results rather than preserving an unrelated prediction.
- First-run model loading issues appear in the status label and toast, rather than an unhandled exception.
