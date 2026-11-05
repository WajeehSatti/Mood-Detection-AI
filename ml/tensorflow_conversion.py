"""Optional, conventional TensorFlow -> .tflite conversion for assignment A3.

Install: pip install tensorflow numpy
Run from this folder: python tensorflow_conversion.py

This reconstructs the EXACT trained network from weights saved by train_export.py,
then uses TensorFlow's official TFLiteConverter.from_keras_model. It will write
app/src/main/assets/smartmood_sentiment_converted.tflite for comparison.
The shipped smartmood_sentiment.tflite was exported via documented TFLite
FlatBuffer schema because TensorFlow isn't installed in the packaging machine.
"""
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT=Path(__file__).resolve().parents[1]
w=np.load(ROOT/'ml/trained_weights.npz')
features=w['w0'].shape[1]
model=tf.keras.Sequential([
 tf.keras.Input(shape=(features,),dtype=tf.float32),
 tf.keras.layers.Dense(48,activation='relu'),
 tf.keras.layers.Dense(3,activation='softmax')
])
# PyTorch Linear weight shape: output x input. Keras Dense: input x output.
model.layers[0].set_weights([w['w0'].T,w['b0']])
model.layers[1].set_weights([w['w1'].T,w['b1']])
converter=tf.lite.TFLiteConverter.from_keras_model(model)
tflite=converter.convert()
out=ROOT/'app/src/main/assets/smartmood_sentiment_converted.tflite'
out.write_bytes(tflite)
print('Saved:',out,'bytes:',len(tflite))
# The converted model has the same input/output shapes as the bundled model.
interpreter=tf.lite.Interpreter(model_content=tflite)
interpreter.allocate_tensors()
print('Input:', interpreter.get_input_details()[0]['shape'])
print('Output:', interpreter.get_output_details()[0]['shape'])
