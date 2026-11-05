"""Confirms the app's plain Java vectorizer exactly matches sklearn feature encoding.
Runs without Android SDK; requires a local Java JDK and scikit-learn.
"""
import subprocess, tempfile
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'app/src/main/java/com/ubaid/smartmood/TextVectorizer.java'
vocabulary=(ROOT/'app/src/main/assets/vocabulary.txt').read_text().splitlines()
examples=[
  'This is a wonderful day',
  'The app is not good and not helpful',
  'I had a terrible experience',
  "It's really nice and I'm happy",
  'Tomorrow the meeting starts at nine',
  '', 'GOOD good GREAT!!!'
]
cv=CountVectorizer(vocabulary={v:i for i,v in enumerate(vocabulary)},binary=True,ngram_range=(1,2),
    token_pattern=r"(?u)\b[a-z]+(?:'[a-z]+)?\b")
py=cv.transform(examples).toarray().astype(np.float32)
with tempfile.TemporaryDirectory() as tmp:
    pkg=Path(tmp)/'com/ubaid/smartmood'
    pkg.mkdir(parents=True)
    java='''package com.ubaid.smartmood;
import java.util.*;
import java.nio.file.*;
public class MatchRunner {
  public static void main(String[] args) throws Exception {
    TextVectorizer v = new TextVectorizer(Files.readAllLines(Path.of(args[0])));
    for(int i=1;i<args.length;i++) {
      TextVectorizer.FeatureVector f=v.vectorize(args[i]);
      StringJoiner join=new StringJoiner(",");
      for(int j=0;j<f.values.length;j++) if(f.values[j]>0)join.add(""+j);
      System.out.println(join.toString());
    }
  }
}
'''
    harness=pkg/'MatchRunner.java'
    harness.write_text(java)
    subprocess.run(['javac','--release','17','-d',tmp,str(SRC),str(harness)],check=True)
    result=subprocess.run(['java','-cp',tmp,'com.ubaid.smartmood.MatchRunner',
        str(ROOT/'app/src/main/assets/vocabulary.txt'),*examples],capture_output=True,text=True,check=True)
    rows=result.stdout.splitlines()
    assert len(rows)==len(examples)
    for txt,pyrow,line in zip(examples,py,rows):
        ids={int(i) for i in line.split(',') if i}
        expected=set(np.flatnonzero(pyrow).tolist())
        assert ids==expected,(txt,ids.symmetric_difference(expected))
    print('OK: Java and Python vectors match for',len(examples),'test sentences; width',len(vocabulary))
