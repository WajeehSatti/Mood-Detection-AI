"""Train an original, educational 3-class English sentiment neural network.

No dataset is downloaded. The training examples are generated from transparent,
author-written phrase lists and templates. This is an educational demonstration,
NOT a benchmark for real-world English sentiment understanding.

Pipeline: generated English sentences -> binary unigram/bigram vocabulary ->
PyTorch 1024->48(ReLU)->3(softmax) -> TFLite FlatBuffer.

The included tensorflow_conversion.py can reproduce an orthodox TensorFlow
conversion from saved trained weight arrays when TensorFlow is installed.
"""
from __future__ import annotations
import json, pathlib, random, struct
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'app/src/main/assets'
ASSETS.mkdir(parents=True, exist_ok=True)
SEED=20261030
rng=random.Random(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

POSITIVE = '''happy|excited|grateful|thankful|delighted|joyful|pleased|proud|hopeful|optimistic|relieved|cheerful|satisfied|loved|amazing|awesome|wonderful|fantastic|excellent|great|brilliant|lovely|delightful|outstanding|superb|perfect|beautiful|pleasant|enjoyable|impressive|incredible|remarkable|exceptional|fabulous|terrific|splendid|marvelous|heartwarming|refreshing|satisfying|reliable|helpful|friendly|kind|supportive|thoughtful|caring|comfortable|smooth|easy|efficient|quick|fast|affordable|delicious|tasty|fun|exciting|inspiring|encouraging|successful|effective|useful|clear|beautifully designed|well made|very good|really good|so nice|much better|pretty good|high quality|well organized|well written|worthwhile|a great experience|a pleasant surprise|exactly what I wanted|a joy to use|a joy to watch|better than expected|a positive experience|a happy moment|a brilliant idea|a nice improvement|working perfectly|working well'''.split('|')
NEGATIVE = '''sad|frustrated|upset|angry|stressed|worried|lonely|unhappy|miserable|depressed|disappointed|tired|down|awful|terrible|horrible|bad|poor|disappointing|frustrating|unpleasant|boring|useless|broken|slow|confusing|annoying|uncomfortable|difficult|complicated|expensive|overpriced|rude|unfriendly|unreliable|unhelpful|unfair|disgusting|tasteless|bland|painful|exhausting|exhausted|upsetting|stressful|worrying|unacceptable|mediocre|messy|inefficient|ineffective|buggy|lousy|dreadful|pathetic|weak|wasteful|disastrous|disorganized|late|delayed|terribly designed|very bad|really bad|not worth it|a waste of time|a big disappointment|a horrible experience|not what I wanted|worse than expected|a negative experience|the worst choice|a serious problem|a major issue|a complete failure|not working|never worked|full of errors|poor quality|a stressful experience|hard to understand|very disappointing'''.split('|')
SUBJECTS = '''book|movie|restaurant|meal|service|experience|lecture|class|application|app|website|phone|camera|headphones|product|delivery|journey|trip|teacher|team|design|interface|presentation|performance|music|game|update|course|article|project|meeting|hotel|room|staff|support|idea|plan|software|assignment|feature|workshop|event|purchase|order|quality|result|explanation|tutorial|feature|screen|system|day|week|morning|afternoon|evening'''.split('|')
PEOPLE = '''I|We|My friend and I|Our team|My classmates and I'''.split('|')
PRAISE_ACTIONS = [
 'I love this', 'I really like this', 'I enjoyed it', 'I recommend this',
 'I am happy with the result', 'This makes me smile', 'This is exactly what I needed',
 'Everything went well', 'I had a great time', 'The experience made my day',
 'I feel excited about this', 'I am grateful for the help', 'This works really well',
 'I am proud of my progress', 'I feel optimistic today', 'I feel cheerful and relaxed',
 'I appreciate your support', 'I had a wonderful morning', 'The outcome exceeded my expectations',
 'This is my favorite part', 'I had so much fun', 'I feel hopeful about tomorrow',
 'I am thankful for the kindness', 'The service was amazing', 'I was impressed',
 'I cannot wait to do it again', 'I am delighted by the results',
 'What a nice surprise', 'Thank you for your excellent work', 'I am feeling great',
 'This is a beautiful day', 'Today has been fantastic', 'I am very satisfied'
]
COMPLAINT_ACTIONS = [
 'I hate this', 'I do not like this', 'I regret choosing this', 'I cannot recommend this',
 'I am unhappy with the result', 'This made me upset', 'This was a waste of my time',
 'Everything went wrong', 'I had a bad time', 'This ruined my day',
 'I feel frustrated today', 'I am disappointed by the service', 'This keeps failing',
 'I feel nervous about the result', 'I am tired of these problems',
 'I feel angry about this', 'I wish this worked', 'I had a horrible morning',
 'The result was worse than expected', 'This is my least favorite part',
 'I felt miserable', 'I am worried about tomorrow', 'This is such a headache',
 'The service was terrible', 'I was disappointed', 'I will never do that again',
 'I am saddened by the news', 'What a nasty surprise',
 'I am really annoyed', 'I feel terrible', 'Today has been awful',
 'I am completely dissatisfied', 'This situation is upsetting'
]
NEUTRAL_ACTIONS = [
 'I opened the application', 'The meeting is scheduled for Monday',
 'The lecture begins at nine', 'The notebook is on the desk',
 'I went to the library', 'The train arrived at the station',
 'I have two assignments', 'My phone is on the table',
 'The shop closes at six', 'We will meet tomorrow',
 'The report has five pages', 'I uploaded the file',
 'There are three buttons on the screen', 'The class has thirty students',
 'I live near the university', 'This is an English sentence',
 'The package weighs two kilograms', 'The weather report says rain',
 'I read the first chapter', 'The bus is parked outside',
 'The data contains twenty rows', 'The screen is blue',
 'The document is in the folder', 'The course starts next week',
 'I bought a new notebook', 'The lesson covers machine learning',
 'The student submitted the homework', 'My keyboard has a number pad',
 'The application uses Java', 'The device has a battery',
 'The delivery date is Friday', 'The lamp is near the window',
 'I checked the schedule', 'There are two open tabs',
 'I received the email', 'This document has three sections',
 'The video is ten minutes long', 'I am writing a message',
 'The time is two thirty', 'I will call you later',
 'The store sells books', 'I am sitting in the classroom',
 'The train ticket costs five dollars', 'My bag contains a laptop',
 'The conference is in November', 'The book has a green cover',
 'I opened a new browser tab', 'The file has been renamed',
 'The building has four floors', 'The phone is charging',
 'The lecture finished at noon', 'The first test is on Thursday',
 'I went for a walk', 'The chair is next to the door',
 'The water bottle is empty', 'The application is written in Java',
 'The database stores numbers', 'We are on the second floor'
]

# Explicit negated examples give the network evidence for important two-word phrases.
NEGATED_POSITIVE = ['not good', 'not great', 'not helpful', 'not enjoyable', 'not pleasant',
                    'not amazing', 'not happy', 'not useful', 'not impressive', 'not satisfied',
                    'not what I expected', 'not worth the price', 'not working well']
NEGATED_NEGATIVE = ['not bad', 'not terrible', 'not awful', 'not disappointing',
                    'not difficult', 'not frustrating', 'not unpleasant', 'not a waste',
                    'not too slow', 'not that expensive']

examples=[]
def add(t,label):
 t=' '.join(t.split()).strip(' .')
 if t: examples.append((t+'.',label))

for ph,label in [(v,2) for v in POSITIVE]+[(v,0) for v in NEGATIVE]:
 for j in range(19):
  s=rng.choice(SUBJECTS)
  pattern=rng.choice([
   f'The {s} was {ph}', f'This {s} is {ph}',f'I think the {s} is {ph}',
   f'My {s} feels {ph}', f'That {s} seemed {ph}',f'What a {ph} {s}',
   f'In my opinion this {s} was {ph}', f'The {s} seems {ph} to me',
   f'Overall the {s} is {ph}', f'It was {ph}',f'This is {ph}',
   f'Honestly, it feels {ph}',f'The {s} is genuinely {ph}',
   f'The {s} felt {ph} yesterday', f'The {s} turned out {ph}',
  ])
  add(pattern,label)
for txt in PRAISE_ACTIONS:
 add(txt,2)
 for prefix in ['Honestly, ', 'Today, ', 'I want to say that ', 'In general, ']:
  add(prefix+txt[0].lower()+txt[1:],2)
for txt in COMPLAINT_ACTIONS:
 add(txt,0)
 for prefix in ['Honestly, ', 'Today, ', 'I want to say that ', 'In general, ']:
  add(prefix+txt[0].lower()+txt[1:],0)
for ph in NEGATED_POSITIVE:
 for s in SUBJECTS:
  add(f'The {s} was {ph}',0)
  add(f'I think this {s} is {ph}',0)
for ph in NEGATED_NEGATIVE:
 for s in SUBJECTS:
  add(f'The {s} was {ph}',2)
  add(f'I think this {s} is {ph}',2)
for txt in NEUTRAL_ACTIONS:
 add(txt,1)
 for prefix in ['Yesterday, ', 'Today, ', 'According to the report, ', 'For your information, ', 'In the morning, ']:
  add(prefix+txt[0].lower()+txt[1:],1)
for i in range(2500):
 s=rng.choice(SUBJECTS)
 v=rng.choice(['is available', 'is listed in the document','is on the desk',
                'is scheduled for next week','is in the folder','has two parts',
                'will be discussed tomorrow','is shown on this page',
                'is near the entrance','was updated yesterday',
                'will start at three', 'has been recorded'])
 add(f'The {s} {v}',1)

# Deduplicate exact strings, then create a reproducible stratified split.
unique={}
for s,label in examples: unique[s.lower()]=(s,label)
items=list(unique.values())
texts=[x[0] for x in items]
labels=np.array([x[1] for x in items],dtype=np.int64)
train_text,test_text,train_y,test_y=train_test_split(
 texts,labels,stratify=labels,test_size=.20,random_state=SEED)
vectorizer=CountVectorizer(lowercase=True, binary=True, ngram_range=(1,2),
    token_pattern=r"(?u)\b[a-z]+(?:'[a-z]+)?\b",max_features=1024,min_df=2)
train_X=vectorizer.fit_transform(train_text).toarray().astype(np.float32)
test_X=vectorizer.transform(test_text).toarray().astype(np.float32)
vocabulary=vectorizer.get_feature_names_out().tolist()
(ASSETS/'vocabulary.txt').write_text('\n'.join(vocabulary)+'\n',encoding='utf8')

model=nn.Sequential(nn.Linear(len(vocabulary),48),nn.ReLU(),nn.Linear(48,3))
loss_fn=nn.CrossEntropyLoss()
optim=torch.optim.AdamW(model.parameters(),lr=.011,weight_decay=.001)
tx=torch.from_numpy(train_X)
ty=torch.from_numpy(train_y)
for epoch in range(120):
 model.train()
 idx=torch.randperm(len(train_y))
 for b in range(0,len(idx),192):
  take=idx[b:b+192]
  optim.zero_grad()
  loss=loss_fn(model(tx[take]),ty[take])
  loss.backward(); optim.step()
model.eval()
with torch.no_grad():
 probs=model(torch.from_numpy(test_X)).softmax(dim=1).numpy()
pred=probs.argmax(axis=1)
acc=float(np.mean(pred==test_y))
cm=confusion_matrix(test_y,pred,labels=[0,1,2]).tolist()
print('Training set:',len(train_y),'Held-out synthetic:',len(test_y),'accuracy:',round(acc,4))
print('Confusion matrix order negative neutral positive:',cm)

class FlatBufferWriter:
 """Small reverse FlatBuffer schema writer for TFLite FULLY_CONNECTED/RELU/SOFTMAX."""
 def __init__(self): self.buf=bytearray();self.minalign=1;self.vtable=None;self.object_start=0
 def offset(self):return len(self.buf)
 def pad(self,n):self.buf[:0]=b'\0'*n
 def prep(self,size,additional=0):
  self.minalign=max(self.minalign,size);self.pad((-(len(self.buf)+additional))&(size-1))
 def prepend(self,fmt,v):
  sz=struct.calcsize('<'+fmt);self.prep(sz);self.buf[:0]=struct.pack('<'+fmt,v)
 def int32(self,v):self.prepend('i',v)
 def uint32(self,v):self.prepend('I',v)
 def byte(self,v):self.prepend('B',v)
 def float(self,v):self.prepend('f',v)
 def offset_to(self,target):
  self.prep(4);assert target<=self.offset();self.uint32(self.offset()-target+4)
 def vec_int(self,values):
  self.prep(4,len(values)*4);self.prep(4,len(values)*4)
  for v in reversed(values):self.int32(v)
  self.uint32(len(values));return self.offset()
 def vec_bytes(self,data):
  data=bytes(data);self.prep(4,len(data));self.prep(1,len(data))
  self.buf[:0]=data;self.uint32(len(data));return self.offset()
 def vec_offsets(self,offsets):
  self.prep(4,len(offsets)*4);self.prep(4,len(offsets)*4)
  for x in reversed(offsets):self.offset_to(x)
  self.uint32(len(offsets));return self.offset()
 def string(self,s):
  b=s.encode('utf8');self.prep(4,len(b)+1)
  self.buf[:0]=b'\0';self.buf[:0]=b;self.uint32(len(b));return self.offset()
 def start(self,n):
  assert self.vtable is None;self.vtable=[0]*n;self.object_start=self.offset()
 def slot_u(self,i,v,d=0):
  if v!=d:self.uint32(v);self.vtable[i]=self.offset()
 def slot_b(self,i,v,d=0):
  if v!=d:self.byte(v);self.vtable[i]=self.offset()
 def slot_f(self,i,v,d=0.):
  if v!=d:self.float(v);self.vtable[i]=self.offset()
 def slot_ref(self,i,off):
  if off:self.offset_to(off);self.vtable[i]=self.offset()
 def end(self):
  self.int32(0);obj=self.offset()
  for off in reversed(self.vtable):self.prepend('H',obj-off if off else 0)
  self.prepend('H',obj-self.object_start);self.prepend('H',(len(self.vtable)+2)*2)
  vt=self.offset();struct.pack_into('<i',self.buf,len(self.buf)-obj,vt-obj)
  self.vtable=None;return obj
 def finish(self,root):
  self.prep(self.minalign,8);self.buf[:0]=b'TFL3';self.offset_to(root);return bytes(self.buf)

def export_tflite():
 fb=FlatBufferWriter()
 with torch.no_grad():
  w0=model[0].weight.cpu().numpy().astype('<f4');b0=model[0].bias.cpu().numpy().astype('<f4')
  w1=model[2].weight.cpu().numpy().astype('<f4');b1=model[2].bias.cpu().numpy().astype('<f4')
 np.savez(ROOT/'ml/trained_weights.npz',w0=w0,b0=b0,w1=w1,b1=b1)
 buffers=[]
 for raw in [b'',w0.tobytes(),b0.tobytes(),w1.tobytes(),b1.tobytes()]:
  ref=fb.vec_bytes(raw) if raw else 0
  fb.start(1);fb.slot_ref(0,ref);buffers.append(fb.end())
 N=len(vocabulary)
 desc=[([1,N],0,'features'),([48,N],1,'dense_1_weights'),([48],2,'dense_1_bias'),
       ([1,48],0,'hidden_relu'),([3,48],3,'dense_2_weights'),([3],4,'dense_2_bias'),
       ([1,3],0,'logits'),([1,3],0,'sentiment_scores')]
 tensors=[]
 for shape,buf,name in desc:
  shape_ref=fb.vec_int(shape);name_ref=fb.string(name)
  fb.start(12);fb.slot_ref(0,shape_ref);fb.slot_u(2,buf);fb.slot_ref(3,name_ref)
  tensors.append(fb.end())
 fb.start(4);fb.slot_b(0,1);rel_opts=fb.end() # ActivationFunctionType RELU enum=1
 fb.start(4);fc_none=fb.end()
 fb.start(1);fb.slot_f(0,1.0);soft_opts=fb.end()
 ops=[]
 for code,inputs,outputs,opt_type,opt in [(0,[0,1,2],[3],8,rel_opts),
  (0,[3,4,5],[6],8,fc_none),(1,[6],[7],9,soft_opts)]:
  ir=fb.vec_int(inputs);orr=fb.vec_int(outputs)
  fb.start(5);fb.slot_u(0,code);fb.slot_ref(1,ir);fb.slot_ref(2,orr)
  fb.slot_b(3,opt_type);fb.slot_ref(4,opt);ops.append(fb.end())
 ts=fb.vec_offsets(tensors);ins=fb.vec_int([0]);outs=fb.vec_int([7]);os=fb.vec_offsets(ops)
 graph_name=fb.string('SmartMood sentiment neural network')
 fb.start(5);fb.slot_ref(0,ts);fb.slot_ref(1,ins);fb.slot_ref(2,outs)
 fb.slot_ref(3,os);fb.slot_ref(4,graph_name);graph=fb.end()
 codes=[]
 for code in [9,25]:  # TFLite BuiltinOperator FULLY_CONNECTED and SOFTMAX
  fb.start(4);fb.slot_b(0,code);fb.slot_u(3,code);codes.append(fb.end())
 code_vec=fb.vec_offsets(codes);graphs=fb.vec_offsets([graph]);buf_vec=fb.vec_offsets(buffers)
 purpose=fb.string('SmartMood educational 3-class English sentiment model')
 fb.start(5);fb.slot_u(0,3);fb.slot_ref(1,code_vec);fb.slot_ref(2,graphs)
 fb.slot_ref(3,purpose);fb.slot_ref(4,buf_vec)
 binary=fb.finish(fb.end())
 assert binary[4:8]==b'TFL3'
 return binary

blob=export_tflite()
(ASSETS/'smartmood_sentiment.tflite').write_bytes(blob)
# Evaluation on authored examples not part of the template-generated dataset.
independent=[
 ('The service made me really happy today',2),('What a fantastic surprise',2),
 ('I am delighted with the outcome',2),('This was the best purchase I have made',2),
 ('The teacher gave such helpful feedback',2),('A wonderful and lovely afternoon',2),
 ('This experience was brilliant',2),('Everything is going really well',2),
 ('I loved every minute of the movie',2),('The meal tasted delicious',2),
 ('I feel inspired by my progress',2),('The update is a huge improvement',2),
 ('I am so excited about this project',2),('This app is nice and easy to use',2),
 ('I am grateful to be here',2),('I had a really good time',2),
 ('That was a thoughtful gesture',2),('The room was clean and comfortable',2),
 ('This is a total waste of money',0),('The movie was painful to watch',0),
 ('I am really upset about the delay',0),('The app crashes all the time',0),
 ('This was a terrible choice',0),('The restaurant was awful',0),
 ('I regret buying this product',0),('The lecture was so boring',0),
 ('The service is rude and unhelpful',0),('I feel frustrated with this situation',0),
 ('What a disappointing experience',0),('I am unhappy with what happened',0),
 ('This is not good at all',0),('This feature is difficult and confusing',0),
 ('Nothing seems to be working correctly',0),('I had a horrible day',0),
 ('The app is unreliable and slow',0),('The support team was very rude',0),
 ('The meeting is at two o clock',1),('The notebook is next to the keyboard',1),
 ('I will travel to campus tomorrow',1),('The file was saved yesterday',1),
 ('There are twenty students in class',1),('The screen shows the home page',1),
 ('Please open the third chapter',1),('I need a new folder for my notes',1),
 ('The device is connected to Wi Fi',1),('This message contains two sentences',1),
 ('I sent an email this morning',1),('The train leaves at eight',1),
 ('We have a meeting tomorrow',1),('The application uses an offline model',1),
 ('The building has three entrances',1),('My computer is on the table',1),
 ('I wrote down the phone number',1),('The order number is on the receipt',1)
]
with torch.no_grad():
 v=vectorizer.transform([x[0] for x in independent]).toarray().astype(np.float32)
 ip=model(torch.from_numpy(v)).softmax(1).numpy()
pred=ip.argmax(axis=1)
manual_acc=float(np.mean(pred==[x[1] for x in independent]))
print('Independent manually authored examples:',len(independent),'accuracy:',round(manual_acc,4))
for (s,y),p in zip(independent,pred):
 if y!=p:print('   MISCLASSIFIED:',repr(s),'expected',y,'got',int(p))
card={
 'title':'SmartMood educational English sentiment classifier',
 'student':'Wajeeh Satti','registration':'242201074','submitted_to':'Sir Uzair',
 'problem':'Estimate positive, neutral or negative tone of short English sentences (not human emotion or mental health)',
 'dataset':'Original, author-curated sentiment words, phrases and sentence templates; synthetic examples generated by deterministic script; not UCI/IMDb',
 'classes':['Negative','Neutral','Positive'],
 'total_examples':len(texts),'training_examples':len(train_text),'holdout_examples':len(test_text),
 'holdout_accuracy_same_template_family':round(acc,4),'confusion_matrix_neg_neu_pos':cm,
 'independent_handwritten_examples':len(independent),'independent_examples_accuracy':round(manual_acc,4),
 'evaluation_note':'Synthetic template holdout can greatly overestimate real-world ability; additional manual examples are small and not representative. Do not report either as general accuracy.',
 'model':'PyTorch-trained feedforward network, binary word and bigram features, 1024 -> 48 ReLU -> 3 softmax',
 'input_shape':[1,len(vocabulary)],'input_type':'FLOAT32',
 'input_processing':'Lowercase, token regex [a-z]+(?:\'[a-z]+)?, binary unigrams and adjacent bigrams over exported sorted vocabulary',
 'output_shape':[1,3],'output_type':'FLOAT32','output_order':['Negative','Neutral','Positive'],
 'output_interpretation':'softmax class scores, not calibrated probabilities of a person\'s emotional state',
 'export_method':'Manually constructed standards-based TFLite FlatBuffer from trained PyTorch weights; conventional Keras-to-TFLite conversion example included',
 'tflite_bytes':len(blob),
 'limitations':'English only, short review-like text, artificial training data, weak on sarcasm, multilingual language, contextual ambiguity and complex negation. Verify Android build and prediction separately.'
}
(ROOT/'MODEL_CARD.json').write_text(json.dumps(card,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
(ROOT/'ml/independent_examples.json').write_text(json.dumps([{'text':x,'expected':int(y),'predicted':int(p)} for (x,y),p in zip(independent,pred)],indent=2)+'\n',encoding='utf8')
print('Model:',len(blob),'bytes; vocabulary:',len(vocabulary),'features')
