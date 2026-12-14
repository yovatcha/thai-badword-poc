# Project POC: Thai Profanity Detection using Machine Learning

## Objective

สร้าง Proof of Concept (POC) สำหรับระบบตรวจจับคำหยาบในข้อความภาษาไทย โดยใช้ Machine Learning และ NLP

ระบบต้องสามารถรับข้อความภาษาไทยจากผู้ใช้ แล้วจำแนกข้อความออกเป็น 2 classes:

* `0` = สุภาพ / ไม่พบคำหยาบ
* `1` = ไม่สุภาพ / พบคำหยาบ

POC นี้ได้รับแรงบันดาลใจจากแนวทางในบทความ:
https://dev.to/nnamenatchx/ai-trwcchcchabkhamhyaabainkhkhwaamphaasaaaithydwy-machine-learning-cbf

แนวทางหลัก:

* Thai NLP
* Word Tokenization
* Stopword Removal
* TF-IDF Vectorization
* Logistic Regression
* Binary Text Classification

---

## Tech Stack

ใช้:

* Python 3.11+
* PyThaiNLP
* scikit-learn
* pandas
* numpy
* joblib
* FastAPI
* Uvicorn

ไม่ต้องใช้ Deep Learning, LLM หรือ GPU ใน POC version

---

## Project Structure

สร้าง project structure ประมาณนี้:

```text
thai-profanity-detector/
├── data/
│   └── dataset.csv
├── models/
│   └── profanity_model.joblib
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
├── api/
│   └── main.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 1. Dataset

สร้าง dataset สำหรับ POC ในรูปแบบ CSV:

```csv
text,label
สวัสดีครับ,0
ขอบคุณมากครับ,0
วันนี้อากาศดีมาก,0
ช่วยอธิบายเรื่องนี้ให้หน่อยครับ,0
ไอ้สัส,1
มึงนี่โง่จริงๆ,1
เหี้ยมาก,1
ไปตายซะ,1
```

Dataset ต้องมีจำนวนข้อมูลมากพอสำหรับ POC และควรมีความหลากหลายของรูปแบบข้อความ

เพิ่มกรณีที่ผู้ใช้อาจพยายามหลบ filter เช่น:

* การเว้นวรรค
* การใส่ punctuation
* การใช้ตัวเลขแทนตัวอักษร
* การซ้ำตัวอักษร
* การใช้คำหยาบร่วมกับคำสุภาพ
* slang ภาษาไทย

ตัวอย่าง:

```text
ไอ้ สัส
มึงงง
เหี้e
สั ส
ไอ-สัส
```

หมายเหตุ:

อย่าถือว่า keyword matching เพียงอย่างเดียวคือ Machine Learning solution เพราะเป้าหมายของ POC คือการทดลอง Text Classification

---

# 2. Text Preprocessing

สร้าง preprocessing pipeline สำหรับภาษาไทยด้วย PyThaiNLP

ขั้นตอน:

1. Normalize text
2. Thai word tokenization
3. Remove stopwords
4. Convert tokens กลับเป็นข้อความสำหรับ TF-IDF

ตัวอย่าง:

```text
"ขอความกรุณาด้วยครับ"
        ↓
["ขอ", "ความกรุณา"]

"ไอสัส"
        ↓
["ไอ", "สัส"]
```

ควรแยก preprocessing ออกมาเป็น function ที่สามารถนำไปใช้ทั้งตอน training และ prediction ได้

สำคัญมาก:

**Training preprocessing และ inference preprocessing ต้องเหมือนกัน**

---

# 3. TF-IDF

ใช้ `TfidfVectorizer` จาก scikit-learn

เป้าหมาย:

```text
Thai text
   ↓
Tokenization
   ↓
TF-IDF
   ↓
Numerical feature vector
```

รองรับทั้ง unigram และ bigram เช่น:

```python
ngram_range=(1, 2)
```

ทดลองเปรียบเทียบ:

* unigram `(1, 1)`
* unigram + bigram `(1, 2)`

และบันทึกผล evaluation

---

# 4. Machine Learning Model

ใช้:

```text
Logistic Regression
```

สำหรับ binary classification:

```text
0 = polite
1 = profanity
```

Pipeline ควรมีลักษณะ:

```text
Raw Thai Text
      ↓
Preprocessing
      ↓
TF-IDF Vectorizer
      ↓
Logistic Regression
      ↓
Prediction
```

ใช้ `Pipeline` ของ scikit-learn หากเหมาะสม เพื่อป้องกัน preprocessing mismatch

---

# 5. Train / Validation / Test

แบ่ง dataset เป็น:

```text
80% Training
20% Testing
```

ใช้ stratified split เพื่อรักษาสัดส่วนของ classes

ถ้า dataset มีจำนวนข้อมูลเพียงพอ ให้ใช้ validation หรือ cross-validation เพิ่มเติม

ห้าม evaluate ด้วย training data เพียงอย่างเดียว

---

# 6. Evaluation

แสดง metrics อย่างน้อย:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

ตัวอย่าง output:

```text
Accuracy : 0.92
Precision: 0.91
Recall   : 0.94
F1 Score : 0.92
```

เน้นว่า **Accuracy อย่างเดียวไม่เพียงพอ**

โดยเฉพาะ profanity detection ควรสนใจ:

```text
False Positive
False Negative
```

ด้วย

---

# 7. Prediction

สร้าง function:

```python
predict(text)
```

ผลลัพธ์ควรมี:

```json
{
  "text": "ข้อความตัวอย่าง",
  "label": 1,
  "category": "profanity",
  "confidence": 0.94
}
```

สำหรับข้อความสุภาพ:

```json
{
  "text": "ขอบคุณมากครับ",
  "label": 0,
  "category": "polite",
  "confidence": 0.98
}
```

---

# 8. Confidence Threshold

อย่า assume ว่า prediction ทุกครั้งต้องเป็น binary ที่มั่นใจ 100%

กำหนด threshold เช่น:

```text
confidence >= 0.80
    → profanity

confidence < 0.80
    → review / uncertain
```

หรือแสดง probability:

```json
{
  "profanity_probability": 0.83,
  "polite_probability": 0.17
}
```

ออกแบบให้ threshold สามารถปรับได้ภายหลัง

---

# 9. REST API

สร้าง FastAPI endpoint:

```http
POST /predict
```

Request:

```json
{
  "text": "มึงนี่โง่จริงๆ"
}
```

Response:

```json
{
  "text": "มึงนี่โง่จริงๆ",
  "label": 1,
  "category": "profanity",
  "confidence": 0.96
}
```

เพิ่ม endpoint:

```http
GET /health
```

Response:

```json
{
  "status": "ok"
}
```

Model ต้องถูก load ครั้งเดียวตอน application startup ไม่ควร load model ใหม่ทุก request

---

# 10. CLI Demo

สร้าง command สำหรับทดลอง model แบบง่าย:

```bash
python -m src.predict
```

จากนั้นให้ user สามารถพิมพ์:

```text
> สวัสดีครับ
Prediction: POLITE
Confidence: 98%

> ไอ้สัส
Prediction: PROFANITY
Confidence: 97%
```

---

# 11. Test Cases

สร้าง test cases สำหรับ:

### Normal

```text
สวัสดีครับ
ขอบคุณครับ
วันนี้อากาศดี
ช่วยผมหน่อยครับ
```

Expected:

```text
POLITE
```

### Profanity

```text
ไอ้สัส
เหี้ยมาก
มึงโง่จริงๆ
```

Expected:

```text
PROFANITY
```

### Obfuscated text

```text
ไอ้ สัส
มึงงง
เหี้e
```

ให้ระบบทดลองดูว่า model สามารถ detect ได้หรือไม่

ไม่จำเป็นต้องบังคับว่าทุกกรณีต้องถูกต้อง 100% แต่ต้อง report ผลลัพธ์ออกมา

---

# 12. Important ML Considerations

ใน README ต้องอธิบาย limitation ของ POC:

### Context

คำบางคำอาจเป็นคำหยาบหรือไม่หยาบขึ้นอยู่กับบริบท

ตัวอย่าง:

```text
"เหี้ย"
```

อาจเป็นคำด่า

แต่:

```text
"ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง"
```

ไม่ได้มี intent ที่เป็นการด่า

ดังนั้น keyword matching และ simple TF-IDF classifier อาจมี false positive ได้

---

### Thai Text Variations

รองรับและทดสอบ:

* slang
* spelling variations
* repeated characters
* spacing
* punctuation
* mixed Thai / English
* emoji
* typo

---

### Dataset Quality

อธิบายว่า model จะดีหรือไม่ดีขึ้นอยู่กับ dataset เป็นอย่างมาก

Dataset ต้องมี:

* จำนวนข้อมูลที่เพียงพอ
* ความหลากหลาย
* balanced classes
* realistic user-generated text
* examples ที่มีทั้ง profanity และ non-profanity contexts

---

# 13. Model Comparison

เพื่อให้ POC มี value มากกว่าแค่ทำตาม tutorial ให้ทดลองอย่างน้อย 2 configurations:

### Model A

```text
TF-IDF
+
Logistic Regression
```

### Model B

```text
TF-IDF (unigram + bigram)
+
Logistic Regression
```

เปรียบเทียบ:

| Model                   | Accuracy | Precision | Recall | F1 |
| ----------------------- | -------: | --------: | -----: | -: |
| TF-IDF unigram          |        - |         - |      - |  - |
| TF-IDF unigram + bigram |        - |         - |      - |  - |

สรุปว่า configuration ไหนเหมาะกับ dataset นี้มากกว่า

---

# 14. Deliverables

เมื่อทำ POC เสร็จ ต้องมี:

1. Working Python project
2. Dataset
3. Training script
4. Saved model
5. Evaluation report
6. CLI prediction
7. FastAPI REST API
8. Unit tests
9. README
10. Example API request/response

README ต้องอธิบาย:

```text
Problem
↓
Dataset
↓
Preprocessing
↓
TF-IDF
↓
Logistic Regression
↓
Evaluation
↓
Prediction
↓
REST API
↓
Limitations
↓
Future Improvements
```

---

# 15. Future Improvements

ระบุแนวทางต่อยอด แต่ **ยังไม่ต้อง implement ใน POC**

เช่น:

* fastText
* Word2Vec
* Thai BERT
* WangchanBERTa
* LSTM
* Transformer
* Context-aware classification
* Multi-class moderation
* Profanity severity score
* Toxicity detection
* Hate speech detection
* Sarcasm detection

เป้าหมายคือให้ POC สามารถนำไป benchmark กับ model ที่ซับซ้อนขึ้นใน phase ถัดไปได้

---

# Definition of Done

ถือว่า POC เสร็จเมื่อ:

* สามารถ train model จาก dataset ได้
* สามารถ save/load model ได้
* สามารถรับข้อความภาษาไทยใหม่ได้
* สามารถ classify เป็น `polite` / `profanity`
* แสดง confidence ได้
* มี evaluation metrics
* มี REST API
* มี automated tests
* สามารถรัน project ใหม่ตั้งแต่ต้นตาม README ได้
* ไม่มี hard-coded absolute paths
* Training และ inference ใช้ preprocessing pipeline เดียวกัน

เน้นว่า project นี้เป็น **POC สำหรับเรียนรู้และพิสูจน์ feasibility** ไม่ใช่ production-grade moderation system
