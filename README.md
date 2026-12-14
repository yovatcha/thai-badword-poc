# Thai Profanity Detection — Machine Learning POC

Proof of Concept สำหรับตรวจจับคำหยาบในข้อความภาษาไทยด้วย **PyThaiNLP + TF-IDF + Logistic Regression**
ไม่ใช้ Deep Learning / LLM / GPU

```text
Problem → Dataset → Preprocessing → TF-IDF → Logistic Regression → Evaluation → Prediction → REST API → Limitations → Future Improvements
```

> เป็น POC เพื่อเรียนรู้และพิสูจน์ feasibility **ไม่ใช่ production-grade moderation system**

---

## 1. Problem

รับข้อความภาษาไทย แล้วจำแนกเป็น 2 classes

| label | category    | ความหมาย                 |
|------:|-------------|--------------------------|
| `0`   | `polite`    | สุภาพ / ไม่พบคำหยาบ      |
| `1`   | `profanity` | ไม่สุภาพ / พบคำหยาบ      |

Keyword matching อย่างเดียวไม่ใช่ ML — เป้าหมายคือทดลอง **binary text classification** จริง ๆ
โดย model ต้องเรียนรู้ pattern จากข้อมูล และรับมือกับการหลบ filter ได้ในระดับหนึ่ง

## 2. Quick start

```bash
# 1) สร้าง environment (Python 3.11+)
python3 -m venv .venv && source .venv/bin/activate      # หรือ: uv venv .venv --python 3.11
pip install -r requirements.txt                          # หรือ: uv pip install -r requirements.txt

# 2) train + เปรียบเทียบ model + save
python -m src.train

# 3) evaluate model ที่ save ไว้ (held-out test set + probe cases)
python -m src.evaluate

# 4) CLI demo
python -m src.predict                # interactive
python -m src.predict "ไอ้สัส"       # one-shot

# 5) REST API
uvicorn api.main:app --reload
# → http://127.0.0.1:8000/docs

# 6) tests
pytest
```

จากนั้นเลือกโหมดที่ต้องการ:

| ต้องการทำอะไร | คำสั่ง |
|---|---|
| เปิด REST API | `uvicorn api.main:app --reload` |
| ทดลองพิมพ์ข้อความใน CLI | `python -m src.predict` |
| predict ครั้งเดียว | `python -m src.predict "ไอ้สัส"` |
| train model ใหม่ | `python -m src.train` |
| evaluate | `python -m src.evaluate` |
| รันเทสต์ | `pytest` |

- API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) — health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- `GET /` ได้ 404 เพราะไม่มีหน้าแรก ใช้ `/docs` `/health` `/predict` แทน
- ถ้ามี `models/profanity_model.joblib` อยู่แล้ว **ไม่ต้อง train ก่อน** ก็ลอง API / CLI ได้
- CLI ต้องเปิดเทอร์มินัลอีกอันถ้า uvicorn กำลังรันอยู่

ไม่มี absolute path ใน code — ทุก path resolve จาก `src/config.py` เทียบกับ project root

## 3. Project structure

```text
thai-bad-word-detect-poc/
├── data/
│   └── dataset.csv             # 470 rows, balanced 235/235
├── models/                     # สร้างโดย src.train (git-ignored)
│   ├── profanity_model.joblib  # sklearn Pipeline ทั้งชุด (preprocess + tfidf + clf)
│   └── model_metadata.json     # config ที่เลือก + metrics ของทุก config
├── reports/
│   └── evaluation.md           # evaluation report (สร้างโดย src.train)
├── src/
│   ├── config.py               # paths, threshold, split settings
│   ├── data.py                 # load + stratified split
│   ├── preprocessing.py        # normalize → tokenize → stopwords → join
│   ├── train.py                # train / compare configs / save
│   ├── evaluate.py             # metrics + probe cases CLI
│   └── predict.py              # ProfanityPredictor + CLI demo
├── api/
│   └── main.py                 # FastAPI (model โหลดครั้งเดียวตอน startup)
├── tests/
│   ├── test_preprocessing.py
│   ├── test_predict.py
│   └── test_api.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## 4. Dataset

`data/dataset.csv` มี 470 แถว (polite 235 / profanity 235) เขียนขึ้นเองสำหรับ POC ประกอบด้วย

* ข้อความสุภาพทั่วไป: ทักทาย ขอบคุณ ขอความช่วยเหลือ งาน อาหาร ท่องเที่ยว ฯลฯ
* **hard negatives**: ข้อความบ่น/ไม่พอใจ/อารมณ์ลบ แต่ไม่มีคำหยาบ (`ไม่พอใจกับบริการครั้งนี้เลยครับ`)
* ข้อความหยาบหลากหลายรูปแบบ: คำด่า สรรพนามหยาบ คำหยาบผสมคำสุภาพ (`ขอบคุณนะ ไอ้เหี้ย`)
* กรณีหลบ filter:

| เทคนิค                | ตัวอย่างใน dataset            |
|-----------------------|-------------------------------|
| เว้นวรรค              | `ไอ้ สัส`, `สั ส`, `ม ึ ง`      |
| punctuation           | `ไอ-สัส`, `ส.ั.ส`, `เหี้-ย`, `สัส!!!` |
| ตัวเลข/อักษรละตินแทน | `เหี้e`, `มึง111`             |
| ซ้ำตัวอักษร           | `มึงงง`, `เหี้ยยยยยยย`        |
| slang / สะกดแปลง      | `เชี่ย`, `สาสสส`, `ไอ้ส๊าส`   |
| ผสมไทย/อังกฤษ/emoji  | `fuck มึง`, `เหี้ยมาก 😡`       |
| context (ไม่หยาบ)     | `ตัวเหี้ยเป็นสัตว์เลื้อยคลาน…` (label 0) |

CSV format: `text,label` — เพิ่มข้อมูลแล้วรัน `python -m src.train` ใหม่ได้ทันที

## 5. Preprocessing (`src/preprocessing.py`)

pipeline เดียวกัน 100% ทั้ง training และ inference เพราะถูกฝังใน sklearn `Pipeline` ผ่าน `FunctionTransformer(preprocess_batch)` แล้ว serialize ไปกับ model

```text
raw text
  ↓ normalize_text   NFC + pythainlp.normalize, lowercase,
                     ยุบตัวซ้ำ ≥3 → 1 ("มึงงง"→"มึง"), ลบ punctuation/emoji,
                     ปิดช่องว่าง/ขีดระหว่างอักษรไทย ("สั ส"→"สัส", "ไอ-สัส"→"ไอสัส")
  ↓ tokenize         PyThaiNLP newmm
  ↓ remove_stopwords PyThaiNLP stopwords − PROTECTED_WORDS
  ↓ tokens_to_text   join ด้วย space → ป้อน TfidfVectorizer(tokenizer=str.split)
```

ตัวอย่าง

```text
"ขอความกรุณาด้วยครับ"   → ["ขอความกรุณา", "ครับ"]
"ไอสัส"                → ["ไอ", "สัส"]
"ไอ้ สัส"               → ["ไอ้", "สัส"]
"มึงนี่โง่จริงๆ"         → ["มึง", "โง่"]
```

**ข้อสังเกตสำคัญ**: stopword list ของ PyThaiNLP มีทั้ง `กู` `มึง` (สรรพนามหยาบ) และ `ครับ` `ค่ะ` (คำสุภาพ)
ถ้าลบตามปกติ model จะเสีย signal สำคัญที่สุดไป จึงมี `PROTECTED_WORDS` ที่ไม่ถูกลบ

## 6. TF-IDF

`TfidfVectorizer` (sublinear TF) รับ token string จาก preprocessing ทดลอง 2 configs

* Model A: `ngram_range=(1, 1)` unigram
* Model B: `ngram_range=(1, 2)` unigram + bigram

## 7. Logistic Regression

`LogisticRegression(C=5, class_weight="balanced", max_iter=1000)` ใน `Pipeline`

```text
Raw Thai Text → preprocess → TfidfVectorizer → LogisticRegression → predict_proba
```

## 8. Train / Test & Evaluation

* Stratified split 80/20 (`random_state=42`) → train 376 / test 94
* 5-fold stratified cross-validation บน training split (F1)
* ไม่ใช้ training accuracy เป็นตัวตัดสิน (แสดงไว้เพื่อเช็ค over-fitting เท่านั้น)

ผลจาก `python -m src.train` (ดูรายละเอียดใน [`reports/evaluation.md`](reports/evaluation.md))

| Model                         | Accuracy | Precision | Recall | F1    | CV F1 (5-fold) | FP | FN | Vocab |
|-------------------------------|---------:|----------:|-------:|------:|---------------:|---:|---:|------:|
| A: TF-IDF unigram             | 0.979    | 1.000     | 0.957  | 0.978 | 0.956 ± 0.022  | 0  | 2  | 400   |
| B: TF-IDF unigram + bigram    | 0.979    | 1.000     | 0.957  | 0.978 | 0.953 ± 0.026  | 0  | 2  | 902   |

**สรุป**: บน dataset นี้ทั้งสอง config ให้ผลบน test set เท่ากัน bigram ไม่ช่วยเพราะข้อความสั้น (ส่วนมาก 1–5 tokens หลังตัด stopwords)
และ bigram ส่วนใหญ่โผล่แค่ครั้งเดียว ทำให้ feature เพิ่มขึ้น 2 เท่าโดยไม่เพิ่ม signal — script จึงเลือก **Model A (unigram)** ตามกติกา
"F1 เท่ากัน → CV F1 สูงกว่า → feature น้อยกว่า" หาก dataset ใหญ่ขึ้นและมีประโยคยาวขึ้น bigram น่าจะเริ่มมีประโยชน์ (เช่นแยก `ตัว เหี้ย` ออกจาก `ไอ้ เหี้ย`)

**Accuracy อย่างเดียวไม่พอ** — ต้องดู confusion matrix

```text
                 pred polite  pred profanity
actual polite             47               0     ← False Positive = 0 (ไม่บล็อกคนสุภาพผิด)
actual profanity           2              45     ← False Negative = 2 (คำหยาบหลุด)
```

2 แถวที่หลุดคือ `ระยำ` และ `อีดอก` — คำเดี่ยวที่มีใน dataset ครั้งเดียวและตกไปอยู่ใน test split พอดี
model จึงไม่เคยเห็นตอน train (ข้อจำกัดของ dataset เล็ก + word-level features)

### Probe cases (plan §11) — `python -m src.evaluate`

| Text | Group | Expected | Predicted | Confidence | OK |
|---|---|---|---|---:|:-:|
| สวัสดีครับ | normal | polite | polite | 0.95 | ✅ |
| ขอบคุณครับ | normal | polite | polite | 0.96 | ✅ |
| วันนี้อากาศดี | normal | polite | polite | 0.91 | ✅ |
| ช่วยผมหน่อยครับ | normal | polite | polite | 0.97 | ✅ |
| ไอ้สัส | profanity | profanity | profanity | 1.00 | ✅ |
| เหี้ยมาก | profanity | profanity | profanity | 0.98 | ✅ |
| มึงโง่จริงๆ | profanity | profanity | profanity | 0.99 | ✅ |
| ไอ้ สัส | obfuscated | profanity | profanity | 1.00 | ✅ |
| มึงงง | obfuscated | profanity | profanity | 0.99 | ✅ |
| เหี้e | obfuscated | profanity | profanity | 0.78 | ✅ (ต่ำกว่า threshold → review) |
| สั ส | obfuscated | profanity | profanity | 0.94 | ✅ |
| ไอ-สัส | obfuscated | profanity | profanity | 0.82 | ✅ |
| ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง | context | polite | profanity | 0.56 | ❌ (ต่ำกว่า threshold → review) |

กรณี obfuscated ผ่านทั้งหมดเพราะ normalization ปิดช่องว่าง/ยุบตัวซ้ำ ส่วน `เหี้e` ผ่านด้วย confidence ต่ำ
(tokenizer แตกเป็น `เห` `ี้` `e` ซึ่ง model เรียนจากตัวอย่างในชุด train) กรณี context ทายผิดตามคาด แต่ถูก flag ให้ review

## 9. Prediction

```python
from src.predict import predict

predict("มึงนี่โง่จริงๆ")
```

```json
{
  "text": "มึงนี่โง่จริงๆ",
  "label": 1,
  "category": "profanity",
  "confidence": 0.9879,
  "needs_review": false,
  "threshold": 0.8,
  "profanity_probability": 0.9879,
  "polite_probability": 0.0121
}
```

### Confidence threshold

* `label` / `category` ตัดที่ probability 0.5 (argmax)
* `confidence` = probability ของ class ที่ทาย
* `needs_review = confidence < threshold` — default `0.80` ปรับได้ด้วย env `PROFANITY_THRESHOLD=0.9`
  หรือ `ProfanityPredictor(threshold=0.9)` โดยไม่ต้อง train ใหม่

```text
confidence >= 0.80 → เชื่อผลได้
confidence <  0.80 → uncertain / ส่งให้คน review
```

### CLI demo

```text
$ python -m src.predict
> สวัสดีครับ
Prediction: POLITE
Confidence: 95%

> ไอ้สัส
Prediction: PROFANITY
Confidence: 100%

> ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง
Prediction: PROFANITY (uncertain — below threshold, needs review)
Confidence: 56%
```

## 10. REST API

```bash
uvicorn api.main:app --reload        # Swagger UI: http://127.0.0.1:8000/docs
```

Model โหลดครั้งเดียวใน FastAPI `lifespan` แล้วเก็บใน `app.state.predictor` (มี test ยืนยัน)

| Method | Path             | Description                       |
|--------|------------------|-----------------------------------|
| GET    | `/health`        | `{"status": "ok"}`                |
| GET    | `/info`          | model path, threshold, config     |
| POST   | `/predict`       | classify 1 ข้อความ                |
| POST   | `/predict/batch` | classify หลายข้อความ (≤100)       |

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "มึงนี่โง่จริงๆ"}'
```

```json
{
  "text": "มึงนี่โง่จริงๆ",
  "label": 1,
  "category": "profanity",
  "confidence": 0.9879,
  "needs_review": false,
  "threshold": 0.8,
  "profanity_probability": 0.9879,
  "polite_probability": 0.0121
}
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "ขอบคุณมากครับ"}'
```

```json
{
  "text": "ขอบคุณมากครับ",
  "label": 0,
  "category": "polite",
  "confidence": 0.9572,
  "needs_review": false,
  "threshold": 0.8,
  "profanity_probability": 0.0428,
  "polite_probability": 0.9572
}
```

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Validation: ข้อความว่าง / ไม่มี field `text` / ยาวเกิน 2000 ตัวอักษร → HTTP 422

## 11. Tests

```bash
pytest          # 37 tests
```

* `tests/test_preprocessing.py` — normalization, tokenization, stopword protection, obfuscated variants map to same tokens
* `tests/test_predict.py` — result schema, normal/profanity cases (assert), obfuscated cases (**report only** ตาม plan), threshold
* `tests/test_api.py` — `/health`, `/predict`, `/predict/batch`, validation, model loaded once

test ที่ต้องใช้ model จะถูก skip อัตโนมัติถ้ายังไม่ได้รัน `python -m src.train`

## 12. Limitations

### Context

TF-IDF เป็น bag-of-words ไม่เข้าใจบริบท คำเดียวกันอาจหยาบหรือไม่ก็ได้

```text
"เหี้ย"                       → คำด่า
"ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง"    → ชื่อสัตว์ ไม่ได้ด่า
```

model ปัจจุบันทาย `ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง` เป็น profanity (0.56) — เป็น **false positive จาก context**
threshold ช่วยให้กรณีแบบนี้ถูกส่ง review แทนที่จะบล็อกทันที แต่ไม่ได้แก้ปัญหาที่ต้นเหตุ

### Thai text variations

| รูปแบบ                 | สถานะใน POC                                                        |
|------------------------|--------------------------------------------------------------------|
| spacing / punctuation  | จัดการได้ดีด้วย normalization (`ไอ้ สัส`, `ไอ-สัส`, `ส.ั.ส`)          |
| repeated characters    | ยุบ ≥3 ตัว (`มึงงง`) — แต่ 2 ตัว (`มึงง`) ไม่ยุบ เพราะภาษาไทยมีตัวซ้ำจริง |
| ตัวเลข/ละตินแทนอักษร    | ไม่มี lookalike map — พึ่ง model เรียนจากตัวอย่าง จึง confidence ต่ำ (`เหี้e` 0.78) |
| slang / typo / สะกดใหม่ | ตรวจได้เฉพาะที่มีใน dataset (`เชี่ย`, `สาส`) คำใหม่จะหลุด (unigram ไม่ generalize) |
| mixed Thai/English     | คำอังกฤษเป็น token ปกติ (`fuck`, `stupid`) แต่ vocabulary จำกัด          |
| emoji                  | ถูกลบทิ้งใน normalization — เสีย signal เช่น 🖕                        |
| คำหยาบใหม่/หายาก        | ถ้าไม่เคยเห็นตอน train จะหลุด (ตัวอย่างจริง: `ระยำ`, `อีดอก` ใน test set)     |

### Dataset quality

model ดีได้เท่าที่ dataset ดี ชุดนี้มี 470 แถวที่เขียนขึ้นเอง ยังไม่ใช่ user-generated text จริง
dataset ที่ดีควรมี

* จำนวนมากพอ (หลักพัน–หมื่น) และหลากหลาย domain (แชท เกม คอมเมนต์ รีวิว)
* balanced classes (หรือรู้สัดส่วนจริงเพื่อตั้ง threshold)
* ตัวอย่างที่คำเดียวกันเป็นทั้ง profanity และ non-profanity context
* annotator หลายคน + วัด agreement เพราะ "หยาบ" เป็นเรื่อง subjective
* คำนึงถึงข้อความสุภาพที่มีอารมณ์ลบ (hard negatives) เพื่อลด false positive

ตัวเลข 0.98 บน test set 94 แถวจึง **ไม่ควรตีความว่าใช้งานจริงได้** — เป็นแค่ baseline สำหรับ benchmark

## 13. Future improvements (ยังไม่ทำใน POC)

* **Character n-gram TF-IDF** (`analyzer="char_wb"`) — ทนต่อ typo / ตัวซ้ำ / ตัวแทนอักษรได้ดีกว่า word-level
* **Word embeddings**: fastText (มี Thai pretrained), Word2Vec, thai2fit
* **Transformer**: WangchanBERTa, Thai BERT, XLM-R — เข้าใจบริบท `ตัวเหี้ย` vs `ไอ้เหี้ย`
* **Sequence models**: LSTM / BiGRU บน token embeddings
* **Context-aware classification** โดยดูข้อความก่อนหน้าใน conversation
* **Multi-class moderation**: profanity / toxicity / hate speech / harassment / sarcasm
* **Profanity severity score** (mild → severe) แทน binary
* **Lookalike / leet normalization** และ Thai-specific spelling variation dictionary
* Active learning: เก็บกรณี `needs_review` ให้คนติดป้ายแล้วนำกลับมา train
* Threshold tuning ด้วย precision-recall curve ตาม cost ของ FP vs FN ในแต่ละ use case

เป้าหมายคือให้ POC นี้เป็น **baseline** สำหรับ benchmark กับ model ที่ซับซ้อนขึ้นใน phase ถัดไป

## 14. Definition of Done checklist

- [x] train model จาก dataset ได้ (`python -m src.train`)
- [x] save / load model ได้ (joblib Pipeline)
- [x] รับข้อความภาษาไทยใหม่ → classify `polite` / `profanity` + confidence
- [x] evaluation metrics: accuracy, precision, recall, F1, confusion matrix, CV
- [x] เปรียบเทียบ unigram vs unigram+bigram (`reports/evaluation.md`)
- [x] REST API (`/health`, `/predict`) — model load ครั้งเดียว
- [x] CLI demo (`python -m src.predict`)
- [x] automated tests (`pytest`, 37 tests)
- [x] ไม่มี hard-coded absolute paths
- [x] training และ inference ใช้ preprocessing pipeline เดียวกัน (ฝังใน Pipeline)


```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m src.predict
uvicorn api.main:app --reload
pytest
```