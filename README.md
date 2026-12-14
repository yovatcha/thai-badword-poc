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
│   └── dataset.csv             # polite / profanity rows for the POC
├── models/                     # สร้างโดย src.train (git-ignored)
│   ├── profanity_model.joblib  # sklearn Pipeline ทั้งชุด (preprocess + tfidf + clf)
│   └── model_metadata.json     # config ที่เลือก + tuned threshold + metrics
├── reports/
│   └── evaluation.md           # evaluation report (สร้างโดย src.train)
├── src/
│   ├── config.py               # paths, costs, threshold, split settings
│   ├── data.py                 # load + stratified split
│   ├── preprocessing.py        # normalize (lookalike/emoji) → tokenize → stopwords → join
│   ├── lexicon.py              # hybrid gazetteer + context allowlist
│   ├── threshold.py            # precision-recall / cost-based decision threshold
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

`data/dataset.csv` มี ~580 แถว เขียนขึ้นเองสำหรับ POC ประกอบด้วย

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
                     ยุบตัวซ้ำ ≥3 → 1 ("มึงงง"→"มึง"), เก็บ 🖕 เป็น `emoji_rude`,
                     ปิดช่องว่าง/ขีดระหว่างอักษรไทย ("สั ส"→"สัส", "ไอ-สัส"→"ไอสัส"),
                     lookalike หลังตัวไทย (`เหี้e`→`เหี้ย`, `สัs`→`สัส`)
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

`TfidfVectorizer` (sublinear TF) รับ token string จาก preprocessing ทดลอง 3 configs

* Model A: word `ngram_range=(1, 1)` unigram
* Model B: word `ngram_range=(1, 2)` unigram + bigram
* Model C: word unigram + `char_wb` n-grams `(2, 5)` (FeatureUnion) — ทน typo / substring ของคำที่ train ไม่เคยเห็นทั้งคำ

## 7. Logistic Regression

`LogisticRegression(C=5, class_weight="balanced", max_iter=1000)` ใน `Pipeline`

```text
Raw Thai Text → preprocess → TF-IDF (word ± char) → LogisticRegression → predict_proba
                 → lexicon / allowlist blend → decision threshold
```

## 8. Train / Test & Evaluation

* Stratified split 80/20 (`random_state=42`) → ดูจำนวนล่าสุดใน evaluation report
* 5-fold stratified cross-validation บน training split (F1)
* Decision threshold tune จาก CV `predict_proba` (cost = FP×1.0 + FN×1.5 โดย default)
* ไม่ใช้ training accuracy เป็นตัวตัดสิน (แสดงไว้เพื่อเช็ค over-fitting เท่านั้น)

ผลจาก `python -m src.train` (pipeline อย่างเดียว, ดู [`reports/evaluation.md`](reports/evaluation.md))

| Model | Accuracy | Precision | Recall | F1 | CV F1 | FP | FN | Vocab | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: word unigram | 0.932 | 0.938 | 0.938 | 0.938 | 0.960 | 4 | 4 | 439 | 0.490 |
| B: word unigram+bigram | 0.940 | 0.938 | 0.953 | 0.946 | 0.956 | 4 | 3 | 1027 | 0.434 |
| C: word unigram + char_wb 2–5 **(selected)** | 0.940 | 0.913 | 0.984 | 0.947 | 0.978 | 6 | 1 | 5740 | 0.326 |

กติกาเลือกโมเดล: **F1 บน test ที่ tuned threshold → CV F1 → vocab น้อยกว่า**

Model C ถูกเลือกเพราะ F1 สูงสุดและ CV F1 สูงกว่ามาก char n-gram จับ substring ของคำหยาบได้แม้ train ไม่เคยเห็นทั้งคำ — tradeoff คือ FP เพิ่มขึ้นเล็กน้อยและ threshold ต่ำลงเพราะ FN แพงกว่า FP

`python -m src.evaluate` วัด **pipeline + lexicon + allowlist** (ทาง inference จริง):

```text
                 pred polite  pred profanity
actual polite             46               7     ← False Positive (lexicon ดันบางประโยคสุภาพ)
actual profanity           0              64     ← False Negative = 0 บน test ชุดนี้
```

### Probe cases (plan §11) — `python -m src.evaluate`

| Text | Group | Expected | Predicted | Confidence | OK |
|---|---|---|---|---:|:-:|
| สวัสดีครับ | normal | polite | polite | 0.97 | ✅ |
| ขอบคุณครับ | normal | polite | polite | 0.99 | ✅ |
| วันนี้อากาศดี | normal | polite | polite | 0.94 | ✅ |
| ช่วยผมหน่อยครับ | normal | polite | polite | 0.99 | ✅ |
| ไอ้สัส | profanity | profanity | profanity | 1.00 | ✅ |
| เหี้ยมาก | profanity | profanity | profanity | 0.99 | ✅ |
| มึงโง่จริงๆ | profanity | profanity | profanity | 1.00 | ✅ |
| ไอ้ สัส | obfuscated | profanity | profanity | 1.00 | ✅ |
| มึงงง | obfuscated | profanity | profanity | 0.99 | ✅ |
| เหี้e | obfuscated | profanity | profanity | 0.99 | ✅ |
| สั ส | obfuscated | profanity | profanity | 0.98 | ✅ |
| ไอ-สัส | obfuscated | profanity | profanity | 0.98 | ✅ |
| ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง | context | polite | polite | 0.81 | ✅ |

`เหี้e` ผ่านเพราะ lookalike `e→ย` หลังอักษรไทย กรณี `ตัวเหี้ย…` ผ่านเพราะ context allowlist — pattern ใหม่ที่ไม่อยู่ในลิสต์ยัง FP ได้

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
  "threshold": 0.85,
  "decision_threshold": 0.326,
  "profanity_probability": 0.9879,
  "polite_probability": 0.0121,
  "decision_source": "hybrid",
  "lexicon_hits": ["มึง"]
}
```

### Confidence / decision threshold

* `label` ตัดที่ `P(profanity) >= decision_threshold`
* `decision_threshold` **tune จาก CV probabilities** ตอน `src.train` โดยลด `FP×PROFANITY_FP_COST + FN×PROFANITY_FN_COST` (default FN แพงกว่า FP นิดหน่อย: 1.5 vs 1.0) แล้วเก็บใน `models/model_metadata.json`
* override ตอนรันด้วย `PROFANITY_DECISION_THRESHOLD=0.4` โดยไม่ต้อง train ใหม่
* `needs_review` เมื่อ `|P(profanity) - decision_threshold| < review_margin` (default `0.15`)
  ปรับด้วย `PROFANITY_REVIEW_MARGIN` หรือของเก่า `PROFANITY_THRESHOLD` (ถูกแปลงเป็น `1 - value`)
* แชทสาธารณะที่กลัวบล็อกคนสุภาพ → เพิ่ม `PROFANITY_FP_COST` แล้ว train ใหม่ (threshold สูงขึ้น ยอม FN)
* ฟิลเตอร์เข้ม → เพิ่ม `PROFANITY_FN_COST` (threshold ต่ำลง ยอม FP)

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
Prediction: POLITE
Confidence: …   # allowlist ลด P(profanity) เมื่อเป็นบริบทสัตว์ / อธิบายคำ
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
pytest
```

* `tests/test_preprocessing.py` — normalization, lookalike, rude emoji, tokenization, stopword protection
* `tests/test_lexicon.py` — gazetteer hits, allowlist, hybrid boost
* `tests/test_threshold.py` — cost-based threshold tuning
* `tests/test_predict.py` — result schema, normal/profanity cases (assert), obfuscated cases (**report only** ตาม plan)
* `tests/test_api.py` — `/health`, `/predict`, `/predict/batch`, validation, model loaded once

test ที่ต้องใช้ model จะถูก skip อัตโนมัติถ้ายังไม่ได้รัน `python -m src.train`

## 12. Limitations

### Context

TF-IDF เป็น bag-of-words ไม่เข้าใจบริบท คำเดียวกันอาจหยาบหรือไม่ก็ได้

```text
"เหี้ย"                       → คำด่า
"ตัวเหี้ยเป็นสัตว์ชนิดหนึ่ง"    → ชื่อสัตว์ ไม่ได้ด่า
```

inference ใช้ **context allowlist** ลด P(profanity) เมื่อเจอแบบ `ตัวเหี้ย` / `คำว่าเหี้ย` — ยังไม่ใช่ความเข้าใจบริบทจริง ถ้าประโยคใหม่ไม่อยู่ใน pattern ยัง FP ได้

### Thai text variations

| รูปแบบ                 | สถานะใน POC                                                        |
|------------------------|--------------------------------------------------------------------|
| spacing / punctuation  | จัดการได้ดีด้วย normalization (`ไอ้ สัส`, `ไอ-สัส`, `ส.ั.ส`)          |
| repeated characters    | ยุบ ≥3 ตัว (`มึงงง`) — แต่ 2 ตัว (`มึงง`) ไม่ยุบ เพราะภาษาไทยมีตัวซ้ำจริง |
| ตัวเลข/ละตินแทนอักษร    | lookalike แบบจำกัดเมื่อตัวละตินติดอักษรไทย (`เหี้e`→`เหี้ย`) แมปกว้างเกินไปจะพังคำอังกฤษ |
| slang / typo / สะกดใหม่ | ตรวจได้เฉพาะที่มีใน dataset (`เชี่ย`, `สาส`) คำใหม่จะหลุด (unigram ไม่ generalize) |
| mixed Thai/English     | คำอังกฤษเป็น token ปกติ (`fuck`, `stupid`) แต่ vocabulary จำกัด          |
| emoji                  | 🖕 ถูกเก็บเป็น token `emoji_rude` อีโมจิอื่นยังถูกลบ |
| คำหยาบใหม่/หายาก        | lexicon ช่วยถ้าอยู่ใน gazetteer — คำใหม่ที่ไม่อยู่ทั้ง train และลิสต์ยังหลุด |

### Dataset quality

model ดีได้เท่าที่ dataset ดี ชุดนี้เขียนขึ้นเอง ยังไม่ใช่ user-generated text จริง
dataset ที่ดีควรมี

* จำนวนมากพอ (หลักพัน–หมื่น) และหลากหลาย domain (แชท เกม คอมเมนต์ รีวิว)
* balanced classes (หรือรู้สัดส่วนจริงเพื่อตั้ง threshold)
* ตัวอย่างที่คำเดียวกันเป็นทั้ง profanity และ non-profanity context
* annotator หลายคน + วัด agreement เพราะ "หยาบ" เป็นเรื่อง subjective
* คำนึงถึงข้อความสุภาพที่มีอารมณ์ลบ (hard negatives) เพื่อลด false positive

ตัวเลข 0.98 บน test set 94 แถวจึง **ไม่ควรตีความว่าใช้งานจริงได้** — เป็นแค่ baseline สำหรับ benchmark

## 13. Future improvements (ยังไม่ทำใน POC)

* **Word embeddings**: fastText (มี Thai pretrained), Word2Vec, thai2fit
* **Transformer**: WangchanBERTa, Thai BERT, XLM-R — เข้าใจบริบท `ตัวเหี้ย` vs `ไอ้เหี้ย`
* **Sequence models**: LSTM / BiGRU บน token embeddings
* **Context-aware classification** โดยดูข้อความก่อนหน้าใน conversation
* **Multi-class moderation**: profanity / toxicity / hate speech / harassment / sarcasm
* **Profanity severity score** (mild → severe) แทน binary
* ขยาย lookalike dictionary แบบ Thai-specific ที่กว้างขึ้น (ตอนนี้จงใจแคบ)
* Active learning: เก็บกรณี `needs_review` ให้คนติดป้ายแล้วนำกลับมา train

เป้าหมายคือให้ POC นี้เป็น **baseline** สำหรับ benchmark กับ model ที่ซับซ้อนขึ้นใน phase ถัดไป

## 14. Definition of Done checklist

- [x] train model จาก dataset ได้ (`python -m src.train`)
- [x] save / load model ได้ (joblib Pipeline)
- [x] รับข้อความภาษาไทยใหม่ → classify `polite` / `profanity` + confidence
- [x] evaluation metrics: accuracy, precision, recall, F1, confusion matrix, CV
- [x] เปรียบเทียบ unigram vs unigram+bigram vs word+char n-gram (`reports/evaluation.md`)
- [x] REST API (`/health`, `/predict`) — model load ครั้งเดียว
- [x] CLI demo (`python -m src.predict`)
- [x] automated tests (`pytest`)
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