# LexiSumm AI - Detailed Line-by-Line Code Documentation

This document provides a detailed, line-by-line explanation of the core files in the **LexiSumm AI** (Legal Text Summarizer) system. It covers the crucial portions of code responsible for user authentication, text extraction/cleaning/chunking, model inference (both extractive and abstractive), Flask routing, and custom machine learning training.

---

## 1. Authentication Manager: [auth.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/auth.py)

This module handles connection to the local MongoDB database, password encryption, registration, and user access validation.

### A. MongoDB Connection Setup (Lines 6-8)
```python
6: client = MongoClient("mongodb://localhost:27017/")
7: db = client['legal_summarizer']
8: users = db['users']
```
* **Line 6**: Initializes a `MongoClient` instance pointing to the default local MongoDB port (`27017`).
* **Line 7**: Connects to the database named `legal_summarizer`. MongoDB creates this database dynamically upon the first document write.
* **Line 8**: Accesses the `users` collection within the database to perform CRUD operations on user records.

---

### B. User Registration Logic (Lines 11-21)
```python
11: def register_user(fullname, email, password):
12:     if users.find_one({"email": email}):
13:         return False
14: 
15:     hashed = generate_password_hash(password)
16:     users.insert_one({
17:         "fullname": fullname,
18:         "email": email,
19:         "password": hashed
20:     })
21:     return True
```
* **Line 12**: Searches the MongoDB `users` collection for a document with the matching `email`.
* **Line 13**: If the user already exists, returns `False` to signal registration failure.
* **Line 15**: Calls Werkzeug's `generate_password_hash` to generate a secure PBKDF2 cryptographic hash of the plain-text password using SHA-256 with a salt.
* **Lines 16-20**: Inserts the name, email, and the hashed password (never plain-text) as a new document.
* **Line 21**: Returns `True` indicating registration succeeded.

---

### C. User Authentication Logic (Lines 24-29)
```python
24: def login_user(email, password):
25:     user = users.find_one({"email": email})
26:     if not user:
27:         return False
28: 
29:     return check_password_hash(user['password'], password)
```
* **Line 25**: Searches the database for the user document containing the given email address.
* **Line 26**: If no matching user is found, returns `False`.
* **Line 29**: Compares the user's stored password hash with the entered password using `check_password_hash`. This library comparison function uses constant-time string comparisons to prevent timing attacks.

---

### D. Route Protection Decorator (Lines 32-38)
```python
32: def login_required(f):
33:     @wraps(f)
34:     def wrapper(*args, **kwargs):
35:         if 'user' not in session:
36:             return redirect('/login')
37:         return f(*args, **kwargs)
38:     return wrapper
```
* **Line 32**: Defines a custom Python decorator `login_required` that takes a route function `f` as input.
* **Line 33**: Uses `functools.wraps` to preserve the original metadata (docstrings, name) of the route function `f`.
* **Line 35**: Inspects the Flask `session` dictionary for the presence of the `'user'` key.
* **Line 36**: If the key is not present, redirects the user's browser to the login page (`/login`).
* **Line 37**: Otherwise, executes the original controller function `f` with its arguments and returns the response.

---

## 2. Text Parser and AI Engine: [summarizer.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/summarizer.py)

This module handles document text extraction, smart formatting cleanup, document chunking, extractive mathematical summarization, and abstractive transformer inference.

### A. Lazy Loading of Large Deep Learning Models (Lines 32-82)
```python
32: def _load_models():
33:     """Load PyTorch models lazily on first use"""
34:     global tokenizer, model, abstractive_summarizer
35:     
36:     if tokenizer is not None:  # Already loaded
37:         return
38:     
39:     try:
40:         # Import transformers and torch only when needed
41:         import torch
42:         from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
43:         
44:         device = 0 if torch.cuda.is_available() else -1
45:         tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
46:         model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
```
* **Line 36**: Implements an optimization check. If `tokenizer` is already loaded, it bypasses execution to prevent duplicate work.
* **Lines 41-42**: Imports `torch` and Hugging Face `transformers` inline. Doing this at runtime prevents startup lag when Flask boots.
* **Line 44**: Detects GPU hardware availability. Sets `device = 0` to use CUDA (NVIDIA GPU acceleration), or `-1` to default to CPU.
* **Lines 45-46**: Downloads/loads the pre-trained `facebook/bart-large-cnn` tokenizer and model architecture into memory.

```python
47:         try:
48:             abstractive_summarizer = pipeline(
49:                 "summarization",
50:                 model=model,
51:                 tokenizer=tokenizer,
52:                 device=device
53:             )
54:         except Exception as p_err:
```
* **Lines 47-53**: Initializes a standard Hugging Face summarization `pipeline`.
* **Lines 54-76**: Fallback block. If the pipeline utility fails to initialize due to a library version conflict, it sets up `_custom_summarizer` which tokenizes inputs manually, pads them, generates outputs using `model.generate()`, and decodes tokens back into plain text.

---

### B. Smart Formatting Cleanup (Lines 87-91)
```python
87: def clean_text(text):
88:     text = text.replace("\n\n", "\n")
89:     text = re.sub(r"\s+", " ", text)
90:     text = text.replace("•", "-")
91:     return text.strip()
```
* **Line 88**: Condenses multiple newlines into single line breaks.
* **Line 89**: Regular expression substitution maps all contiguous white spaces (spaces, tabs, line feed characters) into a single space, removing visual artifacts common in raw PDF extractions.
* **Line 90**: Standardizes bullet points to standard hyphens.

---

### C. File Type Parsing (Lines 97-114)
```python
97: def extract_text(path):
98:     if path.endswith(".pdf"):
99:         reader = PdfReader(path)
100:         text = ""
101:         for page in reader.pages:
102:             try:
103:                 text += page.extract_text() + "\n"
104:             except:
105:                 pass
106:         return clean_text(text)
107: 
108:     elif path.endswith(".docx"):
109:         return clean_text(docx2txt.process(path))
```
* **Line 99**: Instantiates a PyPDF2 `PdfReader` object for PDF files.
* **Lines 101-103**: Iterates through individual pages in the PDF document and extracts plain text.
* **Line 109**: Calls `docx2txt.process(path)` to extract raw text content from Microsoft Word XML schemas.

---

### D. Token-Based Document Chunking (Lines 119-136)
```python
119: def chunk_text(text, max_tokens=900):
120:     _load_models()
121:     if not tokenizer or tokenizer is False:
122:         # Fallback: simple word-based chunking
123:         words = text.split()
124:         chunks = []
125:         for i in range(0, len(words), max_tokens):
126:             chunks.append(' '.join(words[i:i + max_tokens]))
127:         return chunks
```
* **Line 120**: Invokes `_load_models()` to ensure the tokenizer is active.
* **Lines 121-127**: Fallback logic: if PyTorch could not load, splits document text by word counts instead.

```python
129:     tokens = tokenizer.encode(text)
130:     chunks = []
131: 
132:     for i in range(0, len(tokens), max_tokens):
133:         chunk = tokenizer.decode(tokens[i:i + max_tokens])
134:         chunks.append(chunk)
135: 
136:     return chunks
```
* **Line 129**: Converts raw string text into an array of token ID integers using BART's Byte-Pair Encoding (BPE) tokenizer.
* **Lines 132-134**: Loops over token lists in steps of `max_tokens` (900), decodes each slice back into readable text string blocks, and appends them to a chunks list. This protects the model from crashing on documents longer than BART's 1024 token limit.

---

### E. Extractive Mathematical Summarization (Lines 142-180)
```python
142: def extractive_summarize_text(text, length='medium', algorithm='lsa'):
...
155:     num_sentences = sentence_counts.get(length, 5)
156:     
157:     # Initialize parser
158:     parser = PlaintextParser.from_string(text, Tokenizer("english"))
159:     stemmer = Stemmer("english")
```
* **Line 155**: Looks up corresponding sentence counts (e.g. short=3, medium=5, long=8).
* **Line 158**: Instantiates a plaintext parser from the input string using the `sumy` English tokenizer.
* **Line 159**: Initializes a Lancaster stemmer to reduce words to their base roots (e.g., "argued", "argues", "arguing" -> "argu") to accurately compute frequency frequencies.

```python
161:     # Select algorithm
162:     if algorithm == 'lsa':
163:         summarizer = LsaSummarizer(stemmer)
164:     elif algorithm == 'lexrank':
165:         summarizer = LexRankSummarizer(stemmer)
166:     elif algorithm == 'luhn':
167:         summarizer = LuhnSummarizer(stemmer)
...
172:     summarizer.stop_words = get_stop_words("english")
173:     
174:     # Generate summary
175:     summary_sentences = summarizer(parser.document, num_sentences)
176:     
177:     # Join sentences
178:     summary = " ".join(str(sentence) for sentence in summary_sentences)
```
* **Lines 162-169**: Instantiates the selected extractive engine (LSA, LexRank, or Luhn).
* **Line 172**: Pulls standard stop-word lists (e.g., "the", "is", "at") and assigns them to the summarizer to prevent these words from skewing frequency statistics.
* **Line 175**: Executes the mathematical algorithms over parsed sentences to extract the top `num_sentences`.
* **Line 178**: Joins the returned sentences back into a cohesive paragraph.

---

### F. Abstractive Model Summarization (Lines 186-290)
```python
186: def abstractive_summarize_text(text, length='medium'):
187:     _load_models()
188:     
189:     # If PyTorch models failed to load, use extractive as fallback
190:     if not abstractive_summarizer or abstractive_summarizer is None:
191:         return extractive_summarize_text(text, length, 'lsa')
```
* **Line 187**: Ensures the models are loaded.
* **Lines 190-191**: Handles low-resource environment fallbacks by routing request to LSA extractive method if PyTorch models could not be loaded.

```python
217:     # For large documents (>1000 words), pre-filter using fast extractive pass
218:     words = cleaned.split()
219:     if len(words) > 1000:
220:         try:
221:             pre_filtered = extractive_summarize_text(cleaned, length='medium', algorithm='lsa')
222:             if len(pre_filtered.split()) > 50:
223:                 cleaned = pre_filtered
224:         except Exception:
225:             pass
```
* **Lines 219-223**: Optimization for massive documents. If word count is greater than 1000, runs LSA extractive pass first. This filters out the irrelevant boilerplate details of legal documents before feed-forward pass, saving processing time and improving abstractive quality.

```python
229:     # Fast single-pass generation if text fits within model context window (<= 750 words)
230:     cleaned_words = len(cleaned.split())
231:     if cleaned_words <= 750:
232:         try:
233:             import torch
234:             with torch.no_grad():
235:                 out = abstractive_summarizer(
236:                     cleaned,
237:                     max_length=target_max,
238:                     min_length=50,
239:                     do_sample=False,
240:                     num_beams=1
241:                 )
```
* **Line 234**: Uses `torch.no_grad()` to disable PyTorch's auto-differentiation memory tracker. This speeds up feed-forward calculations and halves model execution memory footprint.
* **Lines 235-241**: Feeds the cleaned text block directly to BART model generating summary text using a greedy search (`num_beams=1`, `do_sample=False`).

```python
249:     chunks = chunk_text(cleaned, max_tokens=900)
250: 
251:     # Process multi-chunk documents with greedy search & torch.no_grad()
252:     intermediate_summaries = ""
253:     import torch
254:     with torch.no_grad():
255:         for chunk in chunks:
256:             try:
257:                 chunk_words = len(chunk.split())
258:                 dynamic_max = min(100, max(45, chunk_words // 4))
259: 
260:                 out = abstractive_summarizer(
261:                     chunk,
262:                     max_length=dynamic_max,
263:                     min_length=25,
264:                     do_sample=False,
265:                     num_beams=1
266:                 )
```
* **Line 249**: Splits long text into token-sized chunks if word count is greater than 750.
* **Line 258**: Computes a `dynamic_max` target token limit for the chunk summary (usually 1/4 of the input block length) so that context remains balanced.
* **Lines 260-266**: Summarizes each chunk independently, gathering their output summaries.

```python
274:         try:
275:             final_out = abstractive_summarizer(
276:                 intermediate_summaries,
277:                 max_length=target_max,
278:                 min_length=60,
279:                 do_sample=False,
280:                 num_beams=1
281:             )
282:             if isinstance(final_out, list) and len(final_out) > 0:
283:                 return final_out[0]["summary_text"]
```
* **Lines 275-281**: Performs a final "hierarchical" abstractive pass over the joined intermediate summaries to produce a unified, readable summary.

---

## 3. Web Request Controller: [app.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/app.py)

This module handles routing configurations, file saving structures, session storage, backend execution calls, and output history.

### A. Setup and Startup Execution (Lines 12-24)
```python
12: app = Flask(__name__)
13: app.secret_key = "SECRET_KEY_CHANGE_THIS"
14: app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
15: app.config['SUMMARY_FOLDER'] = SUMMARY_FOLDER
16: app.permanent_session_lifetime = timedelta(days=7)
...
19: for folder in [UPLOAD_FOLDER, SUMMARY_FOLDER]:
20:     if not os.path.exists(folder):
21:         os.mkdir(folder)
22: 
23: # Pre-load PyTorch models eagerly at app startup
24: _load_models()
```
* **Line 12**: Instantiates the core Flask framework.
* **Line 13**: Sets `secret_key` used cryptographically to sign session cookies.
* **Line 16**: Sets session length to 7 days.
* **Lines 19-21**: Automatically creates `uploads/` and `summaries/` folders if they are missing.
* **Line 24**: Calls `_load_models()` on startup so the system can download models during setup rather than making users wait on their first summary generation request.

---

### B. Summary Generation Controller (Lines 69-116)
```python
69: @app.route('/summarize', methods=['POST'])
70: @login_required
71: def summarize():
72:     if 'file' not in request.files:
73:         return "No file uploaded"
74: 
75:     file = request.files['file']
76:     length = request.form['length']
77:     method = request.form.get('method', 'abstractive')
78:     algorithm = request.form.get('algorithm', 'lsa')
```
* **Line 70**: Protects this route using the `@login_required` custom wrapper.
* **Lines 72-78**: Validates request parameters, checking for file uploads and reading parameters (length, algorithm, type).

```python
80:     filename = secure_filename(file.filename)
81:     file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
82:     file.save(file_path)
83: 
84:     text = extract_text(file_path)
```
* **Line 80**: Sanitizes the uploaded filename using `secure_filename` to prevent path traversal security vulnerabilities (e.g., preventing attackers from naming files `../../etc/passwd`).
* **Lines 81-82**: Saves the original file locally to the `uploads/` directory.
* **Line 84**: Calls `extract_text` to extract and clean the text.

```python
86:     # Generate both types of summaries
87:     abstractive_summary = summarize_text(text, length, method='abstractive')
88:     extractive_summary = summarize_text(text, length, method='extractive', algorithm=algorithm)
```
* **Lines 87-88**: Generates both extractive and abstractive summaries regardless of the default user settings. This allows users to switch between tabs instantly on the interface without trigger re-computation.

```python
90:     # Create a summary info dictionary
91:     summary_info = {
92:         'filename': filename,
93:         'length': length,
...
99:         'timestamp': os.path.getctime(file_path)
100:     }
101:     
102:     # Save summary to JSON file
103:     summary_filename = f"{os.path.splitext(filename)[0]}_summary.json"
104:     summary_path = os.path.join(app.config['SUMMARY_FOLDER'], summary_filename)
105:     
106:     with open(summary_path, 'w', encoding='utf-8') as f:
107:         json.dump(summary_info, f, ensure_ascii=False, indent=2)
```
* **Lines 91-100**: Bundles results and original text inside a serializable dictionary.
* **Lines 103-107**: Saves a metadata record as a JSON file in the `summaries/` directory.

---

### C. Retrieving Summary History (Lines 119-143)
```python
119: @app.route('/load_previous')
120: @login_required
121: def load_previous():
122:     # Get all summary files
123:     summary_files = []
124:     for file in os.listdir(app.config['SUMMARY_FOLDER']):
125:         if file.endswith('.json'):
126:             summary_files.append(file)
```
* **Lines 123-126**: Scans the `summaries/` folder to retrieve historical JSON files.

```python
130:         latest_file = max(summary_files, 
131:                          key=lambda x: os.path.getctime(os.path.join(app.config['SUMMARY_FOLDER'], x)))
132:         
133:         with open(os.path.join(app.config['SUMMARY_FOLDER'], latest_file), 'r', encoding='utf-8') as f:
134:             summary_data = json.load(f)
```
* **Lines 130-131**: Compares file creation times (`getctime`) using Python's `max` function to find the most recently written summary file.
* **Lines 133-134**: Parses the target JSON file and renders `result.html` with history records.

---

## 4. Fine-Tuning Pipeline: [model.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/model.py)

This module represents a standalone training utility used to train and fine-tune a smaller Seq2Seq Transformer model (`t5-small`) on custom legal documents.

### A. Dataset Processing (Lines 25-32)
```python
25:     dataset = load_dataset("ninadn/indian-legal")
26:     
27:     # Filter out None values and very short texts
28:     dataset = dataset.filter(lambda x: x['Text'] is not None and x['Summary'] is not None)
29:     
30:     # Check if 'test' exists, if not split train
31:     if 'test' not in dataset:
32:         dataset = dataset['train'].train_test_split(test_size=0.1)
```
* **Line 25**: Uses Hugging Face's `datasets` library to pull the Indian Legal dataset.
* **Line 28**: Removes corrupted or empty records from the data stream.
* **Lines 31-32**: Performs a train-test split (90% training data, 10% test evaluation subset) if no explicit evaluation splits exist.

---

### B. Preprocessing Tasks (Lines 44-53)
```python
44:     def preprocess_function(examples):
45:         # T5 expects a prefix for tasks
46:         inputs = ["summarize: " + (doc if doc else "") for doc in examples["Text"]]
47:         model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding="max_length")
48: 
49:         # Use text_target for newer transformers versions
50:         labels = tokenizer(text_target=[(s if s else "") for s in examples["Summary"]], max_length=max_target_length, truncation=True, padding="max_length")
51: 
52:         model_inputs["labels"] = labels["input_ids"]
53:         return model_inputs
```
* **Line 46**: Prepends the prefix `"summarize: "` to all texts. T5 is a multi-task text-to-text model, so this prefix directs it to summarize (rather than translate or classify).
* **Line 47**: Tokenizes inputs up to a `max_input_length` (512 tokens), cutting off longer texts (`truncation=True`) and adding padding tokens (`padding="max_length"`) so that tensor sizes match.
* **Line 50**: Tokenizes target summaries into token IDs, enforcing a maximum output limit of 128 tokens.
* **Line 52**: Saves tokenized labels under the `"labels"` key.

---

### C. Metric Computations for Validation (Lines 61-80)
```python
61:     def compute_metrics(eval_pred):
62:         predictions, labels = eval_pred
63:         decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
64:         # Replace -100 in the labels as we can't decode them
65:         labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
66:         decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
```
* **Line 63**: Converts prediction tokens back to strings, ignoring special padding/start/stop formatting tokens.
* **Line 65**: Replaces negative masking indices (`-100` is Hugging Face's default target ignore index) with the default padding token index, enabling safe string decoding.
* **Line 66**: Decodes target reference labels.

```python
69:         # Rouge expects a newline after each sentence
70:         decoded_preds = ["\n".join(nltk.sent_tokenize(pred.strip())) for pred in decoded_preds]
71:         decoded_labels = ["\n".join(nltk.sent_tokenize(label.strip())) for label in decoded_labels]
72: 
73:         result = metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
```
* **Lines 70-71**: Uses NLTK's `sent_tokenize` to isolate sentences and join them with newlines. The ROUGE metric evaluates overlapping matches at the sentence level, so this formatting is required.
* **Line 73**: Evaluates ROUGE-1, ROUGE-2, and ROUGE-L scores using Porter stemming to match word variations.

---

### D. Training Setup (Lines 85-99)
```python
85:     training_args = Seq2SeqTrainingArguments(
86:         output_dir="./results",
87:         eval_strategy="epoch",
88:         learning_rate=3e-4,
89:         per_device_train_batch_size=4,
...
94:         predict_with_generate=True,
95:         fp16=torch.cuda.is_available(),
...
98:         report_to="none"
99:     )
```
* **Line 87**: Evaluates loss and ROUGE metrics at the end of each training epoch.
* **Line 88**: Sets the starting optimization learning rate to `0.0003`.
* **Line 94**: Sets `predict_with_generate=True` to generate sequences (generating summaries instead of just calculating label loss) during evaluation steps.
* **Line 95**: Enables 16-bit float mixed-precision training (`fp16`) if a CUDA GPU is present. This uses half-precision calculations to speed up model runs and reduce GPU memory consumption.

---

### E. Seq2Seq Trainer execution and Save (Lines 103-124)
```python
103:     trainer = Seq2SeqTrainer(
104:         model=model,
105:         args=training_args,
106:         train_dataset=tokenized_dataset["train"],
107:         eval_dataset=tokenized_dataset["test"],
108:         data_collator=data_collator,
109:         processing_class=tokenizer,  
110:         compute_metrics=compute_metrics
111:     )
...
114:     train_result = trainer.train()
```
* **Lines 103-111**: Initialized the PyTorch Seq2Seq trainer, passing datasets, tokenizer, data collator, and evaluation handlers.
* **Line 114**: Starts the backpropagation training run.

---

### F. Performance Metrics Plotting (Lines 153-204)
```python
153:     fig, axes = plt.subplots(2, 2, figsize=(15, 12))
154: 
155:     # Plot 1: Training Loss
156:     axes[0, 0].plot(epochs, train_loss, label='Train Loss', color='#1f77b4', linewidth=2)
...
165:     axes[0, 1].plot(eval_epochs, rouge1, marker='o', label='ROUGE-1', color='#ff7f0e')
...
175:     axes[1, 0].plot(eval_epochs, eval_loss, marker='s', label='Eval Loss', color='#9467bd')
...
195:     df_lens = pd.DataFrame({'Predicted': pred_lens, 'Original': ref_lens})
196:     df_lens.plot(kind='bar', ax=axes[1, 1], color=['#17becf', '#7f7f7f'])
...
203:     plt.savefig('training_metrics.png')
```
* **Line 153**: Configures Matplotlib to render a 2x2 grid of subplots.
* **Line 156**: Plots training loss history over training steps.
* **Line 165**: Renders ROUGE validation scores (ROUGE-1, ROUGE-2, ROUGE-L) to visually check accuracy improvements.
* **Line 175**: Plots validation loss trends over training epochs.
* **Lines 195-196**: Computes predicted summary lengths vs original target summary lengths for 20 sample texts, creating a comparison bar plot using pandas and matplotlib.
* **Line 203**: Saves the generated plots to `training_metrics.png`.
