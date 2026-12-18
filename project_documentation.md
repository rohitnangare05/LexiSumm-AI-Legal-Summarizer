# Project Documentation: AI-Powered Legal Text Summarizer

Welcome! This document provides a clear, descriptive, and comprehensive breakdown of the **LexiSumm AI** (Legal Text Summarizer) project. It is structured to help you present the project to a client or stakeholder, explaining **what** each component does, **why** it is used, **how** it works, and **how to run the system**.

---

## 1. Project Overview & Architecture
LexiSumm AI is a modern web application designed for legal professionals (law firms, in-house counsel, compliance teams) to automatically summarize complex legal documents such as court cases, contracts, and briefs. 

Legal documents are notorious for being long, dense, and written in specialized language. This tool leverages **Artificial Intelligence (AI)** and **Natural Language Processing (NLP)** to compress these documents into readable, actionable summaries.

### Architecture Flow
```mermaid
graph TD
    User([User Client]) -->|1. Upload File & Choose Settings| FlaskApp[Flask Web App - app.py]
    FlaskApp -->|2. Save File| Uploads[uploads/ Folder]
    FlaskApp -->|3. Extract & Clean Text| SummarizerEngine[summarizer.py]
    Uploads -->|Read PDF/DOCX| SummarizerEngine
    
    subgraph Summarization Engines
        SummarizerEngine -->|4a. Extractive Algorithms| SumyLib[Sumy Library LSA/LexRank/Luhn]
        SummarizerEngine -->|4b. Abstractive Deep Learning| TransformersBART[Hugging Face BART Model]
    end
    
    SumyLib -->|Key Sentences| FlaskApp
    TransformersBART -->|AI-Generated Paraphrase| FlaskApp
    
    FlaskApp -->|5. Save Results| SummariesDB[summaries/ Folder - JSON files]
    FlaskApp -->|6. Render Results| ResultUI[Results Web Page - Tabbed Comparison]
    
    subgraph User & Session Security
        FlaskApp <-->|Query/Register| Mongo[(MongoDB Database)]
        auth[auth.py] <--> Mongo
    end
```

---

## 2. Technical Stack: Libraries, Models, and Datasets

### A. Key Libraries Used (And Why They Matter)
The project's dependencies are defined in [requirements.txt](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/requirements.txt):

1. **Flask (`flask`)**
   - *Why*: It is a lightweight Python web framework used to build the user interface and handle client requests (handling routes, rendering pages, managing user sessions, and processing file uploads).
2. **PyMongo (`pymongo`)**
   - *Why*: The official Python driver for MongoDB. It allows the Python application to talk to a local MongoDB database to register, authenticate, and manage users.
3. **Werkzeug (`werkzeug`)**
   - *Why*: Handles utility operations behind Flask. Used for hashing passwords securely (so user passwords aren't stored in plain text) and sanitizing uploaded filenames to prevent security vulnerabilities.
4. **Transformers (`transformers`)**
   - *Why*: Provided by Hugging Face, this is the industry-standard library for loading and using state-of-the-art Deep Learning models. It loads the pretrained **BART** model for abstractive summarization.
5. **PyTorch (`torch`)**
   - *Why*: The underlying math/Deep Learning engine that runs the neural network model. It acts as the backbone for Hugging Face Transformers.
6. **docx2txt (`docx2txt`) & PyPDF2 (`PyPDF2`)**
   - *Why*: Document parsers. They extract raw text from Microsoft Word (`.docx`) and PDF (`.pdf`) files uploaded by the user, converting them into clean text strings the NLP models can understand.
7. **Sumy (`sumy`)**
   - *Why*: An NLP library for *extractive* summarization. It parses sentences and selects the most relevant ones based on mathematical algorithms.
8. **Datasets (`datasets`) & Evaluate (`evaluate`)**
   - *Why*: Used in the model training script ([model.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/model.py)). `datasets` downloads benchmark datasets from Hugging Face Hub, and `evaluate` calculates standard summarization accuracy (specifically **ROUGE** scores).
9. **Matplotlib & Seaborn (`matplotlib`, `seaborn`)**
   - *Why*: Data visualization libraries. They generate training performance plots (learning curves) and save them as `training_metrics.png`.

---

### B. Artificial Intelligence Models Used
The system employs **two distinct methods** of summarization, giving the user the best of both worlds:

| Summarization Type | Model/Algorithm | Description | Client Value / Best For |
| :--- | :--- | :--- | :--- |
| **Abstractive Summarization** *(AI-Generated)* | **BART (`facebook/bart-large-cnn`)** | A deep learning transformer model. It reads the text, understands the context, and generates **new sentences** in its own words. | **Best for quick overviews.** Reads like a human-written executive summary. High coherence and flow. |
| **Extractive Summarization** *(Key Sentences)* | **LSA, LexRank, Luhn** | Mathematical algorithms that analyze word frequencies, sentence graph relationships, and semantic structures to select and copy the **most critical original sentences**. | **Best for strict legal accuracy.** Zero risk of "hallucination" (making up facts) since it uses the exact, original phrasing. |

#### Detailed Extractive Algorithms Available:
1. **LSA (Latent Semantic Analysis)**: Uses singular value decomposition (SVD) math to extract hidden topics in the text and select sentences representing those topics.
2. **LexRank**: A graph-based algorithm (similar to Google PageRank). It treats sentences as nodes in a network and ranks them based on how similar they are to other sentences.
3. **Luhn**: An early heuristic algorithm that ranks sentences based on the clustering of high-frequency "significant" words.

---

### C. Datasets Used (For Training)
- **`ninadn/indian-legal`** (Hugging Face Dataset)
  - *Context*: Used in [model.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/model.py) to train/fine-tune a custom `t5-small` model.
  - *Details*: It contains transcripts of Indian court case judgments mapped alongside high-quality human-written summaries. Training on this specific dataset helps the model learn specialized legal terminology, citation structures, and legal argument logic.

---

## 3. Project Directory Structure
Here is a map of the project files and folders:

```text
legal_text_summarizer/
│
├── app.py                      # Core Flask web server (routes, endpoints, application logic)
├── auth.py                     # User authentication functions & database wrappers (MongoDB)
├── summarizer.py               # Document text parsers, cleaners, and AI summarization models
├── model.py                    # Standalone model training & fine-tuning pipeline script
├── requirements.txt            # List of Python dependencies to install
│
├── static/                     # Web design assets (frontend)
│   ├── css/
│   │   └── style.css           # Custom styling overrides
│   ├── js/                     # Optional frontend scripts
│   └── images/                 # Logo and brand images
│
├── templates/                  # HTML templates rendered by Flask
│   ├── login.html              # Secure user authentication UI
│   ├── register.html           # User signup form UI
│   ├── dashboard.html          # File upload & summarization control console
│   └── result.html             # Multi-tab summary dashboard (Abstractive, Extractive, Compare)
│
├── uploads/                    # Folder created automatically to store uploaded PDF/Word documents
├── summaries/                  # Folder storing generated summaries & metadata in JSON format
│
└── legal_summarizer_model/     # (Generated upon running model.py) Custom fine-tuned AI model files
```

---

## 4. File-by-File Explanation (Why & How They Work)

### 1. [app.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/app.py)
* **What it is**: The main entrance to the web application.
* **Why we use it**: It binds the HTML frontend to the Python backend logic.
* **How it works**:
  - Initializes the Flask application.
  - Sets up directories (`uploads/` and `summaries/`) if they don't exist.
  - Defines URL paths (e.g., `/login`, `/dashboard`, `/summarize`).
  - Calls `auth.py` when users submit credentials.
  - Calls `summarizer.py` when a file is uploaded, generates both summaries, saves them as a `.json` record in the `summaries/` directory, and serves `result.html` to display the output.
  - Allows loading historical summaries so users do not lose their work.

### 2. [auth.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/auth.py)
* **What it is**: The database and security manager.
* **Why we use it**: Ensures only authorized users can access sensitive legal materials.
* **How it works**:
  - Establishes connection to the local MongoDB database (`legal_summarizer`).
  - `register_user(...)`: Checks if an email is already taken. If not, hashes the password and saves user credentials.
  - `login_user(...)`: Checks if a user exists and verifies their password using cryptographic checks.
  - `@login_required` (decorator): Protects web routes. If a user tries to access `/dashboard` without being logged in, it redirects them to `/login`.

### 3. [summarizer.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/summarizer.py)
* **What it is**: The core NLP engine.
* **Why we use it**: It performs the heavy lifting of reading files and summarizing them.
* **How it works**:
  - **Lazy Loading**: PyTorch models are heavy. Instead of slowing down app boot times, `_load_models()` loads the BART neural network model ONLY when the first abstractive summary is requested.
  - **Format Extraction (`extract_text`)**: Handles file formats dynamically. Word files are processed by `docx2txt`, PDFs by `PdfReader`, and text files read directly.
  - **Cleaning (`clean_text`)**: Trims extra spaces, newlines, and bullet points to ensure the AI doesn't get confused by PDF column wraps or line breaks.
  - **Smart Chunking (`chunk_text`)**: Large transformer models (like BART) have a hard limit on input size (typically 1024 tokens). If a legal file is 50 pages long, it will crash the model. `chunk_text` safely splits the document into smaller batches (~900 tokens each). The model summarizes each chunk, and then does a "final pass" summary over the combined results.
  - **Extractive & Abstractive execution**: Houses the core logic calls for the LSA/Luhn/LexRank algorithms and the Hugging Face BART pipelines.

### 4. [model.py](file:///d:/Projects/ECS_Software/legal_text_summerizer%20%282%29/legal_text_summerizer/model.py)
* **What it is**: The Machine Learning Training and Fine-Tuning pipeline.
* **Why we use it**: It is a standalone script that shows how to customize a generic transformer model specifically on legal texts (`ninadn/indian-legal` dataset).
* **How it works**:
  - Pulls the dataset from Hugging Face Hub.
  - Preprocesses the text, appending the prompt `"summarize: "` (which T5 needs).
  - Tokenizes the inputs and targets.
  - Sets up training parameters (batch size, epochs, learning rate, FP16 half-precision for GPU optimization).
  - Fine-tunes a `t5-small` model using Hugging Face's `Seq2SeqTrainer`.
  - Runs evaluations, outputs ROUGE scores, and saves training statistics.
  - Generates charts showing loss and ROUGE trends, saving them to `training_metrics.png`.

---

## 5. How to Setup and Run the Project (Step-by-Step)

Follow these steps to run the application locally on your machine.

### Prerequisites
1. **Python**: Python 3.8 to 3.10 is recommended.
2. **MongoDB**: Install MongoDB Community Server and ensure it is running on standard port `27017`.

---

### Step 1: Install Dependencies
Open your command terminal inside the project directory and install the necessary libraries:
```bash
pip install -r requirements.txt
```

---

### Step 2: Set Up MongoDB Database
1. Launch MongoDB on your local computer. 
   - *On Windows*: Open Command Prompt or Services and start `mongod`.
2. The database (`legal_summarizer`) and user collections will be automatically created the first time you register a user via the web interface.

---

### Step 3: Start the Web Application
Run the Flask server:
```bash
python app.py
```
**Expected Output:**
```text
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000/ (Press CTRL+C to quit)
```

---

### Step 4: Access and Use the Application
1. Open your web browser and navigate to: `http://127.0.0.1:5000/`.
2. Click **Create an Account** if you don't have one, register with your name, email, and password.
3. Log in with your email and password.
4. On the **Dashboard**:
   - Choose a PDF or DOCX file (you can use `The Legal Rule of Freedom of Speech.docx` included in the root folder).
   - Select your desired summary length (Short, Medium, Long).
   - Click **Generate Summary**.
5. The model will parse and summarize the text. You will be redirected to the **Result** page:
   - Click the tabs to switch between the **Abstractive Summary**, **Extractive Summary**, **Side-by-side Comparison**, and the **Original Text**.
   - Click **Download Abstractive** or **Download Extractive** to save the summaries to your computer as text files.
   - Click **Print View** to print out a clean copy of the report.

---

### Step 5: (Optional) Run Custom Model Fine-Tuning
If you want to fine-tune the `t5-small` model on the Indian Legal dataset and check training performance:
```bash
python model.py
```
This script will download the dataset, execute training, create a new local folder (`legal_summarizer_model/`) with your fine-tuned model, and output the performance plots to `training_metrics.png`.

---

## 6. Key Benefits to Highlight for the Client

1. **Hybrid Approach (Extractive + Abstractive)**: Offers the user a choice between a flowing, natural overview (Abstractive) and verified verbatim key sentences (Extractive).
2. **Handle Large Documents Safely**: Features chunking logic, meaning the tool won't crash when processing standard 50-page legal contracts.
3. **Session History and Persistence**: Summaries are saved as JSON files, enabling users to check past files and history easily without re-running models and wasting computing power.
4. **Data Privacy**: Running models locally (using Hugging Face BART) means sensitive client documents don't need to be sent to external APIs (like OpenAI), protecting confidential legal data.
5. **Modern, Responsive Frontend**: Styled with a clean, distraction-free monochrome design tailored for law firms, with instant tab switching, easy text downloads, and print formatting.
