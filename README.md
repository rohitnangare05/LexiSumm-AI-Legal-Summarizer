# ⚖️ LEXISUMM AI – Indian Legal Text Summarizer

### AI-Powered Legal Document Summarization Using Extractive and Abstractive NLP

## 📌 Project Overview

LEXISUMM AI is an AI-powered web application designed to simplify lengthy and complex Indian legal documents using Natural Language Processing (NLP) and Machine Learning.

Indian court judgments and legal documents often contain hundreds of pages, making them difficult and time-consuming to understand. This project aims to generate concise and meaningful summaries while preserving important legal information, arguments, facts, reasoning, and conclusions.

The application provides extractive and abstractive summarization approaches to help users understand lengthy legal documents more efficiently.

## 🎯 Objectives

- To simplify lengthy Indian legal judgments.
- To reduce the time required to understand legal documents.
- To identify important sentences and legal information.
- To generate concise summaries using NLP techniques.
- To provide a user-friendly web interface for legal document summarization.

## ✨ Key Features

- **Legal Document Processing:** Process legal documents in PDF format.
- **Extractive Summarization:** Extract important sentences directly from the original document.
- **Abstractive Summarization:** Generate concise summaries in natural language.
- **User Authentication:** Registration and login functionality.
- **Web Dashboard:** Interactive interface for document summarization.
- **Summary Generation:** Generate and display summarized legal content.
- **Model Evaluation:** Includes model accuracy results and performance-related visualizations.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| NLP | Legal text processing |
| Machine Learning | Intelligent summarization |
| Transformers | Language model processing |
| HTML | Web page structure |
| CSS | User interface styling |
| JavaScript | Frontend interactions |
| JSON | Data storage and results |
| Git & GitHub | Version control |

## 🏗️ Project Structure

```text
LexiSumm-AI-Legal-Summarizer/
│
├── app.py
├── auth.py
├── model.py
├── summarizer.py
├── legal_preprocessor.py
├── legal_structure.py
├── summary_validator.py
├── test_pipeline.py
│
├── requirements.txt
├── model_accuracy_results.json
├── project_documentation.md
├── code_documentation.md
├── .gitignore
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── model_accuracy_comparison.png
│
└── templates/
    ├── dashboard.html
    ├── login.html
    ├── register.html
    └── result.html
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/rohitnangare05/LexiSumm-AI-Legal-Summarizer.git
```

### Step 2: Open Project Folder

```bash
cd LexiSumm-AI-Legal-Summarizer
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure Model Files

The trained model files are not included in this repository.

Obtain the required model weights and tokenizer files separately and place them in the locations expected by the application.

### Step 7: Run the Application

```bash
python app.py
```

### Step 8: Open in Browser

```text
http://localhost:5000/
```

Register an account or log in to access the summarization dashboard.

## 🔄 Working Process

1. User opens the LEXISUMM AI web application.
2. User registers or logs into the system.
3. User uploads a legal document.
4. The document is processed and its text is extracted.
5. The extracted text is passed to the summarization pipeline.
6. The system generates an extractive or abstractive summary.
7. The generated summary is displayed on the dashboard.

## 📊 Model Evaluation

The project includes model evaluation results and performance visualization files.

The evaluation results can be found in:

```text
model_accuracy_results.json
static/model_accuracy_comparison.png
```

## 🚀 Future Scope

- Support for more Indian regional languages.
- Improved summarization of very lengthy legal judgments.
- Integration of advanced legal-domain language models.
- Improved accuracy and contextual understanding.
- Downloadable summaries in PDF and Word formats.
- Better legal document classification.

## 🎓 Applications

- Legal research and analysis.
- Understanding lengthy court judgments.
- Law student academic assistance.
- Legal document review.
- Simplifying complex legal information.

## ⚠️ Disclaimer

LEXISUMM AI is an academic and research project intended to assist with understanding legal documents. Generated summaries are not substitutes for original judgments or professional legal advice. Users should verify important legal information against the original documents.

## 👨‍💻 Developer

**Rohit Nangare**

Computer Science and Engineering

GitHub: https://github.com/rohitnangare05

## ⭐ Support

If you find this project useful, consider giving the repository a star ⭐ on GitHub.

---

**LEXISUMM AI – Making Indian Legal Documents Easier to Understand.**