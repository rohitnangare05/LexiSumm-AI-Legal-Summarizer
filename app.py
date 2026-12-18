from flask import Flask, render_template, request, redirect, session, send_from_directory
from werkzeug.utils import secure_filename
import os
import json
from auth import register_user, login_user, login_required
from summarizer import (
    summarize_text,
    extract_text,
    _load_models,
    validate_summary_quality,
    generate_dual_summaries
)
from datetime import timedelta

UPLOAD_FOLDER = 'uploads'
SUMMARY_FOLDER = 'summaries'

app = Flask(__name__)
app.secret_key = "SECRET_KEY_CHANGE_THIS"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SUMMARY_FOLDER'] = SUMMARY_FOLDER
app.permanent_session_lifetime = timedelta(days=7)

# Create necessary directories
for folder in [UPLOAD_FOLDER, SUMMARY_FOLDER]:
    if not os.path.exists(folder):
        os.mkdir(folder)

# Pre-load PyTorch models eagerly at app startup
_load_models()

@app.route('/')
def home():
    return redirect('/login')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email'].lower()
        password = request.form['password']

        if login_user(email, password):
            session['user'] = email
            return redirect('/dashboard')
        else:
            return render_template("login.html", error="Invalid login credentials.")

    return render_template("login.html")


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        fullname = request.form['fullname']
        email = request.form['email'].lower()
        password = request.form['password']

        success = register_user(fullname, email, password)

        if not success:
            return render_template('register.html', error="Email already exists.")

        return redirect('/login')

    return render_template("register.html")


@app.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    return render_template("dashboard.html")


@app.route('/summarize', methods=['POST'])
@login_required
def summarize():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']
    length = request.form['length']
    method = request.form.get('method', 'abstractive')
    algorithm = request.form.get('algorithm', 'lsa')

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    text = extract_text(file_path)

    # High-speed single-pass dual summary and validation generation
    abstractive_summary, extractive_summary, validation = generate_dual_summaries(
        text=text,
        length=length,
        algorithm=algorithm
    )

    # Create a summary info dictionary
    summary_info = {
        'filename': filename,
        'length': length,
        'method': method,
        'algorithm': algorithm,
        'abstractive_summary': abstractive_summary,
        'extractive_summary': extractive_summary,
        'original_text': text,
        'validation': validation,
        'timestamp': os.path.getctime(file_path)
    }
    
    # Save summary to JSON file
    summary_filename = f"{os.path.splitext(filename)[0]}_summary.json"
    summary_path = os.path.join(app.config['SUMMARY_FOLDER'], summary_filename)
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_info, f, ensure_ascii=False, indent=2)

    return render_template("result.html",
                           abstractive_summary=abstractive_summary,
                           extractive_summary=extractive_summary,
                           original_text=text,
                           filename=filename,
                           method=method,
                           algorithm=algorithm,
                           length=length,
                           validation=validation)


@app.route('/load_previous')
@login_required
def load_previous():
    # Get all summary files
    summary_files = []
    for file in os.listdir(app.config['SUMMARY_FOLDER']):
        if file.endswith('.json'):
            summary_files.append(file)
    
    if summary_files:
        # Load the most recent summary
        latest_file = max(summary_files, 
                         key=lambda x: os.path.getctime(os.path.join(app.config['SUMMARY_FOLDER'], x)))
        
        with open(os.path.join(app.config['SUMMARY_FOLDER'], latest_file), 'r', encoding='utf-8') as f:
            summary_data = json.load(f)
        
        validation = summary_data.get('validation')
        if not validation and (summary_data.get('abstractive_summary') or summary_data.get('extractive_summary')):
            validation = validate_summary_quality(
                summary=summary_data.get('abstractive_summary') if summary_data.get('method', 'abstractive') == 'abstractive' else summary_data.get('extractive_summary', ''),
                source_text=summary_data.get('original_text', ''),
                extractive_summary=summary_data.get('extractive_summary'),
                abstractive_summary=summary_data.get('abstractive_summary')
            )
        
        return render_template("result.html",
                               abstractive_summary=summary_data['abstractive_summary'],
                               extractive_summary=summary_data['extractive_summary'],
                               original_text=summary_data.get('original_text', 'Original text not found.'),
                               filename=summary_data['filename'],
                               method=summary_data.get('method', 'abstractive'),
                               algorithm=summary_data.get('algorithm', 'lsa'),
                               length=summary_data.get('length', 'medium'),
                               validation=validation)
    else:
        return "No previous summary found."


@app.route('/summaries_list')
@login_required
def summaries_list():
    # List all saved summaries
    summaries = []
    for file in os.listdir(app.config['SUMMARY_FOLDER']):
        if file.endswith('.json'):
            file_path = os.path.join(app.config['SUMMARY_FOLDER'], file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                data['file_id'] = os.path.splitext(file)[0]
                summaries.append(data)
    
    # Sort by timestamp (newest first)
    summaries.sort(key=lambda x: x['timestamp'], reverse=True)
    
    return render_template("summaries_list.html", summaries=summaries)


@app.route('/summary/<summary_id>')
@login_required
def get_summary(summary_id):
    summary_file = f"{summary_id}_summary.json"
    summary_path = os.path.join(app.config['SUMMARY_FOLDER'], summary_file)
    
    if os.path.exists(summary_path):
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary_data = json.load(f)
        
        validation = summary_data.get('validation')
        if not validation and (summary_data.get('abstractive_summary') or summary_data.get('extractive_summary')):
            validation = validate_summary_quality(
                summary=summary_data.get('abstractive_summary') if summary_data.get('method', 'abstractive') == 'abstractive' else summary_data.get('extractive_summary', ''),
                source_text=summary_data.get('original_text', ''),
                extractive_summary=summary_data.get('extractive_summary'),
                abstractive_summary=summary_data.get('abstractive_summary')
            )
        
        return render_template("result.html",
                               abstractive_summary=summary_data['abstractive_summary'],
                               extractive_summary=summary_data['extractive_summary'],
                               original_text=summary_data.get('original_text', 'Original text not found.'),
                               filename=summary_data['filename'],
                               method=summary_data.get('method', 'abstractive'),
                               algorithm=summary_data.get('algorithm', 'lsa'),
                               length=summary_data.get('length', 'medium'),
                               validation=validation)
    else:
        return "Summary not found."


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')


import socket


def get_local_ip():
    """Retrieve the primary local IPv4 address of this machine."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == '__main__':
    local_ip = get_local_ip()
    port = 5000
    print("\n" + "=" * 70)
    print("                 LEXISUMM AI - WEB APPLICATION")
    print("=" * 70)
    print(f"  * Local Access (This PC):         http://localhost:{port}/")
    print(f"  * Network Access (Other PCs/LAN): http://{local_ip}:{port}/")
    print("=" * 70 + "\n")
    app.run(host='0.0.0.0', port=port, debug=True, use_reloader=False)