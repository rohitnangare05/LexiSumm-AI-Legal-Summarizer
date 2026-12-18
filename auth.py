import os
import sqlite3
from functools import wraps
from flask import session, redirect
from werkzeug.security import generate_password_hash, check_password_hash

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'users.db')
_mongo_client = None
_use_mongo = False


def _init_sqlite():
    """Ensure the fallback SQLite users database and table exist."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()


def _check_mongo():
    """Verify if MongoDB is reachable with a short timeout."""
    global _mongo_client, _use_mongo
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=1500)
        client.admin.command('ping')
        _mongo_client = client
        _use_mongo = True
        return True
    except Exception:
        _use_mongo = False
        _mongo_client = None
        return False


# Initialize storage
if not _check_mongo():
    _init_sqlite()


def register_user(fullname, email, password):
    email = email.strip().lower()
    hashed = generate_password_hash(password)

    if _use_mongo or _check_mongo():
        try:
            users_col = _mongo_client['legal_summarizer']['users']
            if users_col.find_one({"email": email}):
                return False
            users_col.insert_one({
                "fullname": fullname,
                "email": email,
                "password": hashed
            })
            return True
        except Exception:
            pass

    # Fallback to SQLite
    _init_sqlite()
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('SELECT email FROM users WHERE email = ?', (email,))
    if cursor.fetchone():
        conn.close()
        return False

    cursor.execute('INSERT INTO users (fullname, email, password) VALUES (?, ?, ?)', (fullname, email, hashed))
    conn.commit()
    conn.close()
    return True


def login_user(email, password):
    email = email.strip().lower()

    if _use_mongo or _check_mongo():
        try:
            users_col = _mongo_client['legal_summarizer']['users']
            user = users_col.find_one({"email": email})
            if user:
                return check_password_hash(user['password'], password)
            return False
        except Exception:
            pass

    # Fallback to SQLite
    _init_sqlite()
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('SELECT password FROM users WHERE email = ?', (email,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return False

    return check_password_hash(row[0], password)


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if 'user' not in session:
            return redirect('/login')
        return f(*args, **kwargs)
    return wrapper
