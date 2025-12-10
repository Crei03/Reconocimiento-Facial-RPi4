import sqlite3
import os
from datetime import datetime

DB_NAME = os.path.join(os.path.dirname(__file__), '../Database/facial_recognition.db')

def get_db_connection():
    """Crea y devuelve una conexión a la base de datos."""
    conn = sqlite3.connect(DB_NAME, check_same_thread=False) # Habilitar para Flask
    conn.row_factory = sqlite3.Row
    return conn

def create_tables():
    """Crea las tablas de la base de datos si no existen."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Modificar tabla de usuarios para incluir número de teléfono
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN phone_number TEXT")
    except sqlite3.OperationalError:
        # La columna ya existe, no hacer nada
        pass

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        reference_photo_url TEXT NOT NULL,
        phone_number TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Crear tabla de fotos de intentos
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS attempt_photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        photo_url TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Crear tabla de intentos de desbloqueo
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS unlock_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        is_successful BOOLEAN NOT NULL,
        photo_id INTEGER,
        FOREIGN KEY (user_id) REFERENCES users (id),
        FOREIGN KEY (photo_id) REFERENCES attempt_photos (id)
    )
    """)
    
    conn.commit()
    conn.close()

def add_user_to_db(username, reference_photo_url, phone_number):
    """Agrega un nuevo usuario a la base de datos."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO users (username, reference_photo_url, phone_number) VALUES (?, ?, ?)", 
                       (username, reference_photo_url, phone_number))
        conn.commit()
        return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None  # El usuario ya existe
    finally:
        conn.close()

def get_user_by_username(username):
    """Obtiene un usuario por su nombre de usuario."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    return user

def add_attempt_photo(photo_url):
    """Agrega una foto de intento a la base de datos."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO attempt_photos (photo_url) VALUES (?)", (photo_url,))
    conn.commit()
    photo_id = cursor.lastrowid
    conn.close()
    return photo_id

def add_unlock_attempt(user_id, is_successful, photo_id):
    """Agrega un intento de desbloqueo a la base de datos."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO unlock_attempts (user_id, is_successful, photo_id) VALUES (?, ?, ?)",
                   (user_id, is_successful, photo_id))
    conn.commit()
    conn.close()

def get_last_successful_unlock():
    """Obtiene el último desbloqueo exitoso."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT u.username, ua.timestamp
        FROM unlock_attempts ua
        JOIN users u ON ua.user_id = u.id
        WHERE ua.is_successful = 1
        ORDER BY ua.timestamp DESC
        LIMIT 1
    """)
    last_unlock = cursor.fetchone()
    conn.close()
    return last_unlock

def get_unlock_attempts(filter_type='all'):
    """Obtiene los intentos de desbloqueo para el gráfico."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = "SELECT timestamp, is_successful FROM unlock_attempts ORDER BY timestamp ASC"
    
    if filter_type == 'successful':
        query = "SELECT timestamp, is_successful FROM unlock_attempts WHERE is_successful = 1 ORDER BY timestamp ASC"
    elif filter_type == 'failed':
        query = "SELECT timestamp, is_successful FROM unlock_attempts WHERE is_successful = 0 ORDER BY timestamp ASC"
        
    cursor.execute(query)
    attempts = cursor.fetchall()
    conn.close()
    
    # Formatear datos para el gráfico
    labels = []
    data = []
    backgroundColor = []
    
    color_map = {1: 'green', 0: 'red'}

    for attempt in attempts:
        # Intenta analizar con y sin milisegundos
        try:
            timestamp_dt = datetime.strptime(attempt['timestamp'], '%Y-%m-%d %H:%M:%S.%f')
        except ValueError:
            timestamp_dt = datetime.strptime(attempt['timestamp'], '%Y-%m-%d %H:%M:%S')

        labels.append(timestamp_dt.strftime('%H:%M'))
        data.append(1) # Altura constante
        backgroundColor.append(color_map[attempt['is_successful']])

    return {
        "labels": labels,
        "datasets": [{
            "label": f'Intentos {filter_type.capitalize()}',
            "data": data,
            "backgroundColor": backgroundColor
        }]
    }

if __name__ == '__main__':
    create_tables()
    print("Base de datos y tablas verificadas/creadas.")