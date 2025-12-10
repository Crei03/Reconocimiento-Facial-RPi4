from flask import Flask, request, jsonify, send_from_directory
import os
from dotenv import load_dotenv
import cv2
from facenet_pytorch import MTCNN
import torch
import numpy as np
#import RPi.GPIO as GPIO
import time
from vosk import Model, KaldiRecognizer
import unicodedata
import sounddevice as sd
from api.database import (
    get_db_connection, create_tables, add_user_to_db,
    get_user_by_username, add_attempt_photo, add_unlock_attempt
)
import random
import string
import requests

# --- Cargar variables de entorno ---
load_dotenv()

# --- Configuraciones ---
ULTRMSG_API_TOKEN = os.getenv("ULTRAMSG_TOKEN")
ULTRMSG_INSTANCE_ID = os.getenv("ULTRAMSG_INSTANCE")
ULTRMSG_API_URL = "https://api.ultramsg.com"

HORA_INICIO_PERMITIDO = "08:00"
HORA_FIN_PERMITIDO = "20:00"

# --- Constantes de la App ---
UPLOAD_FOLDER = 'uploads/'
REFERENCE_PHOTOS_FOLDER = os.path.join(UPLOAD_FOLDER, 'reference_photos')
ATTEMPT_PHOTOS_FOLDER = os.path.join(UPLOAD_FOLDER, 'attempt_photos')
MAX_FAILED_ATTEMPTS = 3
BASE_URL = "http://127.0.0.1:5000"  # Cambiar por la IP de la RPi en producción

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Estado del Sistema ---
failed_attempts_counter = {}
system_locked_users = {}

# --- Inicialización ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
detector = MTCNN(keep_all=True)
# GPIO.setmode(GPIO.BCM)
# GPIO.setup(17, GPIO.OUT)

# ---------------- Funciones de Notificación ----------------
def send_ultramsg_notification(to, body, photo_url=None):
    """Envía una notificación a través de UltraMsg.com."""
    endpoint = f"{ULTRMSG_API_URL}/{ULTRMSG_INSTANCE_ID}/messages/chat"
    params = {
        "token": ULTRMSG_API_TOKEN,
        "to": to,
        "body": body,
        "priority": 1
    }
    headers = {'Content-type': 'application/x-www-form-urlencoded'}
    
    try:
        response = requests.post(endpoint, data=params, headers=headers)
        if response.status_code == 200:
            print(f"Mensaje enviado a {to}: {body}")
            if photo_url:
                send_ultramsg_photo(to, photo_url, body)
            return True
        else:
            print(f"Error al enviar mensaje a {to}: {response.text}")
            return False
    except Exception as e:
        print(f"Excepción al enviar mensaje: {str(e)}")
        return False

def send_ultramsg_photo(to, photo_url, caption=""):
    """Envía una foto a través de UltraMsg.com."""
    endpoint = f"{ULTRMSG_API_URL}/{ULTRMSG_INSTANCE_ID}/messages/image"
    
    params = {
        "token": ULTRMSG_API_TOKEN,
        "to": to,
        "image": photo_url,
        "caption": caption,
    }
    headers = {'Content-type': 'application/x-www-form-urlencoded'}

    try:
        response = requests.post(endpoint, data=params, headers=headers)
        if response.status_code == 200:
            print(f"Foto enviada a {to}")
        else:
            print(f"Error al enviar foto: {response.text}")
    except Exception as e:
        print(f"Excepción al enviar foto: {str(e)}")


# ---------------- Funciones de Comparación Facial ----------------
def orb_sim(img1_path, img2_path):
    """Compara dos imágenes desde sus rutas."""
    try:
        img1 = cv2.imread(img1_path, 0)
        img2 = cv2.imread(img2_path, 0)
        
        orb = cv2.ORB_create()
        kpa, descr_a = orb.detectAndCompute(img1, None)
        kpb, descr_b = orb.detectAndCompute(img2, None)
        comp = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = comp.match(descr_a, descr_b)
        regiones_similares = [i for i in matches if i.distance < 70]
        if len(matches) == 0:
            return 0
        return len(regiones_similares) / len(matches)
    except Exception as e:
        print(f"Error en comparación facial: {e}")
        return 0

# ---------------- Rutas de la API ----------------
@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    """Sirve los archivos subidos para que sean accesibles vía URL."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/register', methods=['POST'])
def register_user():
    data = request.form
    if not all(k in data for k in ['username', 'phone_number']) or 'photo' not in request.files:
        return jsonify({"error": "Datos incompletos"}), 400
    
    username, phone_number, photo = data['username'], data['phone_number'], request.files['photo']
    
    safe_username = "".join(c for c in username if c.isalnum()).lower()
    filename = f"{safe_username}_{int(time.time())}.jpg"
    photo_path = os.path.join(REFERENCE_PHOTOS_FOLDER, filename)
    photo.save(photo_path)
    
    try:
        img = cv2.imread(photo_path)
        if img is None:
            os.remove(photo_path)
            return jsonify({"error": "No se pudo leer la imagen. Verifica el formato o la ruta."}), 400
        
        # Convertir BGR a RGB para facenet-pytorch
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detección de rostros con facenet-pytorch
        boxes, probs = detector.detect(img_rgb)
        
        if boxes is None or len(boxes) == 0:
            os.remove(photo_path)
            return jsonify({"error": "No se detectó ningún rostro en la imagen"}), 400

        # Obtener la caja del primer rostro detectado
        box = boxes[0]
        x1, y1, x2, y2 = [int(v) for v in box]
        
        # Extraer el rostro
        face = img[y1:y2, x1:x2]
        face_resized = cv2.resize(face, (150, 200))
        
        cv2.imwrite(photo_path, face_resized)

    except Exception as e:
        return jsonify({"error": f"Error al procesar la imagen: {str(e)}"}), 500
    
    user_id = add_user_to_db(username, photo_path, phone_number)
    if not user_id:
        os.remove(photo_path)
        return jsonify({"error": "El usuario ya existe"}), 409
        
    return jsonify({"message": f"Usuario {username} registrado.", "user_id": user_id}), 201

@app.route('/unlock', methods=['POST'])
def unlock():
    data = request.form
    if 'username' not in data or 'photo' not in request.files:
        return jsonify({"error": "Faltan datos"}), 400

    username, photo = data['username'], request.files['photo']
    
    if username in system_locked_users:
        return jsonify({"error": "Sistema bloqueado para este usuario."} ), 403

    user = get_user_by_username(username)
    if not user:
        return jsonify({"error": "Usuario no encontrado"}), 404

    # Guardar foto del intento
    attempt_filename = f"attempt_{username.replace(' ', '_')}_{int(time.time())}.jpg"
    attempt_photo_path = os.path.join(ATTEMPT_PHOTOS_FOLDER, attempt_filename)
    photo.save(attempt_photo_path)

    # Procesar la foto de intento igual que en el registro
    try:
        img = cv2.imread(attempt_photo_path)
        if img is None:
            os.remove(attempt_photo_path)
            return jsonify({"error": "No se pudo leer la imagen de intento"}), 400
        
        # Convertir BGR a RGB para facenet-pytorch
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detección de rostros con facenet-pytorch
        boxes, probs = detector.detect(img_rgb)
        
        if boxes is None or len(boxes) == 0:
            os.remove(attempt_photo_path)
            return jsonify({"error": "No se detectó rostro en la foto de intento"}), 400

        # Obtener la caja del primer rostro detectado
        box = boxes[0]
        x1, y1, x2, y2 = [int(v) for v in box]
        
        # Extraer el rostro
        face = img[y1:y2, x1:x2]
        face_resized = cv2.resize(face, (150, 200))
        
        cv2.imwrite(attempt_photo_path, face_resized)

    except Exception as e:
        return jsonify({"error": f"Error al procesar imagen de intento: {str(e)}"}), 500

    photo_id = add_attempt_photo(attempt_photo_path)

    # Comparar rostros
    similitud = orb_sim(user['reference_photo_url'], attempt_photo_path)
    print(f"[DEBUG] Usuario: {username}, Similitud: {similitud:.4f}, Foto ref: {user['reference_photo_url']}, Foto intento: {attempt_photo_path}")
    
    # Lógica de horario
    current_time_str = time.strftime("%H:%M")
    if not (HORA_INICIO_PERMITIDO <= current_time_str <= HORA_FIN_PERMITIDO):
        send_ultramsg_notification(
            user['phone_number'],
            f"⚠️ Alerta: Intento de desbloqueo fuera del horario permitido por el usuario '{username}' a las {current_time_str}. ¿Desea bloquear el sistema remotamente?"
        )

    if similitud > 0.75:
        add_unlock_attempt(user['id'], True, photo_id)
        failed_attempts_counter.pop(username, None)
        # GPIO.output(17, GPIO.HIGH)
        # time.sleep(5)
        # GPIO.output(17, GPIO.LOW)
        return jsonify({"message": "Acceso concedido"}), 200
    else:
        add_unlock_attempt(user['id'], False, photo_id)
        failed_attempts_counter[username] = failed_attempts_counter.get(username, 0) + 1
        
        if failed_attempts_counter[username] >= MAX_FAILED_ATTEMPTS:
            pin = ''.join(random.choices(string.digits, k=6))
            system_locked_users[username] = pin
            
            last_attempt_time = time.strftime('%Y-%m-%d %H:%M:%S')
            message = (
                f"🚨 ¡Alerta de Seguridad! 🚨\n\n"
                f"Se han detectado 3 intentos fallidos de desbloqueo para el usuario '{username}'.\n"
                f"Último intento: {last_attempt_time}.\n\n"
                f"El sistema ha sido bloqueado. Para desbloquear, use el siguiente PIN: *{pin}*\n\n"
                f"No comparta este código con nadie."
            )
            
            photo_url = f"{BASE_URL}/uploads/attempt_photos/{attempt_filename}"
            send_ultramsg_notification(user['phone_number'], message, photo_url)
            
            return jsonify({"error": "Máximos intentos alcanzados. Sistema bloqueado."} ), 403
        
        attempts_left = MAX_FAILED_ATTEMPTS - failed_attempts_counter[username]
        return jsonify({"error": "Acceso denegado", "intentos restantes": attempts_left}), 401

@app.route('/verify-pin', methods=['POST'])
def verify_pin():
    data = request.json
    if 'username' not in data or 'pin' not in data:
        return jsonify({"error": "Se requiere 'username' y 'pin'"}), 400

    username = data['username']
    pin = data['pin']

    if system_locked_users.get(username) == pin:
        system_locked_users.pop(username, None)
        failed_attempts_counter.pop(username, None)
        
        # GPIO.output(17, GPIO.HIGH)
        # time.sleep(5)
        # GPIO.output(17, GPIO.LOW)
        
        return jsonify({"message": "Sistema desbloqueado con éxito."} ), 200
    else:
        return jsonify({"error": "PIN incorrecto"}), 401

if __name__ == '__main__':
    create_tables()
    os.makedirs(REFERENCE_PHOTOS_FOLDER, exist_ok=True)
    os.makedirs(ATTEMPT_PHOTOS_FOLDER, exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)