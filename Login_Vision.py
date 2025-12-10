#--------------------------------------Importamos librerias--------------------------------------------

from tkinter import *
import os
import unicodedata
import cv2
from matplotlib import pyplot
from mtcnn import MTCNN
import numpy as np
import time
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import unicodedata
import requests
from tkinter import messagebox

THEME_COLOR = "#2C3E50"  # Dark blue-gray
ACCENT_COLOR = "#3498DB"  # Light blue
TEXT_COLOR = "#ECF0F1"   # Light gray
BUTTON_COLOR = "#2980B9"  # Slightly darker blue
SUCCESS_COLOR = "#27AE60"  # Green
ERROR_COLOR = "#E74C3C"   # Red
FONT_MAIN = ("Helvetica", 12)
BUTTON_FONT = ("Helvetica", 11)

API_URL = "http://127.0.0.1:5000" # URL de la API de la Raspberry Pi

# -------------------------- Funciones de UI --------------------------

def show_message(parent, text, type="success"):
    """Función para mostrar mensajes estilizados"""
    color = SUCCESS_COLOR if type == "success" else ERROR_COLOR
    messagebox.showinfo("Mensaje", text) if type == "success" else messagebox.showerror("Error", text)

def custom_button(parent, text, command, width=20):
    btn = Button(parent, text=text, command=command, width=width,
                bg=BUTTON_COLOR, fg=TEXT_COLOR, font=BUTTON_FONT,
                relief='flat', activebackground=ACCENT_COLOR, activeforeground=TEXT_COLOR)
    btn.bind('<Enter>', lambda e: btn.config(background=ACCENT_COLOR))
    btn.bind('<Leave>', lambda e: btn.config(background=BUTTON_COLOR))
    return btn

def small_exit_button(parent, command):
    btn = Button(parent, text="Regresar", command=command, 
                bg=ERROR_COLOR, fg=TEXT_COLOR, font=("Helvetica", 9),
                width=8, height=1, relief='flat')
    btn.bind('<Enter>', lambda e: btn.config(background='#c0392b'))
    btn.bind('<Leave>', lambda e: btn.config(background=ERROR_COLOR))
    return btn

# --------------------------- Funcion para el registro facial --------------------------------------

def registro_facial():
    """Captura el rostro y lo envía a la API para el registro."""
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        cv2.imshow('Registro Facial', frame)
        if cv2.waitKey(1) == 27: # Presionar ESC
            # Convertir el frame a un formato que `requests` pueda enviar
            _, img_encoded = cv2.imencode('.jpg', frame)
            
            # Preparar los datos para la API
            files = {'photo': ('capture.jpg', img_encoded.tobytes(), 'image/jpeg')}
            payload = {
                'username': usuario.get(),
                'phone_number': telefono.get() # Nuevo campo de teléfono
            }
            
            try:
                response = requests.post(f"{API_URL}/register", files=files, data=payload)
                
                if response.status_code == 201:
                    show_message(pantalla1, "✓ Registro completado con éxito")
                    pantalla1.after(2000, lambda: [pantalla.deiconify(), pantalla1.destroy()])
                else:
                    error_msg = response.json().get('error', 'Error desconocido')
                    show_message(pantalla1, f"❌ Error: {error_msg}", "error")

            except requests.exceptions.RequestException as e:
                show_message(pantalla1, f"❌ Error de conexión con la API: {e}", "error")

            break
            
    cap.release()
    cv2.destroyAllWindows()


# ------------------------ Función para la pantalla de registro --------------------------------
def registro():
    global usuario, telefono, pantalla1, usuario_entrada
    
    pantalla.withdraw()
    
    usuario = StringVar()
    telefono = StringVar() # Variable para el número de teléfono
    
    pantalla1 = Toplevel(pantalla)
    pantalla1.title("Registro")
    pantalla1.geometry("400x500") # Aumentar altura para el nuevo campo
    pantalla1.configure(bg=THEME_COLOR)

    def on_closing():
        pantalla.deiconify()
        pantalla1.destroy()
    
    pantalla1.protocol("WM_DELETE_WINDOW", on_closing)
    
    Label(pantalla1, text="Registro de Nuevo Usuario", bg=THEME_COLOR, fg=TEXT_COLOR, font=("Helvetica", 14, "bold")).pack(pady=15)
    
    # Campo Nombre de Usuario
    Label(pantalla1, text="Nombre de Usuario", bg=THEME_COLOR, fg=TEXT_COLOR, font=FONT_MAIN).pack(pady=5)
    usuario_entrada = Entry(pantalla1, textvariable=usuario, font=FONT_MAIN, width=30)
    usuario_entrada.pack(pady=5)
    
    # Campo Número de Teléfono
    Label(pantalla1, text="Número de Teléfono (con código de país)", bg=THEME_COLOR, fg=TEXT_COLOR, font=FONT_MAIN).pack(pady=5)
    telefono_entrada = Entry(pantalla1, textvariable=telefono, font=FONT_MAIN, width=30)
    telefono_entrada.pack(pady=5)
    
    custom_button(pantalla1, "Iniciar Captura Facial", registro_facial).pack(pady=20)
    small_exit_button(pantalla1, on_closing).pack(pady=10)


# -------------------------- Función para el Login Facial -----------------------------------------
def login_facial():
    """Captura el rostro y lo envía a la API para verificación."""
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        # ... (código para mostrar el marco de la cámara)
        cv2.imshow('Login Facial', frame)

        if cv2.waitKey(1) == 27: # Presionar ESC
            _, img_encoded = cv2.imencode('.jpg', frame)
            files = {'photo': ('login_attempt.jpg', img_encoded.tobytes(), 'image/jpeg')}
            payload = {'username': verificacion_usuario.get()}

            try:
                response = requests.post(f"{API_URL}/unlock", files=files, data=payload)
                
                if response.status_code == 200:
                    show_message(pantalla2, "✓ Acceso Concedido", "success")
                    pantalla2.after(2000, lambda: [pantalla.deiconify(), pantalla2.destroy()])
                
                elif response.status_code == 403: # Sistema bloqueado
                    show_message(pantalla2, "❌ Sistema bloqueado. Ingrese PIN.", "error")
                    # Aquí llamarías a una nueva ventana para pedir el PIN
                    ask_for_pin(verificacion_usuario.get())

                else: # Acceso denegado u otro error
                    error_data = response.json()
                    msg = error_data.get('error', 'Error desconocido')
                    if 'intentos restantes' in error_data:
                        msg += f". Quedan {error_data['intentos restantes']} intentos."
                    show_message(pantalla2, f"❌ {msg}", "error")

            except requests.exceptions.RequestException as e:
                show_message(pantalla2, f"❌ Error de conexión: {e}", "error")
            
            break

    cap.release()
    cv2.destroyAllWindows()


# -------------------------- Ventana para pedir el PIN ----------------------------------------------
def ask_for_pin(username):
    """Crea una ventana para que el usuario ingrese el PIN de desbloqueo."""
    pantalla_pin = Toplevel(pantalla2)
    pantalla_pin.title("Sistema Bloqueado")
    pantalla_pin.geometry("350x250")
    pantalla_pin.configure(bg=THEME_COLOR)

    pin_var = StringVar()

    Label(pantalla_pin, text="Ingrese el PIN recibido", bg=THEME_COLOR, fg=TEXT_COLOR, font=("Helvetica", 14)).pack(pady=15)
    Entry(pantalla_pin, textvariable=pin_var, font=FONT_MAIN, width=20, show="*").pack(pady=10)

    def verify():
        # Llama a la API para verificar el PIN
        try:
            payload = {'username': username, 'pin': pin_var.get()}
            response = requests.post(f"{API_URL}/verify-pin", json=payload)
            
            if response.status_code == 200:
                show_message(pantalla_pin, "✓ Sistema Desbloqueado", "success")
                pantalla_pin.after(2000, lambda: [pantalla_pin.destroy(), pantalla2.destroy(), pantalla.deiconify()])
            else:
                show_message(pantalla_pin, "❌ PIN Incorrecto", "error")
        except requests.exceptions.RequestException:
            show_message(pantalla_pin, "❌ Error de conexión", "error")

    custom_button(pantalla_pin, "Verificar PIN", verify).pack(pady=10)


# ------------------------ Función para la pantalla de Login -------------------------------------------------
def login():
    global pantalla2, verificacion_usuario, usuario_entrada2
    
    pantalla.withdraw()
    
    verificacion_usuario = StringVar()
    
    pantalla2 = Toplevel(pantalla)
    pantalla2.title("Login")
    pantalla2.geometry("400x400")
    pantalla2.configure(bg=THEME_COLOR)
    
    def on_closing_login():
        pantalla.deiconify()
        pantalla2.destroy()
    
    pantalla2.protocol("WM_DELETE_WINDOW", on_closing_login)
    
    exit_frame = Frame(pantalla2, bg=THEME_COLOR)
    exit_frame.pack(anchor='ne', padx=10, pady=5)
    
    small_exit_button(exit_frame, on_closing_login).pack()
    
    Label(pantalla2, text="Inicio de Sesión", bg=THEME_COLOR, fg=TEXT_COLOR, 
          font=("Helvetica", 14, "bold")).pack(pady=20)
        
    Label(pantalla2, text="Nombre de Usuario", bg=THEME_COLOR, fg=TEXT_COLOR, 
          font=FONT_MAIN).pack(pady=5)
    
    usuario_entrada2 = Entry(pantalla2, textvariable=verificacion_usuario, 
                           font=FONT_MAIN, bg=TEXT_COLOR, fg=THEME_COLOR, width=30)
    usuario_entrada2.pack(pady=10)
    
    custom_button(pantalla2, "Iniciar Reconocimiento", 
                 login_facial).pack(pady=10)

# ------------------------- Pantalla Principal ------------------------------------------------
def pantalla_principal():
    global pantalla
    pantalla = Tk()
    pantalla.geometry("400x500")
    pantalla.title("Sistema de Login Facial")
    pantalla.configure(bg=THEME_COLOR)
    
    Label(text="👤📷", bg=THEME_COLOR, fg=TEXT_COLOR, 
          font=("Helvetica", 50)).pack(pady=10)
    
    Label(text="Sistema para Desbloquear Cerradura\ncon Reconocimiento Facial", 
          bg=THEME_COLOR, fg=TEXT_COLOR, 
          font=("Helvetica", 16, "bold")).pack(pady=30)
    
    custom_button(pantalla, "Iniciar Sesión", login, width=25).pack(pady=15)
    custom_button(pantalla, "Crear Nuevo Perfil Facial", registro, width=25).pack(pady=15)
    custom_button(pantalla, "Cerrar Sistema", pantalla.destroy, width=25).pack(pady=15)
    
    pantalla.mainloop()

pantalla_principal()
