#!/usr/bin/env python3
"""
Script para iniciar automáticamente todos los componentes del sistema de reconocimiento facial.
Este script:
1. Activa el entorno virtual
2. Inicia rpi_api (puerto 5000)
3. Inicia dashboard_api (puerto 5001)
4. Inicia la interfaz gráfica (Login_Vision.py)
"""

import subprocess
import sys
import os
import time
import signal
from pathlib import Path

# Colores para la consola
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header(text):
    """Imprime un encabezado formateado"""
    print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*70}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.HEADER}{text.center(70)}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.HEADER}{'='*70}{Colors.ENDC}\n")

def print_info(text):
    """Imprime información"""
    print(f"{Colors.BLUE}ℹ {text}{Colors.ENDC}")

def print_success(text):
    """Imprime mensaje de éxito"""
    print(f"{Colors.GREEN}✓ {text}{Colors.ENDC}")

def print_warning(text):
    """Imprime advertencia"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.ENDC}")

def print_error(text):
    """Imprime error"""
    print(f"{Colors.RED}✗ {text}{Colors.ENDC}")

def get_project_root():
    """Obtiene la ruta del proyecto"""
    return Path(__file__).parent.absolute()

def get_venv_path():
    """Obtiene la ruta del entorno virtual"""
    return get_project_root().parent / '.venv'

def activate_venv():
    """Activa el entorno virtual"""
    print_info("Activando entorno virtual...")
    venv_path = get_venv_path()
    
    if not venv_path.exists():
        print_error(f"Entorno virtual no encontrado en: {venv_path}")
        return False
    
    print_success(f"Entorno virtual encontrado: {venv_path}")
    return True

def start_rpi_api():
    """Inicia rpi_api en el puerto 5000"""
    print_info("Iniciando rpi_api (puerto 5000)...")
    project_root = get_project_root()
    venv_python = get_venv_path() / 'bin' / 'python'
    
    try:
        # Usar Popen para ejecutar en segundo plano
        process = subprocess.Popen(
            [str(venv_python), '-m', 'api.rpi_api'],
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print_success(f"rpi_api iniciado (PID: {process.pid})")
        return process
    except Exception as e:
        print_error(f"Error al iniciar rpi_api: {e}")
        return None

def start_dashboard_api():
    """Inicia dashboard_api en el puerto 5001"""
    print_info("Iniciando dashboard_api (puerto 5001)...")
    project_root = get_project_root()
    venv_python = get_venv_path() / 'bin' / 'python'
    
    try:
        # Usar Popen para ejecutar en segundo plano
        process = subprocess.Popen(
            [str(venv_python), '-m', 'api.dashboard_api'],
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print_success(f"dashboard_api iniciado (PID: {process.pid})")
        return process
    except Exception as e:
        print_error(f"Error al iniciar dashboard_api: {e}")
        return None

def start_login_vision():
    """Inicia la interfaz gráfica Login_Vision.py"""
    print_info("Iniciando interfaz gráfica (Login_Vision.py)...")
    project_root = get_project_root()
    venv_python = get_venv_path() / 'bin' / 'python'
    
    try:
        # Ejecutar en primer plano (bloqueante)
        process = subprocess.Popen(
            [str(venv_python), 'Login_Vision.py'],
            cwd=str(project_root)
        )
        print_success(f"Login_Vision iniciado (PID: {process.pid})")
        return process
    except Exception as e:
        print_error(f"Error al iniciar Login_Vision.py: {e}")
        return None

def main():
    """Función principal"""
    print_header("Sistema de Reconocimiento Facial - Inicializador")
    
    project_root = get_project_root()
    print_info(f"Directorio del proyecto: {project_root}")
    
    # Verificar que estamos en el directorio correcto
    if not (project_root / 'api').exists():
        print_error("No se encontró la carpeta 'api'. Asegúrate de ejecutar este script desde el directorio correcto.")
        sys.exit(1)
    
    # Activar entorno virtual
    if not activate_venv():
        sys.exit(1)
    
    # Lista para almacenar los procesos
    processes = []
    
    try:
        # Esperar un poco para asegurar que el entorno está listo
        time.sleep(1)
        
        # Iniciar rpi_api
        print("\n")
        print_header("Iniciando APIs")
        rpi_process = start_rpi_api()
        if rpi_process:
            processes.append(rpi_process)
            time.sleep(2)  # Esperar a que rpi_api esté listo
        
        # Iniciar dashboard_api
        dashboard_process = start_dashboard_api()
        if dashboard_process:
            processes.append(dashboard_process)
            time.sleep(2)  # Esperar a que dashboard_api esté listo
        
        # Iniciar Login_Vision
        print("\n")
        print_header("Iniciando Interfaz Gráfica")
        vision_process = start_login_vision()
        if vision_process:
            processes.append(vision_process)
        
        # Información de acceso
        print("\n")
        print_header("Sistema Iniciado")
        print_success("Todos los componentes han sido iniciados correctamente.")
        print(f"\n{Colors.CYAN}Información de acceso:{Colors.ENDC}")
        print(f"  • API RPi:       http://127.0.0.1:5000")
        print(f"  • Dashboard API: http://127.0.0.1:5001")
        print(f"  • Interfaz GUI:  Login_Vision.py (ventana emergente)")
        
        print(f"\n{Colors.YELLOW}Presiona Ctrl+C para detener todos los servicios.{Colors.ENDC}\n")
        
        # Esperar a que el proceso principal (Login_Vision) termine
        if vision_process:
            vision_process.wait()
        else:
            # Si hay un error, esperar indefinidamente
            while True:
                time.sleep(1)
    
    except KeyboardInterrupt:
        print_warning("\nInterrupción detectada. Cerrando servicios...")
        
        # Terminar todos los procesos
        for process in processes:
            if process and process.poll() is None:
                print_info(f"Terminando proceso {process.pid}...")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print_warning(f"Forzando cierre del proceso {process.pid}...")
                    process.kill()
        
        print_success("Todos los servicios han sido detenidos.")
        sys.exit(0)
    
    except Exception as e:
        print_error(f"Error inesperado: {e}")
        
        # Terminar todos los procesos en caso de error
        for process in processes:
            if process and process.poll() is None:
                process.terminate()
        
        sys.exit(1)

if __name__ == '__main__':
    main()
