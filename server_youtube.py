import socket
import json
import os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# --- CONFIGURATION ---
HOST = '127.0.0.1'
PORT = 65432
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_mode_config.json")


def load_runtime_config():
    defaults = {
        "study_mode": False,
        "max_forward": 20,
        "session_id": 0,
    }
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        defaults.update(data)
    except Exception:
        pass
    return defaults

def run_server():
    print("Initializing Chrome (Clean Session)...")

    # 1. Setup Chrome Options
    chrome_options = Options()
    # This keeps the browser open even if the python script crashes or closes
    chrome_options.add_experimental_option("detach", True) 
    # Optional: Hides the "Chrome is being controlled by automated software" bar
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)

    # 2. Launch Browser
    try:
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        
        # Open YouTube directly
        driver.get("https://www.youtube.com")
        print("Browser Ready! Please select a video.")
        
    except Exception as e:
        print(f"Failed to launch Chrome: {e}")
        return

    # --- JAVASCRIPT HELPER ---
    def run_js(code):
        try:
            # We target the HTML5 video player element specifically
            return driver.execute_script(f'var p = document.querySelector(".html5-video-player"); {code}')
        except Exception:
            return None

    # --- SOCKET SERVER ---
    print(f"\n[READY] Server listening on {HOST}:{PORT}")
    active_session_id = None
    forward_count = 0
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        
        while True:
            print("Waiting for gesture client...")
            conn, addr = s.accept()
            with conn:
                print(f"Client Connected: {addr}")
                while True:
                    try:
                        data = conn.recv(1024)
                    except ConnectionResetError:
                        print("Client connection reset.")
                        break
                    if not data: break
                    
                    cmd = data.decode('utf-8').strip().lower()
                    print(f"Action: {cmd}")

                    cfg = load_runtime_config()
                    study_mode = bool(cfg.get('study_mode', False))
                    max_forward = int(cfg.get('max_forward', 20))
                    session_id = int(cfg.get('session_id', 0))

                    if active_session_id != session_id:
                        active_session_id = session_id
                        forward_count = 0
                    
                    try:
                        # --- VOLUME ---
                        if cmd == "vol_up":
                            curr = run_js('return p.getVolume()')
                            if curr is not None: run_js(f'p.setVolume({min(curr + 5, 100)})')
                            
                        elif cmd == "vol_down":
                            curr = run_js('return p.getVolume()')
                            if curr is not None: run_js(f'p.setVolume({max(curr - 5, 0)})')
                            
                        # --- PLAY / PAUSE (Robust Logic) ---
                        elif cmd == "play_pause":
                            # 1=Playing, 3=Buffering. If either, we Pause. Else, we Play.
                            js_code = """
                            var state = p.getPlayerState();
                            if (state === 1 || state === 3) { 
                                p.pauseVideo(); 
                            } else { 
                                p.playVideo(); 
                            }
                            """
                            run_js(js_code)
                            
                        # --- NAVIGATION ---
                        elif cmd == "next":    run_js('p.nextVideo()')
                        elif cmd == "prev":    driver.back() # Simple history back
                        elif cmd == "forward":
                            if study_mode and forward_count >= max_forward:
                                print(f"[STUDY MODE] Forward blocked at {forward_count}/{max_forward}")
                            else:
                                run_js('p.seekTo(p.getCurrentTime() + 10, true)')
                                if study_mode:
                                    forward_count += 1
                                    print(f"[STUDY MODE] Forward used {forward_count}/{max_forward}")
                        elif cmd == "rewind":  run_js('p.seekTo(p.getCurrentTime() - 10, true)')
                        
                        elif cmd == "quit":    
                            print("Quit command received.")
                            return

                    except Exception as e:
                        print(f"Execution Error: {e}")
            print("Client disconnected.")

if __name__ == "__main__":
    run_server()