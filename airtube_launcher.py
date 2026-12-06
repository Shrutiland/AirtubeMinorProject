"""
AirTube Launcher
================
Place in the SAME folder as:
    server_youtube.py
    client_test.py
    gesture_crnn_model.pth
    scalers.pkl
    hand_landmarker.task

Run:  python airtube_launcher.py

Clicking the circle starts server + client silently in the background.
No terminal windows appear. Chrome opens automatically.
"""

import tkinter as tk
from tkinter import messagebox
import subprocess
import threading
import sys
import os
import time
import json
import socket
import traceback
try:
    import winsound
except Exception:
    winsound = None

HERE          = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(HERE, "server_youtube.py")
CLIENT_SCRIPT = os.path.join(HERE, "client_test.py")
MAX_FORWARD   = 20
CONFIG_PATH   = os.path.join(HERE, "study_mode_config.json")
SERVER_LOG    = os.path.join(HERE, "airtube_server.log")
CLIENT_LOG    = os.path.join(HERE, "airtube_client.log")
STATUS_PATH   = os.path.join(HERE, "airtube_runtime_status.json")
NOTIFY_WAV    = os.path.join(HERE, "notify.wav")
HOST          = "127.0.0.1"
PORT          = 65432
VENV_PYTHON   = os.path.join(HERE, "air", "Scripts", "python.exe")
PYTHON_EXE    = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable

# Windows flag to hide the console window completely
CREATE_NO_WINDOW = 0x08000000


def run_silent(script_path, log_path):
    """Run a python script in the background with NO visible window."""
    log_file = open(log_path, "w", encoding="utf-8")
    kwargs = {
        "cwd": HERE,          # so relative paths (model, scalers) resolve correctly
        "stdout": log_file,
        "stderr": log_file,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = CREATE_NO_WINDOW

    proc = subprocess.Popen([PYTHON_EXE, script_path], **kwargs)
    proc._airtube_log_file = log_file
    return proc


# ─────────────────────────────────────────────────────────────────────────────
class AirTubeApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("AirTube")
        self.resizable(False, False)
        
        self.configure(bg="#906fb0")

        self.system_on    = False
        self.study_on     = False
        self.fwd_count    = 0
        self._server_proc = None
        self._client_proc = None
        self._launched_server = False
        self._launched_client = False
        self._alarm_after_id = None
        self._alarm_popup_open = False
        self._limit_popup_shown = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.report_callback_exception = self._report_callback_exception
        self._write_runtime_config()
        self.after(600, self._poll_runtime_status)

    def _report_callback_exception(self, exc, val, tb):
        err = "".join(traceback.format_exception(exc, val, tb))
        self._log("❌  UI error occurred. Check launcher traceback dialog.")
        messagebox.showerror("AirTube Error", err)

    def _tail_log(self, path, max_lines=6):
        if not os.path.exists(path):
            return "No log file found."
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            return "".join(lines[-max_lines:]).strip() or "Log file is empty."
        except Exception as e:
            return f"Could not read log: {e}"

    def _wait_for_server(self, timeout_seconds=10):
        start = time.time()
        while time.time() - start < timeout_seconds:
            if self._server_proc and self._server_proc.poll() is not None:
                return False
            try:
                with socket.create_connection((HOST, PORT), timeout=0.5):
                    return True
            except OSError:
                time.sleep(0.2)
        return False

    def _wait_for_server_stop(self, timeout_seconds=8):
        start = time.time()
        while time.time() - start < timeout_seconds:
            if not self._is_server_reachable():
                return True
            time.sleep(0.2)
        return False

    def _request_server_shutdown(self):
        try:
            with socket.create_connection((HOST, PORT), timeout=1.0) as conn:
                conn.sendall(b"quit")
            return True
        except OSError:
            return False

    def _is_server_reachable(self):
        try:
            with socket.create_connection((HOST, PORT), timeout=0.8):
                return True
        except OSError:
            return False

    # ═════════════════════════════════════════════════════════════════════
    def _build_ui(self):
        tk.Label(self, text="AirTube",
                 font=("Helvetica", 18, "bold"),
                 bg="#906fb0", fg="#1a1a2e").pack(pady=(18, 2))
        tk.Label(self, text="Real-time Hand Gesture Control for YouTube",
                 font=("Helvetica", 9), bg="#906fb0", fg="#555").pack(pady=(0, 16))

        self.transition = tk.Canvas(
            self,
            width=450,
            height=110,
            bg="#c9c9c9",
            highlightthickness=1,
            highlightbackground="#c9c9c9",
        )
        #self.transition.pack(padx=18, pady=(0, 14))
       #self._draw_transition_diagram()

        # white panel
        self.panel = tk.Frame(self, bg="white", bd=3, relief="ridge",
                              padx=40, pady=28)
        self.panel.pack(padx=50)

        # ROW 1 — circle + label
        row1 = tk.Frame(self.panel, bg="white")
        row1.pack(anchor="w")

        self.circ = tk.Canvas(row1, width=52, height=52,
                               bg="white", highlightthickness=0, cursor="hand2")
        self.circ.pack(side="left")
        self.circ.bind("<Button-1>", lambda _: self._toggle_system())

        self.start_lbl = tk.Label(row1, text="start (off)",
                                   font=("Helvetica", 13),
                                   bg="white", fg="#cc0000")
        self.start_lbl.pack(side="left", padx=(16, 0))

        tk.Label(self.panel, text="  ↑  click to start / stop",
                 font=("Helvetica", 8, "italic"),
                 bg="white", fg="grey").pack(anchor="w", pady=(3, 14))

        # ROW 2 — study mode label
        tk.Label(self.panel, text="study mode",
                 font=("Helvetica", 11), bg="white", fg="#444").pack(anchor="w")

        # ROW 3 — pill switch + label
        row3 = tk.Frame(self.panel, bg="white")
        row3.pack(anchor="w", pady=(6, 0))

        self.sw = tk.Canvas(row3, width=92, height=38,
                             bg="white", highlightthickness=0, cursor="hand2")
        self.sw.pack(side="left")
        self.sw.bind("<Button-1>", lambda _: self._toggle_study())

        self.study_lbl = tk.Label(row3, text="(off)",
                                   font=("Helvetica", 11, "bold"),
                                   bg="white", fg="#888")
        self.study_lbl.pack(side="left", padx=(14, 0))

        tk.Label(self.panel, text="  ↑  click to toggle study mode",
                 font=("Helvetica", 8, "italic"),
                 bg="white", fg="grey").pack(anchor="w", pady=(3, 0))

        self._draw_circle(False)
        self._draw_switch(False)

        # ── study extras (hidden until study ON) ─────────────────────────
        self.extras = tk.Frame(self, bg="#e0e0e0")

        tk.Frame(self.extras, bg="#bbb", height=1).pack(
            fill="x", padx=10, pady=(10, 10))
        tk.Label(self.extras, text="📚  Study Mode Settings",
                 font=("Helvetica", 11, "bold"),
                 bg="#e0e0e0", fg="#1a1a2e").pack()

        self.fwd_var = tk.StringVar(value=f"⏩  Forwards used: 0 / {MAX_FORWARD}")
        tk.Label(self.extras, textvariable=self.fwd_var,
                 font=("Helvetica", 10), bg="#e0e0e0", fg="#333").pack(pady=(10, 2))

        bar_bg = tk.Frame(self.extras, bg="#ccc", width=320, height=13)
        bar_bg.pack()
        bar_bg.pack_propagate(False)
        self.fwd_bar = tk.Frame(bar_bg, bg="#22c55e", width=0, height=13)
        self.fwd_bar.place(x=0, y=0)

        ar = tk.Frame(self.extras, bg="#e0e0e0")
        ar.pack(pady=(14, 0))
        tk.Label(ar, text="⏰  Stay-alert alarm every:",
                 font=("Helvetica", 10), bg="#e0e0e0").pack(side="left")
        self.alarm_min = tk.IntVar(value=25)
        tk.Scale(ar, from_=1, to=60, orient="horizontal",
                 variable=self.alarm_min, length=160,
                 bg="#e0e0e0", fg="#333",
                 highlightthickness=0, troughcolor="#bbb",
                 font=("Helvetica", 9),
                 command=self._on_alarm_minutes_changed).pack(side="left", padx=6)
        tk.Label(ar, text="min",
                 font=("Helvetica", 10), bg="#e0e0e0").pack(side="left")

        self.alarm_lbl = tk.Label(self.extras, text="",
                                   font=("Helvetica", 9, "italic"),
                                   bg="#e0e0e0", fg="#666")
        self.alarm_lbl.pack(pady=(4, 0))

        # status
        self.status_var = tk.StringVar(value="System is idle.")
        tk.Label(self, textvariable=self.status_var,
                 font=("Helvetica", 9, "italic"),
                 bg="#906fb0", fg="#555",
                 wraplength=440, justify="left").pack(pady=(12, 16), padx=20)

        self.runtime_var = tk.StringVar(value="Camera: idle | Server: idle")
        tk.Label(self, textvariable=self.runtime_var,
             font=("Helvetica", 9, "bold"),
             bg="#906fb0", fg="#334155",
             wraplength=440, justify="left").pack(pady=(0, 12), padx=20)

    # ═════════════════════════════════════════════════════════════════════
    def _draw_circle(self, on):
        self.circ.delete("all")
        self.circ.create_oval(4, 4, 48, 48,
                               fill="#22c55e" if on else "#ef4444",
                               outline="#999", width=1)

    def _draw_switch(self, on):
        self.sw.delete("all")
        self.sw.create_rectangle(4, 12, 88, 26, fill="#888",
                                  outline="#555", width=1)
        kx = 56 if on else 4
        self.sw.create_oval(kx + 2, 5, kx + 32, 33,
                             fill="#22c55e" if on else "#7f1d1d",
                             outline="#444", width=1)

    # def _draw_transition_diagram(self):
    #     c = self.transition
    #     c.delete("all")
        
    #     # Left side: OFF state
    #     c.create_text(80, 18, text="Initial State", font=("Helvetica", 9, "bold"), fill="#555")
    #     c.create_oval(36, 30, 68, 62, fill="#ef4444", outline="#8d8d8d")
    #     c.create_text(82, 46, text="Start: OFF", anchor="w", font=("Helvetica", 9), fill="#222")
    #     c.create_rectangle(32, 72, 82, 84, fill="#6b7280", outline="#4b5563")
    #     c.create_oval(34, 69, 50, 87, fill="#7f1d1d", outline="#4b5563")
    #     c.create_text(90, 78, text="Study: OFF", anchor="w", font=("Helvetica", 9), fill="#222")

    #     # Transition arrow and trigger text
    #     c.create_line(180, 56, 262, 56, fill="#666", width=2, arrow="last")
    #     c.create_text(221, 38, text="Press Start", font=("Helvetica", 8), fill="#555")
    #     c.create_text(221, 73, text="Enable Study Mode", font=("Helvetica", 8), fill="#555")

    #     # Right side: ON state
    #     c.create_text(355, 18, text="Final State", font=("Helvetica", 9, "bold"), fill="#555")
    #     c.create_oval(306, 30, 338, 62, fill="#22c55e", outline="#8d8d8d")
    #     c.create_text(344, 46, text="Start: ON", anchor="w", font=("Helvetica", 9), fill="#222")
    #     c.create_rectangle(300, 72, 350, 84, fill="#6b7280", outline="#4b5563")
    #     c.create_oval(332, 69, 348, 87, fill="#22c55e", outline="#4b5563")
    #     c.create_text(358, 78, text="Study: ON", anchor="w", font=("Helvetica", 9), fill="#222")

    # ═════════════════════════════════════════════════════════════════════
    #  SYSTEM START / STOP
    # ═════════════════════════════════════════════════════════════════════
    def _toggle_system(self):
        if self.system_on:
            self._stop_system()
        else:
            self._start_system()

    def _start_system(self):
        if self._server_proc and self._server_proc.poll() is None:
            self._log("⚠️  Server already running. Press stop first.")
            return
        if self._client_proc and self._client_proc.poll() is None:
            self._log("⚠️  Client already running. Press stop first.")
            return

        for path, name in [(SERVER_SCRIPT, "server_youtube.py"),
                           (CLIENT_SCRIPT, "client_test.py")]:
            if not os.path.exists(path):
                messagebox.showerror("Missing File",
                    f"{name} not found.\nMake sure all files are in:\n{HERE}")
                return

        self.system_on = True
        self.fwd_count = 0
        self._limit_popup_shown = False
        self._session_id = int(time.time() * 1000)
        self._sync_ui()
        self._write_runtime_config()
        self._log("⏳  Starting… Chrome will open shortly.")

        def launch():
            # Always restart server on Start so a fresh Chrome window is created.
            if self._is_server_reachable():
                self.after(0, lambda: self._log("🧹  Stopping old server session..."))
                self._request_server_shutdown()
                self._wait_for_server_stop(timeout_seconds=8)

            try:
                self._server_proc = run_silent(SERVER_SCRIPT, SERVER_LOG)
                self._launched_server = True
            except Exception as e:
                self.after(0, lambda: self._log(f"❌  Server error: {e}"))
                self.system_on = False
                self.after(0, self._sync_ui)
                return

            if not self._wait_for_server(timeout_seconds=12):
                server_tail = self._tail_log(SERVER_LOG)
                self.system_on = False
                self.after(0, self._sync_ui)
                self.after(0, lambda: self._log("❌  Server failed to start. Check airtube_server.log"))
                self.after(0, lambda: messagebox.showerror(
                    "Server Start Failed",
                    f"Could not open server on {HOST}:{PORT}.\n\nRecent log:\n{server_tail}"
                ))
                return

            self.after(0, lambda: self._log(
                "🖥  Running — Chrome opening YouTube in background.\n"
                "    Select a video then use gestures!"))

            try:
                self._client_proc = run_silent(CLIENT_SCRIPT, CLIENT_LOG)
                self._launched_client = True
            except Exception as e:
                self.after(0, lambda: self._log(f"❌  Client error: {e}"))
                return

            time.sleep(1.2)
            if self._client_proc and self._client_proc.poll() is not None:
                client_tail = self._tail_log(CLIENT_LOG)
                self.after(0, lambda: self._log("❌  Client crashed on startup. Check airtube_client.log"))
                self.after(0, lambda: messagebox.showerror(
                    "Client Start Failed",
                    "Client could not open camera or model files.\n\n"
                    f"Recent log:\n{client_tail}"
                ))
                return

            self.after(0, lambda: self._log(
                "🤚  Webcam active — show hand gestures to the camera!"))

        threading.Thread(target=launch, daemon=True).start()

        if self.study_on:
            self._start_alarm()

    def _stop_system(self):
        self.system_on = False
        self._stop_alarm()
        self.fwd_count = 0
        self._limit_popup_shown = False
        procs = []
        if self._launched_client and self._client_proc:
            procs.append(self._client_proc)
        if self._launched_server and self._server_proc:
            procs.append(self._server_proc)

        for proc in procs:
            if proc:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    log_file = getattr(proc, "_airtube_log_file", None)
                    if log_file:
                        log_file.close()
                except Exception:
                    pass
        self._server_proc = None
        self._client_proc = None
        self._launched_server = False
        self._launched_client = False
        self._sync_ui()
        self._write_runtime_config()
        self.runtime_var.set("Camera: stopped | Server: disconnected")
        self._log("🛑  System stopped.")

    # ═════════════════════════════════════════════════════════════════════
    #  STUDY MODE
    # ═════════════════════════════════════════════════════════════════════
    def _toggle_study(self):
        self.study_on = not self.study_on
        self._limit_popup_shown = False
        self._sync_ui()
        self._write_runtime_config()
        if self.study_on:
            self._log("Study Mode ON — max 20 forwards + alarm active.")
            if self.system_on:
                self._start_alarm()
        else:
            self._log("Study Mode OFF — unrestricted gestures.")
            self._stop_alarm()

    def register_forward(self):
        if not self.study_on:
            return True
        self.fwd_count += 1
        self._update_bar()
        if self.fwd_count >= MAX_FORWARD:
            self._log("X Forward limit reached!")
            self.after(0, self._popup_limit)
            return False
        self._log(f"⏩  Forward {self.fwd_count}/{MAX_FORWARD} "
                  f"({MAX_FORWARD - self.fwd_count} left)")
        return True

    def _update_bar(self):
        self.fwd_var.set(f"⏩  Forwards used: {self.fwd_count} / {MAX_FORWARD}")
        frac  = min(self.fwd_count / MAX_FORWARD, 1.0)
        color = "#22c55e" if frac < 0.6 else "#fb923c" if frac < 0.9 else "#ef4444"
        self.fwd_bar.config(width=int(320 * frac), bg=color)

    def _popup_limit(self):
        pop = tk.Toplevel(self, bg="white")
        pop.title("Forward Limit")
        pop.geometry("320x150")
        pop.resizable(False, False)
        pop.grab_set()
        tk.Label(pop, text="🚫  Forward Limit Reached!",
                 font=("Helvetica", 13, "bold"),
                 bg="white", fg="#ef4444").pack(pady=(22, 6))
        tk.Label(pop,
                 text=f"All {MAX_FORWARD} forward skips used in Study Mode.\n"
                      "Stay focused! 📚",
                 font=("Helvetica", 10), bg="white", fg="#333",
                 justify="center").pack()
        tk.Button(pop, text="OK", font=("Helvetica", 10, "bold"),
                  bg="#1a1a2e", fg="white", relief="flat",
                  padx=16, pady=6, command=pop.destroy).pack(pady=12)

    # ═════════════════════════════════════════════════════════════════════
    #  ALARM
    # ═════════════════════════════════════════════════════════════════════
    def _start_alarm(self):
        self._stop_alarm()
        self._schedule_next_alarm()
        self.alarm_lbl.config(
            text=f"Alarm active — fires every {self.alarm_min.get()} min",
            fg="#22c55e")

    def _stop_alarm(self):
        self._cancel_alarm_schedule()
        if hasattr(self, "alarm_lbl"):
            self.alarm_lbl.config(text="", fg="#666")

    def _cancel_alarm_schedule(self):
        if self._alarm_after_id is not None:
            try:
                self.after_cancel(self._alarm_after_id)
            except Exception:
                pass
            self._alarm_after_id = None

    def _schedule_next_alarm(self):
        self._cancel_alarm_schedule()
        delay_ms = max(1, int(self.alarm_min.get())) * 60 * 1000
        self._alarm_after_id = self.after(delay_ms, self._on_alarm_due)

    def _on_alarm_due(self):
        self._alarm_after_id = None
        if not (self.system_on and self.study_on):
            return
        if self._alarm_popup_open:
            # If user has not dismissed current popup, avoid stacking and retry later.
            self._schedule_next_alarm()
            return
        self._popup_alarm()
        self._schedule_next_alarm()

    def _play_alert_sound(self):
        if winsound is not None:
            try:
                if os.path.exists(NOTIFY_WAV):
                    winsound.PlaySound(NOTIFY_WAV, winsound.SND_FILENAME | winsound.SND_ASYNC)
                else:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            except Exception:
                try:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                except Exception:
                    pass

    def _stop_alert_sound(self):
        if winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

    def _popup_alarm(self):
        pop = tk.Toplevel(self, bg="white")
        self._alarm_popup_open = True
        pop.title("⏰ Stay Alert!")
        pop.geometry("340x170")
        pop.resizable(False, False)
        pop.lift()
        pop.focus_force()
        pop.grab_set()
        pop.protocol("WM_DELETE_WINDOW", lambda: self._close_alarm_popup(pop))
        self._play_alert_sound()
        tk.Label(pop, text="⏰  Stay Alert!",
                 font=("Helvetica", 15, "bold"),
                 bg="white", fg="#f59e0b").pack(pady=(22, 6))
        tk.Label(pop,
                 text=f"{self.alarm_min.get()} minutes passed.\n"
                      "Take a break, stretch & refocus! 🧠",
                 font=("Helvetica", 11), bg="white", fg="#333",
                 justify="center").pack()
        tk.Button(pop, text="✅  I'm here!",
                  font=("Helvetica", 11, "bold"),
                  bg="#22c55e", fg="white", relief="flat",
                  padx=14, pady=8,
                  command=lambda: self._close_alarm_popup(pop)).pack(pady=14)
        self._log(f"⏰  Alert fired after {self.alarm_min.get()} min.")

    def _close_alarm_popup(self, pop):
        self._stop_alert_sound()
        try:
            pop.grab_release()
        except Exception:
            pass
        try:
            pop.destroy()
        except Exception:
            pass
        self._alarm_popup_open = False

    # ═════════════════════════════════════════════════════════════════════
    #  SYNC UI
    # ═════════════════════════════════════════════════════════════════════
    def _sync_ui(self):
        self._draw_circle(self.system_on)
        self.start_lbl.config(
            text="start (on)"  if self.system_on else "start (off)",
            fg="#22c55e"        if self.system_on else "#cc0000")

        self._draw_switch(self.study_on)
        self.study_lbl.config(
            text="(ON)" if self.study_on else "(off)",
            fg="#22c55e" if self.study_on else "#888")

        if self.study_on:
            self.extras.pack(padx=50, pady=(0, 4))
            self._update_bar()
        else:
            self.extras.pack_forget()

    def _runtime_config(self):
        return {
            "system_on": self.system_on,
            "study_mode": self.study_on,
            "max_forward": MAX_FORWARD,
            "alarm_minutes": int(self.alarm_min.get()),
            "session_id": getattr(self, "_session_id", 0),
        }

    def _write_runtime_config(self):
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self._runtime_config(), f, indent=2)
        except Exception:
            # Keep launcher responsive even if config persistence fails.
            pass

    def _on_alarm_minutes_changed(self, _value):
        self._write_runtime_config()
        if self.study_on:
            self.alarm_lbl.config(
                text=f"Alarm active — fires every {self.alarm_min.get()} min",
                fg="#22c55e")
            # Resync timer immediately when user changes alarm duration.
            if self.system_on:
                self._start_alarm()

    def _poll_runtime_status(self):
        try:
            if os.path.exists(STATUS_PATH):
                with open(STATUS_PATH, "r", encoding="utf-8") as f:
                    status = json.load(f)
                camera = str(status.get("camera", "unknown"))
                server = str(status.get("server", "unknown"))
                note = str(status.get("note", "")).strip()

                if self.study_on:
                    used = int(status.get("forward_used", self.fwd_count))
                    remote_max = int(status.get("max_forward", MAX_FORWARD))
                    self.fwd_count = max(0, min(used, remote_max))
                    self._update_bar()
                    if self.fwd_count >= remote_max and not self._limit_popup_shown:
                        self._limit_popup_shown = True
                        self.after(0, self._popup_limit)

                alarm_remote = status.get("alarm_minutes")
                if isinstance(alarm_remote, int) and 1 <= alarm_remote <= 60 and alarm_remote != self.alarm_min.get():
                    self.alarm_min.set(alarm_remote)

                text = f"Camera: {camera} | Server: {server}"
                if note:
                    text += f" | {note}"
                self.runtime_var.set(text)
            elif not self.system_on:
                self.runtime_var.set("Camera: idle | Server: idle")
        except Exception:
            pass
        finally:
            self.after(800, self._poll_runtime_status)

    def _on_close(self):
        self._stop_system()
        self.destroy()

    def _log(self, msg):
        self.status_var.set(msg)


if __name__ == "__main__":
    AirTubeApp().mainloop()