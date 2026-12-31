#!/usr/bin/env python3
"""Install dependencies, start the API and the dashboard, and open the browser.

Run it with the Python environment the API should use; the frontend needs Node.js.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen


class DATectLauncher:
    def __init__(self):
        self.backend_process = None
        self.frontend_process = None
        self.project_root = Path(__file__).resolve().parent

    def check_port(self, port: int) -> None:
        """Stop whatever listens on ``port`` (not the browsers connected to it)."""
        try:
            pids = subprocess.run(["lsof", "-ti", f":{port}", "-sTCP:LISTEN"],
                                  capture_output=True, text=True, check=False).stdout.split()
        except (FileNotFoundError, subprocess.SubprocessError):
            return
        for pid in pids:
            print(f"Port {port} is busy. Stopping process {pid}...")
            try:
                os.kill(int(pid), signal.SIGTERM)
                time.sleep(1)
            except (ProcessLookupError, PermissionError):
                pass

    def wait_for_service(self, url: str, name: str, max_wait: int = 30) -> bool:
        print(f"Waiting for {name}...")
        for _ in range(max_wait):
            try:
                with urlopen(url, timeout=1):  # raises on an error status
                    print(f"{name} ready")
                    return True
            except OSError:
                pass
            time.sleep(1)
        print(f"{name} failed to start within {max_wait} seconds")
        return False

    def check_prerequisites(self) -> bool:
        print("Checking prerequisites...")
        if not (self.project_root / "data/processed/final_output.parquet").exists():
            print("data/processed/final_output.parquet is missing. It ships with the repository: restore it with")
            print("  git checkout -- data/processed/final_output.parquet")
            return False
        try:
            subprocess.run(["node", "--version"], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Node.js is not installed (https://nodejs.org or: brew install node)")
            return False
        return True

    def install_dependencies(self) -> bool:
        print("Installing dependencies...")
        frontend_dir = self.project_root / "frontend"
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                            "-r", str(self.project_root / "requirements.txt"),
                            "-c", str(self.project_root / "constraints.txt")], check=True)
            if not (frontend_dir / "node_modules").is_dir():
                subprocess.run(["npm", "ci"], cwd=frontend_dir, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Dependency install failed: {e}")
            return False
        return True

    def start_backend(self) -> bool:
        print("Starting backend...")
        env = os.environ.copy()
        if (self.project_root / "store").is_dir():  # precomputed store synced from Hyak
            env.setdefault("DATECT_PRECOMPUTED_DIR", str(self.project_root / "store"))
        self.backend_process = subprocess.Popen(
            [sys.executable, "-m", "granian", "--interface", "asgi", "backend.api:app",
             "--host", "0.0.0.0", "--port", "8000"], cwd=self.project_root, env=env)
        return self.wait_for_service("http://localhost:8000/health", "Backend")

    def start_frontend(self) -> bool:
        print("Starting frontend...")
        self.frontend_process = subprocess.Popen(["npm", "run", "dev"], cwd=self.project_root / "frontend")
        return self.wait_for_service("http://localhost:3000", "Frontend", max_wait=45)

    def open_browser(self) -> None:
        if not webbrowser.open("http://localhost:3000"):
            print("Could not open browser. Visit: http://localhost:3000")

    def cleanup(self) -> None:
        print("Shutting down...")
        for process in (self.backend_process, self.frontend_process):
            if process:
                process.terminate()
                time.sleep(1)
                if process.poll() is None:
                    process.kill()
        for port in (8000, 3000):
            self.check_port(port)

    def run(self) -> bool:
        try:
            self.check_port(8000)
            self.check_port(3000)
            if not (self.check_prerequisites() and self.install_dependencies()
                    and self.start_backend() and self.start_frontend()):
                return False
            self.open_browser()
            print("\nDATect is now running!")
            print("Frontend: http://localhost:3000")
            print("Backend: http://localhost:8000")
            print("API Docs: http://localhost:8000/docs")
            print("\nPress Ctrl+C to stop")
            while True:
                if self.backend_process.poll() is not None:
                    print("Backend stopped unexpectedly")
                    return False
                if self.frontend_process.poll() is not None:
                    print("Frontend stopped unexpectedly")
                    return False
                time.sleep(2)
        except KeyboardInterrupt:
            return True
        finally:
            self.cleanup()


if __name__ == "__main__":
    raise SystemExit(0 if DATectLauncher().run() else 1)
