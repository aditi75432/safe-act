"""Launch all three Safe-Act microservices locally (Control, Agent, Dashboard)."""
import signal
import subprocess
import sys
import time

PROCS = [
    ("control", [sys.executable, "-m", "uvicorn", "safe_act.gateway.control_app:app", "--host", "127.0.0.1", "--port", "8001"]),
    ("agent", [sys.executable, "-m", "uvicorn", "safe_act.agents.agent_app:app", "--host", "127.0.0.1", "--port", "8002"]),
    ("dashboard", [sys.executable, "-m", "uvicorn", "safe_act.ui.dashboard_app:app", "--host", "127.0.0.1", "--port", "8080"]),
]

children = []
try:
    for name, cmd in PROCS:
        children.append((name, subprocess.Popen(cmd)))
    print("\n==> Safe-Act LIVE locally:")
    print("    Dashboard : http://127.0.0.1:8080")
    print("    Control   : http://127.0.0.1:8001/health")
    print("    Agent     : http://127.0.0.1:8002/health")
    print("    Press Ctrl+C to stop all 3 services.\n")
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nStopping all services...")
finally:
    for _, p in children:
        p.terminate()
    for _, p in children:
        p.wait(timeout=5)
