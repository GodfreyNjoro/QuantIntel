"""Opt-in Windows session supervisor for the original QuantIntel research run."""
import argparse
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import psycopg
from psycopg.conninfo import make_conninfo

from quantintel.backup import lock_files
from quantintel.operations import home, lease

LOG=logging.getLogger(__name__)


def compose_files(root):
    base=["docker","compose","-f",str(root/"compose.yaml")]
    overrides=[root/name for name in ("compose.override.yaml","compose.override.yml") if (root/name).is_file()]
    if len(overrides)>1:
        raise ValueError("Ambiguous local Compose override")
    for file in overrides:
        base+=["-f",str(file)]
    return base+["-f",str(root/"compose.continuous.yaml")]


def available(command,timeout=10):
    try:
        return subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                              timeout=timeout).returncode==0
    except (OSError,subprocess.TimeoutExpired):
        return False


def ensure_docker():
    if available(["docker","info"]):
        return
    desktop=Path(os.environ.get("ProgramFiles",r"C:\Program Files"))/"Docker"/"Docker"/"Docker Desktop.exe"
    if not desktop.is_file():
        raise RuntimeError("Docker Desktop unavailable")
    subprocess.Popen([str(desktop)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    until=time.monotonic()+240
    while time.monotonic()<until:
        if available(["docker","info"]):
            return
        time.sleep(5)
    raise RuntimeError("Docker engine did not become ready")


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1",port))==0


def prepare(root,run,db_port):
    _,cutoff,symbol=lock_files(run)
    if symbol!="USD/CAD":
        raise ValueError("The existing continuous Compose service is USD/CAD only")
    os.environ["QUANTINTEL_RECOVERY_START"]=cutoff
    ensure_docker()
    compose=compose_files(root)
    # No rebuild or database volume deletion. Initial deployment explicitly
    # builds the current collector once before enabling automatic startup.
    subprocess.run(compose+["up","-d","db"],check=True,timeout=180)
    deadline=time.monotonic()+120
    while not available(compose+["exec","-T","db","pg_isready","-U","quantintel","-d","quantintel"]):
        if time.monotonic()>deadline:
            raise RuntimeError("Database did not become ready")
        time.sleep(3)
    password=subprocess.check_output(compose+["exec","-T","db","printenv","POSTGRES_PASSWORD"],
                                     stderr=subprocess.DEVNULL,timeout=10,text=True).rstrip("\r\n")
    if not password:
        raise ValueError("Database password unavailable")
    os.environ["DATABASE_URL"]=make_conninfo(host="127.0.0.1",port=db_port,dbname="quantintel",
                                             user="quantintel",password=password)
    # Verify host port and authenticated access before restarting the collector.
    with psycopg.connect(os.environ["DATABASE_URL"],connect_timeout=5) as conn:
        conn.execute("SELECT 1")
    subprocess.run(compose+["up","-d","--no-deps","collector"],check=True,timeout=180)


def supervise(root,run,db_port,directory):
    with lease(directory/"supervisor.lock"):
        if port_open(8765):
            raise RuntimeError("Dashboard already running; stop the manual dashboard first")
        prepare(root,run,db_port)
        commands={
            "dashboard":[sys.executable,"-m","quantintel.dashboard","--symbol","USD/CAD","--run",str(run),"--record"],
            "operations":[sys.executable,"-m","quantintel.operations","run","--symbol","USD/CAD","--run",str(run)],
        }
        children={}
        try:
            while True:
                for name,command in commands.items():
                    child=children.get(name)
                    if child is not None and child.poll() is None:
                        continue
                    if name=="dashboard" and port_open(8765):
                        LOG.warning("Dashboard port already in use; not starting a duplicate")
                        continue
                    # Child logs are local and contain no DSN or Telegram secrets.
                    with (directory/f"{name}-process.log").open("ab") as log:
                        children[name]=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
                    LOG.info("Started %s process",name)
                time.sleep(30)  # bounded restart rate
        finally:
            # Stop owned host processes only; leave collector and DB containers running.
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--db-port",type=int,default=5434)
    args=parser.parse_args()
    if os.name!="nt":
        parser.error("Local supervisor requires Windows; run operations directly on cloud hosts")
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    directory=home()
    directory.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
        handlers=[RotatingFileHandler(directory/"supervisor.log",maxBytes=1_000_000,backupCount=3,encoding="utf-8"),
                  logging.StreamHandler()])
    try:
        supervise(root,args.run.resolve(),args.db_port,directory)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        LOG.error("Supervisor stopped (%s); check Compose, port, Docker Desktop and original run",type(exc).__name__)
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
