"""Independent operational monitor: no market API calls, inference or outcome scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import getpass
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import sqlite3
import time
import tempfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler

import psycopg
from psycopg.rows import dict_row

from quantintel.backup import make_backup, lock_files
from quantintel.twelve_data import SYMBOLS, STEP, floor_time, market_open

UTC = timezone.utc
LOG = logging.getLogger(__name__)
TASKS = {"persistence":"Range persistence", "breakout":"Close breakout",
         "direction":"Upward first close break (conditional on breakout)"}


def now_utc():
    return datetime.now(UTC)


def home():
    default = Path(os.environ.get("LOCALAPPDATA", Path.home()/".local"/"state")) / "QuantIntel"
    return Path(os.environ.get("QUANTINTEL_OPS_HOME", default))


def age(now, value):
    return (now-value).total_seconds() if value is not None else None


def read_health(dsn, run, symbol):
    """One consistent read-only SQL transaction. Never join outcome tables."""
    with psycopg.connect(dsn, connect_timeout=5, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '10s'")
        now = conn.execute("SELECT clock_timestamp() AS now").fetchone()["now"]
        slot = floor_time(now)
        base = symbol.replace("/","")
        latest = conn.execute("""SELECT max(candle_time)+interval '5 minutes' AS latest
            FROM candles WHERE source='twelvedata' AND symbol=%s AND timeframe_minutes=5
              AND candle_time<%s""",(base,slot)).fetchone()["latest"]
        quality = conn.execute("""SELECT observed_at,report FROM twelve_data_quality
            WHERE symbol=%s AND kind='live' AND observed_at<=%s
            ORDER BY observed_at DESC,id DESC LIMIT 1""",(symbol,now)).fetchone()
        capture = conn.execute("""SELECT observed_at,status,reason FROM range_capture_state
            WHERE run_id=%s AND symbol=%s""",(run,symbol)).fetchone()
        budget = conn.execute("SELECT utc_day,daily_used,blocked FROM twelve_data_budget WHERE id=1").fetchone()
        cooldown = conn.execute("SELECT cooldown_until FROM twelve_data_rate_state WHERE id=1").fetchone()
        # Select only persisted, current estimates. No replay, no reconstructed decisions.
        forecasts = conn.execute("""SELECT id,task,decision_at,published_at,horizon_minutes,probability
            FROM range_prospective_forecasts WHERE run_id=%s AND symbol=%s
              AND decision_at >= %s AND decision_at <= %s
              AND published_at <= %s ORDER BY id""",(run,symbol,now-timedelta(seconds=120),slot,now)).fetchall()
        daily = conn.execute("""SELECT count(*) AS total FROM range_prospective_forecasts
            WHERE run_id=%s AND symbol=%s AND published_at>=%s AND published_at<=%s""",
            (run,symbol,now.replace(hour=0,minute=0,second=0,microsecond=0),now)).fetchone()["total"]
        recovery = conn.execute("""SELECT coalesce(sum(inserted_rows),0) AS total
            FROM range_recovery_attempts WHERE symbol=%s AND attempted_at>=%s AND attempted_at<=%s""",
            (symbol,now.replace(hour=0,minute=0,second=0,microsecond=0),now)).fetchone()["total"]
    return dict(now=now,latest=latest,quality=quality,capture=capture,budget=budget,cooldown=cooldown,
                forecasts=forecasts,daily=daily,recovery=recovery,market_open=market_open(slot-STEP))


def health_flags(data, daily_limit):
    now,slot=data["now"],floor_time(data["now"])
    opened=data["market_open"]
    # Do not alert before a new conventional session has had two closes.
    open_for_two_slots=opened and market_open(slot-2*STEP)
    latest_age=age(now,data["latest"])
    q=data["quality"] or {}
    capture=data["capture"] or {}
    report=q.get("report",{})
    current_quality=bool(q and slot<=q["observed_at"]<=now)
    budget=data["budget"] or {}
    same_day=budget.get("utc_day")==now.date()
    cooldown=(data["cooldown"] or {}).get("cooldown_until")
    return {
        "feed_overdue": open_for_two_slots and (latest_age is None or not 0<=latest_age<=360),
        "quality_blocked": opened and current_quality and report.get("ready_for_research") is not True,
        "recorder_stale": capture.get("observed_at") is None or not 0<=age(now,capture["observed_at"])<=120,
        "quota_blocked": bool(same_day and (budget.get("blocked") or budget.get("daily_used",0)>=daily_limit)),
        "quota_low": bool(same_day and budget.get("daily_used",0)>=max(0,daily_limit-32)),
        "provider_cooldown": bool(cooldown and cooldown>now),
    }


LABELS = {"database_unavailable":"Database health query unavailable",
          "feed_overdue":"Market feed overdue (>360 seconds during conventional FX session)",
          "quality_blocked":"Current live quality gate blocked",
          "recorder_stale":"Forecast recorder heartbeat missing or stale (>120 seconds)",
          "quota_blocked":"Shared provider credit budget blocked/exhausted",
          "quota_low":"Shared daily credits nearly exhausted",
          "provider_cooldown":"Provider cooldown active"}


@contextmanager
def lease(path):
    """One operations process per local state directory; OS releases lock on exit."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as handle:
        if path.stat().st_size==0:
            handle.write(b"0");handle.flush()
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


class State:
    def __init__(self, path):
        self.conn=sqlite3.connect(path, timeout=5)
        self.conn.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS notices (
            key TEXT PRIMARY KEY, created_at TEXT NOT NULL, status TEXT NOT NULL)""")
        self.conn.commit()

    def get(self,key,default=None):
        row=self.conn.execute("SELECT value FROM state WHERE key=?",(key,)).fetchone()
        return row[0] if row else default

    def set(self,key,value):
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO state VALUES (?,?)",(key,value))

    def claim(self,key,now):
        # Claim before external side effect; uncertainty never triggers resend.
        with self.conn:
            return self.conn.execute("INSERT OR IGNORE INTO notices VALUES (?,?,?)",
                                     (key,now.isoformat(),"claimed")).rowcount==1

    def finish(self,key,status):
        with self.conn:
            self.conn.execute("UPDATE notices SET status=? WHERE key=?",(status,key))

    def close(self):
        self.conn.close()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def telegram_call(token, method, values, request=None):
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+",token) or method not in ("sendMessage","getUpdates"):
        raise ValueError("Invalid Telegram configuration")
    req=Request("https://api.telegram.org/bot"+token+"/"+method,
                data=urlencode(values).encode(),method="POST")
    opener=request or build_opener(NoRedirect()).open
    try:
        with opener(req, timeout=10) as response:
            payload=json.loads(response.read(1024*1024))
        if payload.get("ok") is not True:
            raise RuntimeError("Telegram rejected request")
        return payload.get("result")
    except Exception:
        # HTTP errors may embed the secret-bearing URL. Never propagate them.
        raise RuntimeError("Telegram request failed") from None


def telegram_config(directory):
    path=directory/"telegram.json"
    token=os.environ.get("TELEGRAM_BOT_TOKEN")
    chat=os.environ.get("TELEGRAM_CHAT_ID")
    if token or chat:
        config={"token":token,"chat_id":chat}
    elif path.is_file():
        config=json.loads(path.read_text(encoding="utf-8"))
    else:
        return None
    if not isinstance(config.get("token"),str) or not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+",config["token"]) or not re.fullmatch(r"-?[0-9]+",str(config.get("chat_id"))):
        raise ValueError("Invalid Telegram credentials")
    return config


def configure(directory):
    token=getpass.getpass("Bot token (hidden): ").strip()
    # Requires the user to send /start to their own bot first.
    updates=telegram_call(token,"getUpdates",{"limit":100})
    chats={str(m["chat"]["id"]) for u in updates if (m:=u.get("message")) and m.get("chat",{}).get("type")=="private"}
    if not chats:
        raise ValueError("No private chat found; send /start to your bot first")
    print("Private chat IDs from bot updates:",", ".join(sorted(chats)))
    chat=input("Enter your own chat ID: ").strip()
    if chat not in chats:
        raise ValueError("Chat ID must be one of the returned private chats")
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"telegram.json"
    # Private per-user directory; POSIX permissions also enforced.
    fd,tmp=tempfile.mkstemp(prefix="telegram-",suffix=".tmp",dir=directory)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            json.dump({"token":token,"chat_id":chat},stream)
        Path(tmp).replace(path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print("Saved local Telegram configuration. Run telegram-test, then restart the monitor.")


def format_forecast(row,symbol):
    return (f"QuantIntel | {symbol} | Research estimate\n"
            f"{TASKS[row['task']]}: {row['probability']:.1%}\n"
            f"Horizon: {row['horizon_minutes']} minutes\n"
            f"Decision: {row['decision_at'].isoformat()}\n"
            f"Published: {row['published_at'].isoformat()}\n"
            f"Horizon end: {(row['decision_at']+timedelta(minutes=row['horizon_minutes'])).isoformat()}\n"
            "Independent Twelve Data research estimate only; not a trading signal or settlement probability.")


def deliver(state,key,message,now,config):
    if not state.claim(key,now):
        return
    LOG.info("%s",message.replace("\n"," | "))
    if config is None:
        state.finish(key,"local_only")
        return
    try:
        telegram_call(config["token"],"sendMessage",{"chat_id":config["chat_id"],"text":message})
    except RuntimeError:
        state.finish(key,"delivery_uncertain")
        LOG.warning("Telegram delivery failed or uncertain; not automatically resent")
    else:
        state.finish(key,"sent")


def transitions(state,scope,flags,now,config):
    for name,active in flags.items():
        key=f"{scope}:health:{name}"
        previous=state.get(key)
        value="1" if active else "0"
        if previous==value:
            continue
        state.set(key,value)
        if active or previous=="1":
            msg=f"QuantIntel | {'ALERT' if active else 'RECOVERED'} | {LABELS[name]}"
            deliver(state,f"{key}:{value}:{now.isoformat()}",msg,now,config)


def daily_message(data,run,symbol,limit):
    budget=data["budget"] or {}
    used=budget.get("daily_used",0) if budget.get("utc_day")==data["now"].date() else 0
    return (f"QuantIntel | {symbol} | UTC daily operations snapshot\nRun: {run}\n"
            f"As of: {data['now'].isoformat()}\n"
            f"Latest completed close: {data['latest']}\n"
            f"Recorded estimates today: {data['daily']}\nRecovered candles today: {data['recovery']}\n"
            f"Local API credits today: {used}/{limit}\n"
            "Counts only; no outcome scoring or performance assessment.")


def cycle(state,scope,run,symbol,dsn,config,daily_limit,activated,clock=now_utc,reader=read_health):
    try:
        data=reader(dsn,run,symbol)
    except Exception:
        transitions(state,scope,{"database_unavailable":True},clock(),config)
        return None
    now=data["now"]
    for row in data["forecasts"]:
        # Recheck wall clock before sending. A delayed poll must not resurface an old forecast.
        current=max(now,clock())
        if row["published_at"] >= activated and 0<=age(current,row["decision_at"])<=120:
            deliver(state,f"{scope}:forecast:{row['id']}",format_forecast(row,symbol),current,config)
    transitions(state,scope,{"database_unavailable":False,**health_flags(data,daily_limit)},now,config)
    # A UTC-day-to-date summary once, at/after 06:00 UTC (09:00 EAT).
    if now.hour>=6:
        deliver(state,f"{scope}:daily:{now.date()}",daily_message(data,run,symbol,daily_limit),now,config)
    return data


def setup_log(directory):
    directory.mkdir(parents=True,exist_ok=True)
    handler=RotatingFileHandler(directory/"operations.log",maxBytes=2_000_000,backupCount=3,encoding="utf-8")
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[handler,logging.StreamHandler()])


def monitor(args,directory,dsn):
    setup_log(directory)
    run=Path(args.run).resolve()
    _,_,symbol=lock_files(run)
    if symbol!=args.symbol:
        raise ValueError("Run symbol mismatch")
    config=telegram_config(directory)
    scope=f"{run.name}:{symbol}"
    daily_limit=int(os.getenv("TWELVE_DATA_DAILY_LIMIT","800"))
    with lease(directory/"operations.lock"):
        state=State(directory/"operations.sqlite")
        activated=now_utc() # No alert replay across startup.
        future=None
        backup_day=None
        next_attempt=activated
        executor=ThreadPoolExecutor(max_workers=1)
        LOG.info("Operations monitor started; Telegram %s; backups %s",
                 "enabled" if config else "disabled","disabled" if args.no_backup else "enabled")
        try:
            while True:
                data=cycle(state,scope,run.name,symbol,dsn,config,daily_limit,activated)
                now=now_utc()
                if future is not None and future.done():
                    try:
                        result=future.result()
                    except Exception as exc:
                        LOG.warning("Backup failed (%s); retry after 30 minutes",type(exc).__name__)
                        deliver(state,f"{scope}:backup-failed:{backup_day}","QuantIntel | ALERT | Daily backup failed; see operations.log",now,config)
                        next_attempt=now+timedelta(minutes=30)
                    else:
                        state.set(f"{scope}:backup_day",str(backup_day))
                        LOG.info("Backup verified: %s",result)
                    future=None
                if (not args.no_backup and data is not None and future is None and now>=next_attempt
                        and (now.hour>0 or now.minute>=30)
                        and state.get(f"{scope}:backup_day")!=str(now.date())):
                    backup_day=now.date()
                    future=executor.submit(make_backup,run,directory/"backups",dsn,args.backup_mode)
                time.sleep(args.interval)
        finally:
            executor.shutdown(wait=False,cancel_futures=True)
            state.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","status","telegram-configure","telegram-test"))
    parser.add_argument("--run",type=Path)
    parser.add_argument("--symbol",choices=SYMBOLS,default="USD/CAD")
    parser.add_argument("--interval",type=int,default=30)
    parser.add_argument("--no-backup",action="store_true")
    parser.add_argument("--backup-mode",choices=("docker","native"),default="docker")
    args=parser.parse_args()
    directory=home()
    try:
        if args.command=="telegram-configure":
            configure(directory)
        elif args.command=="telegram-test":
            config=telegram_config(directory)
            if config is None:
                raise ValueError("No Telegram configuration")
            telegram_call(config["token"],"sendMessage",{"chat_id":config["chat_id"],"text":"QuantIntel operational notification test. No market forecast."})
            print("Telegram accepted the test message.")
        else:
            if args.run is None or not 15<=args.interval<=300:
                raise ValueError("Explicit run and 15–300 second interval required")
            dsn=os.environ["DATABASE_URL"]
            if args.command=="run":
                monitor(args,directory,dsn)
            else:
                data=read_health(dsn,args.run.name,args.symbol)
                print(json.dumps({"as_of":data["now"],"latest_close":data["latest"],
                    "capture":data["capture"],"alerts":health_flags(data,int(os.getenv("TWELVE_DATA_DAILY_LIMIT","800"))),
                    "recorded_today":data["daily"],"recovered_today":data["recovery"]},default=str,indent=2))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        parser.exit(1,f"Operations stopped ({type(exc).__name__}); check local configuration, lock files, database and logs.\n")


if __name__=="__main__":
    main()
