# Phase 7.8 — Operations, notifications and recovery readiness

This is an independent operations layer. It does not train or register
models, compute outcomes, change publication gates, place orders, call
Twelve Data, or change the original Phase 7.5 implementation digest.
The existing collector and dashboard recorder remain the sole producers
of market observations and prospective research estimates.

## Upgrade the Windows installation

From the existing project root:

```powershell
cd C:\Projects\QuantIntel
git pull --ff-only origin main
$run = ".\artifacts\ranges\20261223T170426Z-f4bb36ca"
$pw = docker compose exec -T db printenv POSTGRES_PASSWORD
$encoded = [uri]::EscapeDataString($pw)
$env:DATABASE_URL = "postgresql://quantintel:${encoded}@127.0.0.1:5434/quantintel"
Remove-Variable pw,encoded
.\.venv\Scripts\python.exe -m quantintel.operations status --run $run
```

Use the actual **original** locked run if its name differs. Keep the same
virtual environment; do not pip-upgrade or retrain to start operations.
Phase 7.8 does not require a schema migration or a new collector image
if the Phase 7.7.1 collector is already running. The status command is
read-only. Its capture status of WAIT is normal unless another health
check indicates failure. All diagnostics use actual ledger timestamps.

## Optional Telegram setup

Create your own bot using Telegram's official BotFather, then send
`/start` to that bot from your own private chat. See the official
[Bot API](https://core.telegram.org/bots/api) and
[BotFather guide](https://core.telegram.org/bots/tutorial).
In your existing host PowerShell session:

```powershell
.\.venv\Scripts\python.exe -m quantintel.operations telegram-configure
.\.venv\Scripts\python.exe -m quantintel.operations telegram-test
```

The configurator prompts for the bot token without echoing it, reads
the bot's available private chat IDs through getUpdates, then requires
you to select your own chat ID. If the list is empty, ensure you sent
`/start` and that the bot has no competing updates consumer/webhook.
Alternatively set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID privately in
the process environment on a cloud host. Do not put the token in a
command argument, repository, shared screenshot or chat. Configuration
is stored in your per-user local operations directory, not the project's
tracked files. On Windows its file permissions inherit the selected
directory's ACL; keep that directory private. On POSIX the credential
file is created with owner-only permissions.

The test sends one explicit non-forecast message. Telegram acceptance
does not prove that a phone displayed or read it. Without valid
configuration the monitor works locally (a malformed credential file
fails startup, rather than silently using it). Configuring Telegram
does not require credits from Twelve Data or an LLM/AI API.

## Run the monitor while the existing dashboard is running

Use a separate terminal with the host database URL configured as above:

```powershell
.\.venv\Scripts\python.exe -m quantintel.operations run --run $run
```

The monitor reads the latest database close, live collector quality,
shared credit ledger, recorder heartbeat, recovery counts and committed
forecast rows every 30 seconds by default. It is separate from the
dashboard. Without Telegram it writes local diagnostics. It does not
send or log forecasts that were never recorded. It ignores old forecast
rows, requires publication after monitor startup, checks that the
decision is at most 120 seconds old at dispatch, and never reconstructs
missed forecasts. Each research estimate is its own notice including
task, decision, publication time, horizon and independent probability.
Telegram delivery latency is not controlled by QuantIntel.

Health notices are emitted on condition changes (database unavailable,
overdue feed, blocked current quality, stale recorder heartbeat,
quota low/blocked, provider cooldown). An ordinary WAIT with fresh data
and a healthy recorder is not an outage. FX calendar closures are
excluded from feed/quality alarms; condition recovery may also mean
the relevant session ended. The monitor issues a UTC-day-to-date
summary once per day at or after 06:00 UTC (09:00 EAT); if started
later, it sends that day's snapshot at startup. This is a count
summary, not an accuracy/profit report.

Durable SQLite state, owned by one monitor per state directory, prevents
duplicate notices across ordinary restarts. Delivery is claimed before
sending (or local logging); a failed/ambiguous network delivery is
recorded as `delivery_uncertain` and not automatically retried to avoid
duplicate alerts. A crash after claiming may lose a notice.
It is not guaranteed exactly-once delivery. All local monitoring and
forecast recording continue independently of notification failures.
The monitor makes no Telegram calls without explicit configuration.

## Daily database and frozen model backups

The monitor runs a backup in a background thread once per UTC day at or
after **00:30 UTC (03:30 EAT)**, provided the database is available.
The first start after that time attempts a catch-up backup. Failure is
logged and notified (if configured); another attempt is allowed after
30 minutes. It does not stall the market monitor. Use `--no-backup` when
running a separate external backup scheduler.

The default Windows Docker backup uses the existing database container's
`pg_dump -Fc`. Python streams the binary directly, avoiding PowerShell
text encoding corruption. The archive is checked using `pg_restore
--list` and decoded using `pg_restore --file=-` without executing SQL.
A successful backup directory contains:

- `database.dump`: logical snapshot of the full quantintel database,
  including original candles, quotas and prospective ledgers;
- `original-run/<original-run-name>/range_report.json` plus each locked
  task's original manifest and checksum-verified model;
- `manifest.json`: timestamp, original run, cutoff and per-file SHA-256.

This preserves runtime lock files, not all historical development reports
or the entire Python environment. Keep a separate copy of the original
artifact directory, lock-compatible environment/version record, and
repository revision. Database/forecast contents are private. Backups
do not contain the Telegram token, the .env file, or the notification
SQLite state. Keep the latter separately if migrating notification
deduplication; the monitor also suppresses pre-start forecasts.

Default state/log/backup location on Windows:

```powershell
explorer "$env:LOCALAPPDATA\QuantIntel"
```

If you set QUANTINTEL_OPS_HOME, use that directory instead. A backup
remains marked partial until successful verification and atomic
directory rename. Termination during a backup may leave a .partial-*
directory; never treat it as a completed backup. A restart between
backup completion and state update can create a second same-day copy.
No completed backups are automatically deleted. Monitor free disk
space and copy verified backups to a separate encrypted location or
drive; this local copy alone is not disaster recovery.

To perform an explicit backup without waiting for the scheduled time:

```powershell
.\.venv\Scripts\python.exe -m quantintel.backup --run $run --destination "$env:LOCALAPPDATA\QuantIntel\backups"
```

Archive decoding is not a full restore test. Periodically test a restore
into a **separate empty database**, not the ongoing research database.
Do not restore over the original locked history while validation is active.
See PostgreSQL's [pg_dump](https://www.postgresql.org/docs/current/app-pgdump.html)
and [pg_restore](https://www.postgresql.org/docs/current/app-pgrestore.html).

## Start automatically at Windows user logon

The supervisor is opt-in and runs under your current user in the
interactive session, not as a system service before logon. It starts
Docker Desktop if needed, waits for the database, verifies authenticated
localhost connectivity, starts the existing collector with the original
continuous Compose overlay and the cutoff from the frozen lock, then
starts and supervises dashboard/recorder and operations processes.
It restarts exited host children at bounded intervals. It does not
remove database volumes, kill unrelated processes, or upgrade/rebuild
images at each logon. Docker restart policies remain responsible for
containers; a mid-session Docker outage is alerted rather than forcibly
restarting the desktop.

First stop the manual dashboard and manual operations monitor using
Ctrl+C in their windows. Leave Docker Desktop and the existing database
and collector running. Test manually:

```powershell
.\.venv\Scripts\python.exe -m quantintel.local_supervisor --run $run
```

Open http://127.0.0.1:8765 and confirm recorder/data health. Stop the
test supervisor using Ctrl+C, then register the scheduled task:

```powershell
.\scripts\install-local-task.ps1 -Run $run -StartNow
Get-ScheduledTask -TaskName "QuantIntel Local Research"
```

The script uses the existing lock-compatible Python executable and the
actual original run path. It refuses to overwrite an existing task
unless you explicitly pass -Replace after stopping it. Do not change
the organization's execution policies if a script is blocked; use an
authorized local installation. The supervisor refuses an occupied
dashboard port on startup instead of stopping an unrelated service.
For other installation paths or database ports pass -DbPort as needed.
Local Compose overrides must preserve the private database binding.

From Task Scheduler, stop/disable the task if you want manual operation:

```powershell
Stop-ScheduledTask -TaskName "QuantIntel Local Research"
Disable-ScheduledTask -TaskName "QuantIntel Local Research"
```

Stopping the task does not stop or delete running database/collector
containers. If a hard task termination leaves child processes running,
stop only the QuantIntel processes you own before restarting the task.
The single-instance operations lock and dashboard port prevent normal
duplicate startup. No Windows power settings are changed; the computer
must remain awake and the user logged in. Sleep, sign-out and shutdown
can interrupt collection and actual prospective publications.

Inspect `operations.log` (rotating), `supervisor.log` (rotating), and
host child process logs in the operations directory. Child process logs
append; review their disk usage periodically. The Task Scheduler setup
follows the [Microsoft ScheduledTasks module](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/).
It requires no elevation under ordinary per-user task permissions.

## Eventual cloud migration

Use the same original database/history and frozen run files and the
same ML versions. Transfer a verified backup securely and validate it
with an isolated restore drill. Provision PostgreSQL privately and
supply DATABASE_URL through the target service's private configuration.
Run the existing continuous collector with the original cutoff, the
existing dashboard recorder for the original run, and a separate
operations process:

```bash
export QUANTINTEL_OPS_HOME=/private/persistent/quantintel-ops
python -m quantintel.operations run --run artifacts/ranges/20261223T170426Z-f4bb36ca --backup-mode native
```

The native mode uses matching PostgreSQL client tools and the supplied
DATABASE_URL (explicit passwords are moved into libpq's environment,
not command arguments); Docker mode targets the local Compose quantintel
database. Keep the state directory on persistent private storage.
Use your chosen cloud service manager to supervise the three processes,
without running the old and new collectors simultaneously against the
same key. Disable local notification monitoring before starting the
cloud monitor, or migrate its private SQLite state for continuity.
Do not expose PostgreSQL or the dashboard publicly; use private access
or an authenticated gateway. No cloud provider account is needed for
the current Windows setup.
