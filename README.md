# SentinelAI

Offline, real-time camera surveillance and detection for an office. SentinelAI
uses a FastAPI backend and a Vite/TypeScript dashboard, with OpenCV and
Ultralytics YOLO for detection.

> **Safety:** This is a review aid, not a certified fire or smoke alarm. Keep
> certified alarms in service. Inform people where cameras are used and handle
> recorded footage according to applicable privacy requirements.

## Features

- Live camera preview and event/alert dashboard
- Object detection and camera rules
- Optional fire and smoke detection with time-based confirmation
- Manual feedback on fire/smoke alerts; labels are stored locally and do not
  automatically retrain or replace the live model

## Requirements

- Python 3.10 or later
- Node.js and npm
- Model weights downloaded separately; they are intentionally not included in
  this repository

## Setup on Windows

From the project root, create and activate a Python environment, then install
the backend dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

Create your local settings file and set a unique secret key and secure account
password before using the app:

```powershell
Copy-Item backend\.env.example backend\.env
```

Never commit `backend\.env`. The example file contains defaults for local
development; replace them for any real deployment.

On a fresh database, the app seeds a default `admin` account with password
`admin123`. Change or remove that account before use, and never expose the app
to an untrusted network with default credentials.

Download the configured main YOLO model from `backend`:

```powershell
Set-Location backend
python scripts\download_model.py
```

The separate `models\fire_smoke.pt` weights are not included. Fire/smoke
detection remains optional until you obtain weights whose license and use
terms you have checked. See [docs/FIRE_DETECTION.md](docs/FIRE_DETECTION.md).

Start the backend from `backend`:

```powershell
python -m uvicorn app.main:app --reload
```

In another terminal, start the dashboard:

```powershell
Set-Location frontend-new
npm ci
npm run dev
```

Open the local Vite URL printed in the terminal. The API health endpoint is
`http://localhost:8000/api/system/health`.

## Tests and builds

Run backend tests from the project root:

```powershell
$env:PYTHONPATH = (Resolve-Path backend).Path
python -m pytest -q backend\tests
```

Build the frontend from `frontend-new`:

```powershell
npm ci
npm run build
```

Replay a video through the fire/smoke detector from `backend`:

```powershell
python scripts\replay_fire.py path\to\clip.mp4 --save path\to\annotated.mp4
```

## Data and model files

Local configuration, SQLite databases, footage, evidence, logs, trained model
weights, Python environments, and frontend build/dependency folders are ignored
by Git. Keep camera credentials and recorded footage private.

Ultralytics and model-weight licenses have their own terms. Check the licenses
of dependencies and any weights you download before redistribution or
deployment.
