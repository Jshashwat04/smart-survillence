# Fire and smoke detection

SentinelAI detects fire and smoke with a **separate model** from the one that
finds people and objects. The stock COCO model has no fire or smoke classes, so
this needs its own weights file.

## How it works

1. Once per `FIRE_CHECK_INTERVAL` seconds (default 1.0) per camera, the fire
   model looks at the newest frame. This is slow on purpose: fire changes over
   seconds, so it costs only a small share of CPU.
2. A **FireRule** (`app/ai/rules/fire_rule.py`) turns those noisy checks into a
   confirmed hazard. A hazard is confirmed when at least `*_MIN_HITS` of the last
   `*_WINDOW` checks saw it, spread over at least `*_MIN_SECONDS`. Smoke needs
   more evidence than fire because steam and fog look similar.
3. A confirmed hazard becomes a `FIRE` (CRITICAL) or `SMOKE` (HIGH) event, with
   a snapshot and an alert, through the normal event engine. The same hazard
   type stays quiet for `FIRE_EVENT_COOLDOWN` seconds on that camera.
4. If the fire box is at least 80% inside a detected phone, laptop, TV, monitor,
   or remote box, the event is recorded as `SCREEN_FIRE_SUSPECTED` (MEDIUM)
   instead of a confirmed `FIRE`. The dashboard shows a yellow manual-review
   warning and plays five short bells; it does not start the continuous fire
   siren for this event. If the full-frame object detections miss a device, the
   pipeline makes one additional object-detection pass on an expanded crop
   around the confirmed fire box.

Screen classification is a visual overlap heuristic, not proof that the fire
is on a display. A phone may be labeled `remote` by the general object detector,
so that class is also checked when its box contains the fire box. It still
depends on the detector recognizing the device; a real flame overlapping a
device box can also be classified as screen-suspected. In the shared phone
recording, the remote box fully covered the fire box at one sampled second, but
the phone was not recognized at most other sampled seconds. This improves that
case but does not guarantee screen-fire rejection or matchstick detection.

## Reviewing detections

New FIRE, SMOKE, and possible on-screen-fire alerts offer **Correct** and
**False alarm** feedback in the alarm banner and alert queue. The label is
stored locally with the event in SQLite. It is not sent to an external service,
and submitting feedback does not change model weights.

The default smoke rule is intentionally more conservative than fire:
confidence at least `SMOKE_CONFIDENCE_THRESHOLD` (0.70), at least 6 of 8
checks, spanning at least 6 seconds. This should suppress some weaker or brief
smoke false alarms, but persistent high-confidence chair/steam false alarms
can still pass, and weak real smoke may be missed. Use the feedback buttons on
each alert and include the actual chair/no-fire scene as a labelled negative
clip; the two shared recordings did not contain a clear chair-smoke example.
Keep certified smoke alarms in service.

Feedback is a review dataset, not online learning. A yes/no answer alone is
not enough to safely update a detector: gather representative positive and
hard-negative footage, curate bounding boxes, train a candidate offline, then
replay it against both fire and no-fire clips before promoting it.

If the weights file is missing, fire detection stays inactive and everything
else keeps working. `GET /api/system/health` shows `fire_model.loaded`.

## Getting weights

Put a YOLO detector trained on **fire** and **smoke** at
`models/fire_smoke.pt` (or change `FIRE_MODEL_PATH`). Class names must contain
`fire`/`flame` or `smoke` in any capitalization.

To train your own:

1. **Data.** Start with a public fire/smoke dataset (D-Fire is a common one;
   check its license and terms). Add frames from your own cameras, because
   angle and lighting matter. Add **hard negatives**: images with no hazard that
   look like one (steam, fog, lamps, headlights, orange clothing, sunsets,
   kitchens). They teach the model what to ignore and cut false alarms the most.
2. **Format.** YOLO format with a `data.yaml`:

   ```yaml
   path: /path/to/dataset
   train: images/train
   val: images/val
   names:
     0: fire
     1: smoke
   ```

   Split train/validation **by video or scene**, not by random frame, or the
   scores will look better than real life.
3. **Train** (a free Colab GPU is enough; CPU is very slow). Training saves a
   candidate under `runs/fire/train/weights/best.pt`; it never overwrites the
   live model automatically:

   ```
   cd backend
   python scripts/train_fire_model.py --data path/to/data.yaml
   ```

4. **Test the candidate** on saved footage before trusting or installing it:

   ```
   python scripts/replay_fire.py path/to/clip.mp4 --weights runs/fire/train/weights/best.pt --save annotated.mp4
   ```

   It prints a line for every confirmed event, using the video's own clock.
   Replay both real-fire positives and no-fire hard negatives. Only after
   checking the candidate's results should you manually copy it to
   `models/fire_smoke.pt` and restart the backend.
   Run it on clips with real fire, and on clips with steam and normal scenes,
   and count the misses and false alarms.

## Tuning (`.env`)

| Setting | Effect |
|---|---|
| `FIRE_CONFIDENCE_THRESHOLD` | Higher = fewer false alarms, more misses |
| `FIRE_MIN_HITS` / `FIRE_WINDOW` / `FIRE_MIN_SECONDS` | How much evidence confirms fire |
| `SMOKE_CONFIDENCE_THRESHOLD` | Minimum smoke confidence; higher can reduce false alarms but miss weak smoke |
| `SMOKE_MIN_HITS` / `SMOKE_WINDOW` / `SMOKE_MIN_SECONDS` | Same, for smoke |
| `FIRE_MIN_AREA_FRACTION` | Ignore tiny boxes (a candle across the room) |
| `FIRE_CHECK_INTERVAL` | Seconds between checks; lower reacts sooner, uses more CPU |
| `FIRE_EVENT_COOLDOWN` | Seconds before the same hazard can alert again |

## Limits

- This is a **review aid**, not a certified fire alarm. Keep real smoke
  detectors and an alarm system.
- Smoke is the hardest class: steam, fog, dust and bright lamps cause false
  alarms until you train on hard negatives from your own cameras.
- Night footage from infrared cameras needs training examples of its own.
- Ultralytics models use the AGPL-3.0 license; check it before distributing
  the system.

## Ideas for later

- Mask regions that always look like fire (a stove, a lamp).
- Require smoke to grow or rise over time.
- Send flagged snapshots to a second model for a second opinion.
