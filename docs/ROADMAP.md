# SentinelAI roadmap (own-office deployment)

Goal order: fire/smoke first, then office rules, aggression, theft.
Target: your own office. Test machine: HP laptop. Deployment machine: Intel Core Ultra 7 device.

## Step 1: Prove fire/smoke detection (now)
- Test `models/fire_smoke.pt` on fire clips and no-fire clips with `scripts/replay_fire.py`.
- Record misses and false alarms; tune `FIRE_CONFIDENCE_THRESHOLD`, `FIRE_MIN_HITS`, `FIRE_MIN_AREA_FRACTION`.
- Done when: real fire clips are caught within a few seconds and your normal office scenes give no alarms.

## Step 2: Make alerts impossible to miss
- Loud sound and flashing banner on the dashboard for FIRE and SMOKE.
- A phone message (Telegram is the simplest and free) so alerts reach you away from the screen.
- Done when: a test fire clip in front of the camera makes your phone buzz.

## Step 3: Collect your own office footage
- Record 30-60 minutes of normal office use, at different times of day (morning light, evening, lights off).
- Collect no-fire look-alikes seen in your office: steam, kettle, screens, orange items, sunlight.
- Done when: you have a folder of clips to replay, plus a few that caused false alarms.

## Step 4: Train a fire/smoke model for your office
- Fine-tune on a free Colab GPU with `scripts/train_fire_model.py`: D-Fire plus your own frames, including no-fire frames.
- Compare against the current model using the same test clips (`replay_fire.py`).
- Done when: fewer false alarms and no new misses on your clips.

## Step 5: Run it fast on the Core Ultra 7 machine
- Export models to OpenVINO and use the Intel GPU/NPU instead of the CPU.
- Target: smooth 1080p stream, detection at 10+ checks per second for people, fire check every second.
- Done when: it runs for several hours without lag or crashes.

## Step 6: Office rules
- Zones: restricted areas, after-hours presence, server-room or cash-drawer areas.
- Rules from your list: someone standing on a desk or climbing, using pose estimation.
- Done when: each rule has a test clip that triggers it and a normal clip that does not.

## Step 7: Aggression, then theft
- These are harder and need many labeled clips from real situations. Start with simple signs (fast arm movement, people very close, falling).
- Keep a person as the final judge: alerts save a short clip for review rather than accusing anyone.

## Before real use
- Tell staff cameras and AI analysis are in use (India's DPDP Act), and decide how long clips are kept.
- Keep real smoke detectors and a fire alarm. This system is an extra layer.
- Change default logins and keep the camera/RTSP credentials private.
