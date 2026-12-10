# cyberpath – KI-Pfadfindung für Cyberpunk 2077

Ziel: Eine KI trainieren, die in Night City selbstständig von A nach B findet –
**Phase 1 mit dem Auto** (Rayfield Caliburn, das schnellste reguläre Auto, ~211 mph),
**Phase 2 zu Fuß**.

Der Ansatz ist „erst Simulator, dann Spiel“: Im echten Spiel zu trainieren ist langsam
(Echtzeit, ein einziges Spiel, Crashes kosten Minuten). Deshalb lernt die Policy zuerst
in einem schnellen 2D-Simulator und wird danach mit aufgezeichneten Fahrten aus dem
echten Spiel nachgeschärft. Damit das funktioniert, sehen Simulator und Spiel für die
Policy **exakt gleich aus** – derselbe Observation-Vektor, dieselbe Action.

```
                 ┌────────────────────────────┐
                 │  cyberpath/spec.py          │  gemeinsamer Vertrag:
                 │  Observation (33) / Action  │  build_observation(), Profile
                 └──────┬───────────────┬──────┘
        ┌───────────────▼──┐         ┌──▼──────────────────────────┐
        │ cyberpath/sim    │         │ cyberpath/game               │
        │ 2D-Stadt, A*,    │         │ CET-Mod (Lua) → telemetry    │
        │ Fahrphysik, Lidar│         │ → Python-Env → virt. Gamepad │
        └───────────────┬──┘         └──┬──────────────────────────┘
                 ┌──────▼───────────────▼──────┐
                 │ cyberpath/train             │
                 │ Pure-Pursuit-Baseline, BC,  │
                 │ PPO, Evaluation             │
                 └─────────────────────────────┘
```

![Simulator: Draufsicht mit Route (gelb) und Auto (rot)](docs/sim_preview.png)

*Simulator-Draufsicht: Straßen, die geplante Route (gelbe Wegpunkte) und das Auto (rot).*

## Was die Policy sieht und tut

| Teil | Inhalt |
|---|---|
| Observation (33 Werte) | Tempo, Richtung + Distanz zum nächsten Wegpunkt, die nächsten 5 Routen-Wegpunkte im Ego-Frame, Reststrecke, 16 Lidar-Strahlen (360°), letzte Action |
| Action (2 Werte) | `steer` (−1 rechts … +1 links), `accel` (−1 bremsen … +1 Vollgas) |

Die Aufgabe ist zweigeteilt: Die **globale Route** kommt von einem klassischen Planer
(A* auf einem Straßengraphen), die KI lernt das **lokale Fahren** entlang der Route –
Kurven anbremsen, auf der Straße bleiben, Hindernissen ausweichen. Das ist deutlich
robuster und schneller zu trainieren, als ein Netz die ganze Karte lernen zu lassen.

## Schnellstart (Simulator, läuft überall)

```bash
pip install -e ".[train,dev]"
python -m pytest -q                                   # Tests

# 1) Klassische Baseline messen
python -m cyberpath.train.evaluate --profile car --policy baseline --episodes 50

# 2) Behaviour Cloning als Warmstart (Experte = Baseline)
python -m cyberpath.train.bc --profile car --source expert --steps 50000 --epochs 20 --out runs/bc_car

# 3) PPO-Training (mit Warmstart)
python -m cyberpath.train.ppo --profile car --timesteps 300000 --n-envs 8 --out runs/ppo_car --init runs/bc_car/policy.zip

# 4) Ergebnis auswerten
python -m cyberpath.train.evaluate --profile car --policy runs/ppo_car/policy.zip --episodes 50
```

Zu Fuß: überall `--profile foot` einsetzen.

## Im echten Spiel

Siehe [docs/GAME_SETUP.md](docs/GAME_SETUP.md). Kurzfassung:

1. Cyber Engine Tweaks installieren, `mods/cyberpath_telemetry/` ins CET-Mod-Verzeichnis kopieren.
   Die Mod schreibt Position, Blickrichtung, Tempo, Wegpunkt und Lidar-Strahlen in eine Datei.
2. Selbst mit dem Caliburn fahren und aufzeichnen:
   `python -m cyberpath.game.record --telemetry <pfad>/telemetry.json --out recordings/session1.npz --graph-out recordings/graph.npz`
   Das liefert Trainingsdaten **und** baut nebenbei den Straßengraphen für A*.
3. Mit den Aufnahmen nachtrainieren: `python -m cyberpath.train.bc --source recordings/ ...`
4. Policy im Spiel fahren lassen: `python -m cyberpath.game.run_policy ...` (virtuelles Gamepad via ViGEm).

## Stand

Siehe [docs/STATUS.md](docs/STATUS.md) für den aktuellen Stand, gemessene Ergebnisse
und die nächsten Schritte.

## Hinweis

Cyberpunk 2077 ist ein Einzelspieler-Spiel; die Mod liest nur Spielzustand aus und
die Steuerung läuft über ein virtuelles Gamepad. Bitte nicht in Online-/Multiplayer-Spielen
mit Anti-Cheat einsetzen.
