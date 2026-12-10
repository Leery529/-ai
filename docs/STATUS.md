# Stand des Projekts

Stand: 10.12.2026, Ende der ersten Arbeitssitzung.

## Was fertig ist

| Baustein | Zustand | Getestet |
|---|---|---|
| Gemeinsamer Vertrag (`cyberpath/spec.py`) | fertig | 6 Tests |
| Simulator (`cyberpath/sim/`) | fertig | 10 Tests, ca. 5 400 Schritte/s |
| Training (`cyberpath/train/`) | fertig | 9 Tests |
| Spiel-Bridge Python (`cyberpath/game/`) | fertig, **nur mit simulierter Telemetrie getestet** | 7 Tests |
| Telemetrie-Mod (`mods/cyberpath_telemetry/init.lua`) | geschrieben, **nie im Spiel gelaufen** | Lua-Syntaxprüfung; API-Aufrufe größtenteils gegen CET-Quelltext und Spielskripte belegt |

## Gemessene Ergebnisse im Simulator

Jeweils 100 Testrouten in neu erzeugten Städten (Seed 1000, im Training nicht gesehen).
„Unfall“ heißt: von der Straße abgekommen.

| Policy | Ziel erreicht | Unfall | Ø Tempo | Ø Fahrzeit |
|---|---|---|---|---|
| Auto – Baseline (Pure Pursuit) | 95 % | 5 % | 30.8 m/s | 32 s |
| Auto – BC (80 000 Experten-Schritte, 30 Epochen) | 92 % | 8 % | 30.8 m/s | 32 s |
| Auto – PPO (BC-Warmstart + 450 000 Schritte) | 95 % | 5 % | 34.5 m/s | 28 s |
| Zu Fuß – Baseline | 100 % | 0 % | 6.8 m/s | 39 s |
| Zu Fuß – BC (40 000 Experten-Schritte) | 100 % | 0 % | 6.8 m/s | 39 s |

- **PPO erreicht dieselbe Erfolgsquote wie die Baseline (95 %) und ist dabei etwa 12 %
  schneller** (34,5 statt 30,8 m/s). Zuverlässiger als die Baseline ist es noch nicht.
- Während des Trainings schwankte die Erfolgsquote zwischen 70 % und 90 % (je 10 Routen),
  ohne klaren Aufwärtstrend – der Lauf war mit rund 4 Minuten Rechenzeit sehr kurz.
- Zu Fuß ist die flache 2D-Aufgabe deutlich leichter: Die BC-Policy erreicht alle 100 Ziele
  bei Ø 6,8 m/s (Maximum 7).

Die trainierten Netze liegen in `models/` (`ppo_car.zip`, `bc_car.zip`, `bc_foot.zip`) und
lassen sich direkt auswerten:
`python -m cyberpath.train.evaluate --profile car --policy models/ppo_car.zip --episodes 100 --seed 1000`

Die Baseline ist ein klassischer Regler (Pure Pursuit) ohne Lernen. Sie dient als
Messlatte und als „Experte“, von dem das Netz per Behaviour Cloning (BC) vorlernt.

## Bekannte Grenzen

1. **Das Auto fährt im Schnitt nur ~30 m/s, obwohl der Caliburn 94 m/s schafft.**
   Die Policy sieht 5 Wegpunkte im Abstand von 15 m, also nur etwa 75 m voraus. Bei
   Vollgas reicht das nicht zum Anbremsen einer Kurve, deshalb bleibt sie vorsichtig.
   Abhilfe: mehr oder weiter gestreckte Wegpunkte in `spec.py` (z. B. Abstand, der mit
   dem Tempo wächst). Das ändert den Observation-Vektor, also danach neu trainieren.
2. **Der Simulator kennt keinen Verkehr, keine Fußgänger, keine Hindernisse** – nur
   Straßenränder. Die Fahrphysik ist ein einfaches Fahrradmodell ohne Driften.
3. **Die Mod ist ungetestet.** Welche Spiel-API-Aufrufe belegt sind und welche nicht,
   steht in [GAME_SETUP.md](GAME_SETUP.md), Abschnitt 7, und als Kommentar im Lua-Code.
4. **Aktionen aus aufgezeichneten Fahrten sind geschätzt.** Der Recorder rechnet Lenkung
   und Gas aus der Bewegung zurück, statt das Gamepad mitzulesen (optional per `--xinput`).
5. **Zu Fuß** existiert als Profil in Simulator und Bridge, ist aber eine flache
   2D-Welt: kein Springen, keine Treppen, keine Innenräume.

## Nächste Schritte

1. Mod im Spiel laden und `telemetry.json` prüfen (Anleitung: [GAME_SETUP.md](GAME_SETUP.md)).
   Das ist der wichtigste offene Punkt – alles Weitere im Spiel hängt daran.
2. 20–30 Minuten mit dem Caliburn fahren und aufzeichnen; daraus entstehen
   Trainingsdaten und der Straßengraph für A*.
3. Sichtweite erhöhen (Grenze 1) und länger trainieren.
4. Simulator-Physik an die Aufnahmen anpassen (Beschleunigung, Bremsweg, Kurvengrip),
   Verkehr als bewegliche Hindernisse ergänzen.
5. Policy im Spiel fahren lassen, zuerst mit `--dry-run`, dann langsam.
6. Phase 2 zu Fuß: Höheninformation und Sprung/Klettern in Observation und Action aufnehmen.
