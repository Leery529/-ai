# Cyberpunk 2077 anbinden (Spiel-Bridge)

Diese Anleitung verbindet die im Simulator trainierten Policies mit dem echten Spiel
(Cyberpunk 2077, PC, Patch 2.x). Wir lesen **keine Pixel**: Die Position, Blickrichtung,
Geschwindigkeit usw. kommen per Telemetrie aus einem Cyber-Engine-Tweaks-Mod, gesteuert
wird über ein virtuelles Xbox-Gamepad.

```
Spiel --(CET-Mod: telemetry.json)--> cyberpath.game.telemetry --> spec.build_observation --> Policy
Policy --(Action [steer, accel])--> cyberpath.game.controls.VirtualGamepad --> Spiel
```

## 1. Voraussetzungen installieren (Windows)

1. **Cyber Engine Tweaks (CET)** passend zur Spielversion installieren
   (Nexus Mods / GitHub „maximegmd/CyberEngineTweaks“). Beim ersten Start eine Taste
   für das CET-Overlay festlegen.
2. **Mod kopieren:** den Ordner `mods/cyberpath_telemetry/` aus diesem Repo nach
   `Cyberpunk 2077/bin/x64/plugins/cyber_engine_tweaks/mods/cyberpath_telemetry/`
   kopieren (es muss dort `init.lua` liegen).
3. **ViGEmBus** installieren (Treiber für virtuelle Gamepads, GitHub „ViGEm/ViGEmBus“),
   danach in der Python-Umgebung: `pip install vgamepad numpy gymnasium`
   (für trainierte Policies zusätzlich `stable-baselines3`).
4. Optional zum Mitschneiden echter Pad-Eingaben: `pip install inputs`.

## 2. Spiel-Einstellungen

* Fenster- oder randloser Vollbildmodus (damit man zur Konsole wechseln kann).
* Spiel soll im Hintergrund weiterlaufen bzw. Fokus behalten: das virtuelle Pad wirkt
  nur, solange das Spiel Eingaben annimmt – Spiel im Vordergrund lassen und die
  Konsole auf einem zweiten Monitor bedienen.
* Eine feste Kamera ist **nicht** nötig (wir nutzen Telemetrie, keine Bilder).
* Controller-Eingabe in den Spieleinstellungen erlaubt lassen; Lenk-Totzone möglichst klein.
* Fahrzeugkamera egal; Verkehrsdichte für erste Tests ggf. niedrig.

## 3. Telemetrie prüfen

Spiel starten, Spielstand laden, CET-Overlay öffnen. Das Fenster **„CyberPath Telemetry“**
zeigt Status (`driving` / `on foot` / `invalid: …`), Frame-Zähler und Fehler.
Die Datei liegt dann unter
`…/mods/cyberpath_telemetry/telemetry.json`. Test in Python:

```python
from cyberpath.game.telemetry import TelemetryReader
r = TelemetryReader(r"C:\...\mods\cyberpath_telemetry\telemetry.json")
print(r.read())
```

Ins Auto (Rayfield Caliburn) steigen, nach Norden fahren: `yaw` muss ~1.57 (pi/2) sein,
nach Osten ~0. `forward_speed` muss beim Vorwärtsfahren positiv sein.

**Ziel:** Der Mod versucht, den getrackten Kartenmarker zu lesen (nicht verifiziert,
siehe unten). Zuverlässiger Fallback: zum Zielort fahren, im Overlay
„set goal = current position“ drücken, dann zurück zum Start – oder das Ziel per
`--goal x y` übergeben.

## 4. Fahrten aufnehmen (Behaviour Cloning + Straßengraph)

Mit dem Caliburn selbst fahren und aufzeichnen:

```
python -m cyberpath.game.record --telemetry "C:\...\cyberpath_telemetry\telemetry.json" ^
    --out recordings/session1.npz --profile car --graph-out recordings/roads.json
```

Beenden mit **Strg+C**, dann wird gespeichert. Es entstehen `obs` (N,33), `act` (N,2),
`pos` (N,2), `t` (N,) – das Format des Behaviour-Cloning-Loaders. Die Action-Labels werden
**näherungsweise** per inverser Dynamik aus der Telemetrie geschätzt (Lenkung aus Gierrate
und Geschwindigkeit per Fahrradmodell, Gas/Bremse aus der Beschleunigung). Mit `--xinput`
werden stattdessen die echten Pad-Eingaben gelesen (optional, Paket `inputs`).
Jede Aufnahme erweitert den Straßengraphen `roads.json`; je mehr Straßen man abfährt,
desto besser kann die Bridge Routen per A* planen (sonst: gerade Linie zum Ziel).

## 5. Policy im Spiel fahren lassen

```
python -m cyberpath.game.run_policy --telemetry "C:\...\telemetry.json" ^
    --policy runs/car/policy.zip --profile car --graph recordings/roads.json
python -m cyberpath.game.run_policy --telemetry "..." --policy baseline --goal -1200 350
```

`--dry-run` gibt die Actions nur aus, ohne Gamepad. Vorher im Auto sitzen und das
Spielfenster in den Vordergrund holen.

## 6. Sicherheit

* **Not-Aus:** In der Konsole **Strg+C** – alle virtuellen Eingaben werden losgelassen.
  Auch bei Ziel erreicht, Timeout oder veralteter Telemetrie lässt die Bridge los.
* Erst mit `--dry-run`, dann auf leeren Straßen / Badlands testen, niedrige Ziele.
* Nur Einzelspieler; vorher Spielstand sichern.

## 7. Was im echten Spiel noch geprüft werden muss (UNVERIFIED)

In `init.lua` sind unsichere Aufrufe mit `-- UNVERIFIED:` markiert und in `pcall` gekapselt
(Fehler erscheinen im Overlay):

* Inzwischen anhand von Quellen geprüft (`-- VERIFIED (source: …)` in `init.lua`):
  `Game.GetMountedVehicle(player)`, `GetWorldPosition/GetWorldForward`, `GetRecordID` +
  `TDBID.ToStringDEBUG`, die Event-Namen (`onInit`, `onUpdate`, `onDraw`, `onOverlayOpen/Close`,
  `onShutdown`), `io.open` im Mod-Ordner, sowie der Raycast
  `SyncRaycastByCollisionGroup(from, to, Gruppe, staticOnly, dynamicOnly)` → `(Bool, TraceResult)`
  mit `.position`; gültige Gruppen u. a. `Static`, `Vehicle`, `Dynamic`, `Terrain`, `Water`,
  `PlayerBlocker`. Trotzdem noch nie im Spiel gelaufen.
* Korrigiert: Fahrzeugname nutzt `GetDisplayName()` direkt (liefert schon einen String);
  Quest-Ziel jetzt über `GetQuestMappinPositionsByObjective(hash)` (nächster Punkt);
  das erfundene `GetCustomMappinPosition` wurde ersetzt.
* `vehicle:GetCurrentSpeed()` – existiert, ist vorzeichenbehaftet (Spielskripte nehmen `AbsF`);
  **Einheit (m/s?) weiterhin unbestätigt** – zur Kontrolle schreibt der Mod zusätzlich `vel`.
* Selbst gesetzter Karten-Wegpunkt über `GetMappin(GetManuallyTrackedMappinID())` –
  **unverifiziert**, braucht vermutlich den Mod Codeware; Fallback ist das manuelle Ziel.
* Annahme Koordinaten: Spiel x = Osten, y = Norden, z = oben (= unsere Welt-Konvention).
* Lenkrichtung des Pads: Stick nach links (negatives x) = links lenken.
* Ob die Caliburn-Physik zu den Sim-Parametern (`spec.CALIBURN`) passt – ggf. Profil anpassen.

## 8. Später: zu Fuß

Profil `foot` (`spec.ON_FOOT`): rechter Stick X = Drehen, linker Stick Y = Lauftempo,
Sprint (L3) ab accel > 0.8. Telemetrie funktioniert ohne Fahrzeug automatisch
(Spielerposition, Geschwindigkeit aus Positionsdifferenz, Lidar mit 25 m). Aufnahme mit
`--profile foot`. Die Kamera bestimmt beim Laufen die Richtung; ob die Spielfigur-
Vorwärtsrichtung (`GetWorldForward`) der Kamera schnell genug folgt, muss getestet werden.
