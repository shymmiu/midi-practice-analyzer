# Hardware Side Note: Adding a DIN-5 MIDI OUT Tap to a Yamaha b1 Silent (SI)

> **Optional hardware companion note.** `midi-practice-analyzer` works out of the box with any standard `.mid` file or USB-MIDI controller. This note documents a non-destructive, reversible hardware tap for acoustic upright pianos equipped with an older Silent module that lacks a factory MIDI OUT port.

> **Safety & warranty disclaimer:** Opening the Silent control box and building/connecting a custom harness voids any remaining manufacturer warranty and risks damaging the board if miswired. Always power off and unplug the piano before disconnecting harnesses, and verify pinout and `+5V` / `DGND` polarity with a multimeter before applying power.

---

## Context

The **Yamaha b1 Silent** (SI system, `AM-GXY11` main board) uses an internal 5-pin optical-sensor harness carrying TTL-level serial MIDI data between the key/pedal sensor strip and the Silent tone module. Because that internal link already speaks standard MIDI serial framing, you can tap a clean MIDI OUT port without replacing the Silent unit.

### Internal 5-Pin Sensor Harness Pinout

| Pin | Signal | Role |
| :-: | --- | --- |
| 1 | `Test` | Factory test line |
| 2 | `TX` | TTL serial MIDI stream from key/pedal sensors to Silent module |
| 3 | `RX` | Return line from Silent module |
| 4 | `DGND` | Digital ground |
| 5 | `+5V` | Regulated 5 V logic supply |

---

## Non-Destructive Y-Bridge & Conditioning Circuit

To keep the modification fully reversible and leave the internal Silent module operating normally, insert an inline Y-bridge (`JFromPiano` → conditioning board → `JToPiano`) rather than cutting factory wires:

- **Inline passthrough:** `Test` (pin 1), `RX` (pin 3), `DGND` (pin 4), and `+5V` (pin 5) pass straight through from `JFromPiano` to `JToPiano`.
- **Conditioning IC:** One **`SN74LS14`** Schmitt-trigger hex inverter powered from the harness (`VCC` pin 14 = `+5V`, `GND` pin 7 = `DGND`, plus a standard 100 nF decoupling capacitor across pins 14 and 7).
- **Signal routing:**
  - `JFromPiano` pin 2 (`TX`) feeds the inputs of **`U1:1`**, **`U1:2`**, **`U1:4`**, **`U1:5`**, and **`U1:6`** directly.
  - **`U1:2 → U1:3`** forms a non-inverting passthrough buffer (double inversion) returning to `JToPiano` pin 2, keeping the internal Yamaha Silent module cleanly driven without loading the sensor bus.
  - **`U1:1`**, **`U1:4`**, **`U1:5`**, and **`U1:6`** each provide a single-inverted output through **`220 Ω`** series resistors (`R1`–`R4`) to `MidiOut1`–`MidiOut4`. When feeding a single USB-MIDI interface, only **`MidiOut1`** (via `U1:1` + `R1`) needs to be populated on a chassis-mounted female DIN-5 jack.

```text
JFromPiano (5-pin)                           JToPiano (5-pin)
  1 Test  ────────────────────────────────────── 1 Test
  3 RX    ────────────────────────────────────── 3 RX
  4 DGND  ──────────────────┬─────────────────── 4 DGND  (U1 pin 7 GND)
  5 +5V   ──────────────────┼─────────────────── 5 +5V   (U1 pin 14 VCC)
                            │
  2 TX ───┬─▶ [U1:2] ─▶ [U1:3] ───────────────── 2 TX    (double-inverted passthrough)
          ├─▶ [U1:1] ─▶ R1 (220 Ω) ─▶ MidiOut1 (DIN-5)   (populate for 1 USB-MIDI adapter)
          ├─▶ [U1:4] ─▶ R2 (220 Ω) ─▶ MidiOut2 (optional)
          ├─▶ [U1:5] ─▶ R3 (220 Ω) ─▶ MidiOut3 (optional)
          └─▶ [U1:6] ─▶ R4 (220 Ω) ─▶ MidiOut4 (optional)
```

---

## Electrical-Spec Caveat

- **Ground-referenced loop vs. MIDI 1.0 spec:** The original community schematic ties the DIN-5 reference pin to `DGND` and leaves shield pin 2 unconnected. That ground-referenced current loop works reliably in practice with optocoupled USB-MIDI inputs, though the full MIDI 1.0 electrical specification recommends sourcing `+5V` through a second `220 Ω` resistor on DIN-5 pin 4 (with the inverted TX signal through `220 Ω` on pin 5) and tying shield pin 2 to ground at the transmitter.
- **Logic family choice:** A CMOS Schmitt-trigger hex inverter such as **`74HC14`** or **`74HCT14`** (pin-compatible with `SN74LS14`) provides stronger rail-to-rail high-level drive and lower quiescent current than bipolar TTL `SN74LS14` if you are building a fresh board.

### DIN-5 Female Socket Pinout (Face View, Looking Into Jack)

Standard DIN-5 MIDI jacks use a **non-sequential** arc numbering (`1 - 4 - 2 - 5 - 3` left-to-right when viewed from the mating face):

```text
          ___
       .-'   '-.
      /  1   3  \
     |  4     5  |     2 = Shield / GND (bottom center)
      \    2    /      4 = Current source (+5V via 220 Ω, or ref)
       '-.   .-'       5 = Current sink (inverted TX via 220 Ω)
          '''          1, 3 = Unused (NC)
```

### Pre-Solder Idle-Polarity Check

Before wiring the buffer or plugging in a USB-MIDI interface:
1. With the piano powered **on** and **no keys pressed**, measure DC voltage between harness pin 4 (`DGND`, black probe) and pin 5 (`+5V`, red probe) — expect a steady **`+4.75 V` to `+5.25 V`**.
2. Measure DC voltage between pin 4 (`DGND`) and pin 2 (`TX`) at idle — MIDI idle state (mark) should sit steady near **`+5 V`** (logic high) for standard TTL UART, confirming the optocoupler LED orientation and whether a single inversion is needed.
3. Power **off** and unplug the piano before soldering or inserting the inline Y-bridge.

---

## Connecting to `midi-practice-analyzer`

```text
Yamaha b1 Silent (female DIN-5 MIDI OUT)
   ──▶ Class-compliant DIN-5-to-USB MIDI interface
   ──▶ Computer (`midi-analyze record` or `tools/serve_visualizer.py`)
```

Once connected, verify that the OS detects the USB-MIDI interface:

```bash
midi-analyze record --list-ports
```

---

## Credit

Based on the original public community modification documented on Gearspace:
- [Yamaha b1 Silent (SI board) mod: add MIDI OUT without buying new version](https://gearspace.com/board/so-much-gear-so-little-time/1135523-yamaha-b1-silent-si-board-mod-add-midi-out-without-buying-new-version.html)
