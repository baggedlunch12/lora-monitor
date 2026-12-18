# SilentVane

Detects, decodes, records and locates LoRa transmissions in the US 902–928 MHz band on a
Raspberry Pi 4. It only receives. It works with a KrakenSDR, an RTL-SDR, a HackRF or an Ettus
USRP B205mini; **Planchette**, its direction finding, takes bearings with the KrakenSDR's five
antennas (with any other radio, it guides a hunt with a directional antenna).

Status: the monitor receives, decodes and decrypts real Meshtastic packets (default channel) with
a B205mini and with a KrakenSDR. LoRaWAN and MeshCore have only been tested on simulated packets,
and so have GPS, finding a transmitter with a directional antenna, and the KrakenSDR's bearings
against a transmitter in a known direction. The RTL-SDR and HackRF drivers are tested against
simulated radios only: no RTL-SDR dongle or HackRF has been tried yet.

    sudo apt install uhd-host python3-uhd python3-numpy python3-scipy gcc make libfftw3-dev
    sudo uhd_images_downloader -t b2xx
    make                             # build the C kernel (once)
    ./monitor.py                     # cycle through the bands, 60 s each
    ./monitor.py --band meshtastic   # stay on one
    ./monitor.py --report            # summary
    make test                        # simulated signals, no radio needed (page checks need nodejs)

Connect a 902–928 MHz antenna to **RX2**, and the radio to a blue USB 3 port.

## KrakenSDR

Every program takes `--radio kraken` to use a KrakenSDR instead of the B205mini:

    sudo apt install librtlsdr0
    ./monitor.py --radio kraken --band meshtastic --gain 40
    ./web.py --lan --radio kraken

- Give it its own 5 V supply of at least 2.4 A on the power port; the data port carries no power.
- The monitor and the survey use channel CH0 (serial 1000) as a single receiver. Direction
  finding uses all five; see below.
- It covers 24–1766 MHz and up to 2.4 MS/s, so `survey.py` steps 2 MHz at a time (more steps
  than the B205mini) and cannot reach 2.4 GHz. Gain is 0–49.6 dB, in the tuner's own steps.
- Samples are 8-bit, against 12-bit on the B205mini, so a strong nearby node limits how weak a
  signal can still be heard. The B205mini also has the better front end; use it where it matters.
- The library unloads the TV-tuner driver by itself. It prints `PLL not locked!` once as it sets
  up the radio, before tuning to the band; that one is harmless.

## Sweeping wider ranges

    ./survey.py                                  # all of 902–928 MHz
    ./survey.py --range 433 --range 868 --fast   # also 2.4g, or any LOW-HIGH in MHz
    ./survey.py --report

`survey.py` listens for 2 s at each step, so unlike `monitor.py` it samples the air rather than
hearing everything. On a Pi 4 a step takes about 15 s to process; `--fast` is much quicker but
misses LoRa weaker than the noise. Each range needs an antenna made for it.

- **LoRa**: searches every common SF and bandwidth. Packets strong enough to see are also
  recognised with unknown settings, from the length of their repeating preamble and their width.
- **Everything else**: each burst's frequency, width, duration and strength go in the `bursts`
  table, with short recordings in `data/bursts/`. They are not classified yet; these recordings
  are meant to become training data for that.

| band | centre | width | looks for |
|---|---|---|---|
| meshtastic | 906.875 MHz | 1 MHz | SF7–11 / 250 kHz, SF11 / 125 kHz |
| lorawan | 904.6 MHz | 2 MHz | US915 sub-band 2 uplinks |
| meshcore | 910.525 MHz | 1 MHz | SF7–8 / 62.5 kHz, SF10–11 / 250 kHz |

Bands are defined at the top of `monitor.py`. A signal outside them is not seen.

Each packet adds a row to `data/detections.db` (time, frequency, SF, bandwidth, SNR, sync word,
airtime) and a SigMF recording in `data/clips/`; the oldest recordings go once they reach 5 GB
(`--max-mb`). The network name comes from the sync word, so it is a strong hint, not proof.

## Decoding

Every packet whose checksum is right is decoded (`protocols.py`); the faintest are logged without,
because finding a packet takes less signal than reading it.

| Traffic | What is read |
|---|---|
| Meshtastic, default channel of any preset (public key) | Everything: text, positions, node names and hardware, battery and telemetry, routes, neighbours |
| Meshtastic, a channel whose key you add | Everything |
| Meshtastic direct messages, other private channels | The header only: sender, receiver, hops, the relay heard |
| MeshCore adverts | Name, role, position; checked by their signature |
| MeshCore public channel, or one whose key you add | Sender name and text; checked by their MAC |
| LoRaWAN | Header only: device address, frame count, port; join requests give the device EUI |

Nothing is cracked: it reads what any radio on those channels reads. Results are labelled
*verified* (a key or signature proves them), *header* (contents encrypted for someone else) or
*candidate* (the structure fits, nothing proves it).

Add channel keys in `data/keys.json`:

    {"meshtastic": [{"name": "MyChannel", "psk": "base64 key"}],
     "meshcore": [{"name": "Team", "key": "base64 key"}]}

With `"contents": false` in that file, nothing is decrypted and only headers are kept. Reading
other people's messages can be restricted by law where you are: that switch is there for when it is.

Tested in simulation for SF7–12 at 62.5, 125, 250 and 500 kHz; on the air, so far only SF11 at
250 kHz (Meshtastic LongFast). 41.67 kHz is not supported. One channel is watched at a time
(a band of 1–2 MHz), not the whole 26 MHz band at once.

## Other radios

| Radio | `--radio` | Covers | Rate here | Gain | Needs |
|---|---|---|---|---|---|
| KrakenSDR | `kraken` | 24–1766 MHz | 2.4 MS/s | 0–49.6 dB | `librtlsdr0` |
| RTL-SDR dongle (Blog V3/V4, NooElec…) | `rtlsdr` | 24–1766 MHz | 2.4 MS/s | 0–49.6 dB | `librtlsdr0` |
| HackRF One | `hackrf` | 1–6000 MHz | 6.5 MS/s | 0–102 dB (LNA, then VGA) | `python3-soapysdr soapysdr-module-hackrf` |
| B205mini | `b205` | 70–6000 MHz | 6.5 MS/s | 0–76 dB | `uhd-host python3-uhd` |

- The RTL-SDR is used exactly as one KrakenSDR channel is, so what is said above about 8-bit
  samples and 2 MHz survey steps holds for it too.
- The HackRF's own amplifier stays off, so a strong nearby transmitter cannot damage it. Below
  4 MS/s it runs at 4 MS/s and the samples are filtered and thinned on the Pi, since its filters
  are made for 2–20 MS/s; that costs about a third of one core.
- Other SoapySDR radios (Airspy, SDRplay, LimeSDR, PlutoSDR) each need a few lines in `sdr.py`.

## Starting it

Once, to put the `silentvane` command on the path (it runs from any folder):

    sudo ln -sf "$PWD/silentvane" /usr/local/bin/silentvane

Then:

    silentvane start          # finds the radio plugged in, starts, and opens the page in the browser
    silentvane start --demo   # simulated signals, no radio needed
    silentvane status         # is it running, and its address
    silentvane open           # open the page again
    silentvane log            # follow what it prints
    silentvane restart        # again, with the same options
    silentvane stop

Everything is on one page, port 9393: collecting and decoding, and Planchette in its own tab. It
opens the default browser where there is a screen, and always prints the address (most terminals
make it clickable); over SSH, open that address on the laptop or phone. It runs in the
background, so the terminal can be closed.

With several radios plugged in it takes the KrakenSDR first, then the B205mini, HackRF and
RTL-SDR; `--kraken`, `--b205`, `--hackrf` or `--rtlsdr` chooses. Other options go to `web.py`
unchanged (`--gps /dev/ttyUSB0`, `--size 0.12`, `--port 9400`); `--local` keeps it to this
computer only, and `--no-browser` only prints the address.

## Web page

    ./web.py --demo   # try it with simulated signals
    ./web.py          # this computer only, http://localhost:9393
    ./web.py --lan    # also from other devices on your network; it prints the address to open

While it collects, the page shows a live spectrum and waterfall. Its tabs: **Overview** (controls,
spectrum, signals over time), **Messages** (what decoded packets say), **Nodes** (every node heard,
its name, battery and reported position, and a **Find** link that starts direction finding on it),
**Packets**, **Other** signals, and **Planchette** (direction finding). On a phone the tabs sit along
the bottom. "Add to Home screen" (or Chrome's "Install") opens it like an app.

### Android app

Download `silentvane.apk` from the [Android app release](https://github.com/baggedlunch12/silentvane/releases/tag/android) on the
phone and open it (allow installing from the browser when asked). The app finds the receiver on
your Wi-Fi network (or you type its address), shows its pages full screen, keeps the screen on,
and lends the phone's GPS and compass to direction finding, so the receiver needs neither.
The radio stays on the Pi or Gateworks board: Android cannot drive a KrakenSDR or a B205mini.
GitHub builds the APK (`.github/workflows/android.yml`) whenever `android/` changes.

To update it, uninstall the old app, then install the new APK. Each build is signed with a
throwaway key, so Android will not install one over another; uninstalling loses nothing but the
receiver's address, which the app finds again. To update in place instead, give the workflow a
fixed key as two repository secrets, `ANDROID_KEYSTORE_BASE64` (a PKCS12 keystore, base64, key
alias `lora-monitor`) and `ANDROID_KEYSTORE_PASSWORD`; keep a backup of that keystore, since
every later build must be signed with it.

Start and stop the monitor, browse signals, view recordings as spectrograms, and label the ones
that are not LoRa. With `--lan`, anyone on your network can do all of that: there is no password,
so never forward the port to the internet.

## Direction finding: Planchette

Open the **Planchette** tab on the web page (`/df`; practise with `--demo`). Pick a signal, point a
directional antenna, and measure the strength in at least four directions, better eight. The page
works out the bearing; bearings from two or more places give a location.

- `df.py` follows one signal and reports each packet's strength about half a second to a second
  after it is received (longer for slow settings). It works for other signals too, by strength alone.
  A Pi 4 can follow up to 500 kHz; for a wider signal that is not LoRa, follow 500 kHz inside it.
- Strength is in dB with the receiver gain taken off. It is not calibrated to dBm.
- The stated accuracy covers measurement scatter, not reflections, which can be far worse.
- With an antenna you turn by hand, compass directions are typed in.

### With a KrakenSDR's five antennas

    ./web.py --lan --radio kraken --array circle --size 0.1

Each packet gives a line of bearing by itself: no turning an antenna. Mount the plate with ANT0
facing forward. The page shows the line with straight ahead at the top, as degrees left or right.
Save a bearing, then save another from a different place to get a location on the map.

- **Array**: five identical antennas in a circle, ANT0 to ANT4 on CH0 to CH4, clockwise seen
  from above (the KrakenSDR guide's order), `--size` the radius in metres; or `--array line`
  with `--size` the spacing, ANT0 on the left when facing the way it points. A line cannot
  tell front from back. Neighbours must be under half a wavelength apart (16.5 cm at 906 MHz);
  a 10 cm radius suits 900 MHz. All five cables must be the same length, within a centimetre.
- **Turning**: every packet measures the direction again, so the line is right when it is heard. For
  it to follow you between packets, something must sense the turn: in the Android app, switch on
  **Phone compass** and fix the phone so it turns with the plate (flat with its top edge forward, or
  upright with its back forward). Browsers do not give a page the compass over plain http.
- **Saving without a compass**: type which way you are facing beside **Save bearing**.
- **Calibration**: the KrakenSDR's noise source, switched on for about half a second, lines the
  channels up and measures their phases; again after 10 s, then every 30 s, or after a gain
  change or lost samples. Packets in those moments are missed.
- The standard librtlsdr leaves the tuners' frequency synthesizers dithering, so each channel
  drifts a fraction of a hertz from CH0 (a multiple of about 0.072 Hz). The drift is measured
  at each calibration and taken out; between calibrations it holds the phases within about
  3–6°. KrakenRF's own librtlsdr can turn the dithering off, which this does not use yet.
- Bearings come from MUSIC, using the strongest 15% of the signal's time-frequency cells, so
  LoRa packets below the noise still give them: in simulation, within 2° at −15 dB SNR. Each
  has a quality in dB; under 2 dB (pure noise reaches 1.5) it is left out. When combining,
  bearings far from the rest, mostly reflections, are left out.
- A Pi 4 keeps up with five channels at 1 MS/s (about 40% of its time).
- Each packet is decoded once it ends, and its bearing is labelled with the node that transmitted
  that copy: the sender if heard directly, otherwise the relay. A node's **Find** link uses only
  that node's bearings.
- Bearings under 5 dB quality are drawn faint and never used for the line or for saving.

A USB GPS (NMEA over serial) is logged while the web page runs, or with `./gps.py`. If it is not
found by itself, use `./web.py --gps /dev/ttyUSB0`. Positions are in the `track` table and are
matched to packets by time.

## Files

`silentvane` starts and stops it, `monitor.py` runs the B205mini, `kraken.py` the KrakenSDR and RTL-SDR, `sdr.py` the HackRF, `doa.py` turns five channels into a bearing, `lora_dsp.py` and `kernel.c` find LoRa with known settings, `bursts.py` finds any burst and LoRa
with unknown settings, `web.py`, `web.html` and `df.html` are the web pages,
`decode.py` turns LoRa symbols into bytes, `protocols.py` reads Meshtastic, MeshCore and LoRaWAN, `nodes.py` lists the nodes heard, `df.py` and `dfsession.py` do the direction finding, `gps.py` reads the GPS, and `synth.py` makes test signals. `android/` is the Android app, `static/` the app manifest and icons, and `hardware/` the KrakenSDR antenna base.

## License

[MIT](LICENSE)
