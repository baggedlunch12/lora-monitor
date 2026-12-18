# LoRa monitor

Detects, identifies and records LoRa transmissions in the US 902–928 MHz band with an
Ettus USRP B205mini or a KrakenSDR on a Raspberry Pi 4. It only receives. Messages are not decoded.

Status: the monitor receives and identifies real Meshtastic packets with a B205mini and with a
KrakenSDR. LoRaWAN and MeshCore
have only been tested on simulated packets, and so have GPS and finding a transmitter with a
directional antenna.

    sudo apt install uhd-host python3-uhd python3-numpy python3-scipy gcc make libfftw3-dev
    sudo uhd_images_downloader -t b2xx
    make                             # build the C kernel (once)
    ./monitor.py                     # cycle through the bands, 60 s each
    ./monitor.py --band meshtastic   # stay on one
    ./monitor.py --report            # summary
    make test                        # simulated signals, no radio needed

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

For Meshtastic packets, the sender's node number and the number of hops are read from the header, which
is not encrypted. They are kept only if the packet's checksum is right. The faintest packets are
logged without them, because finding a packet takes less signal than reading it. Message contents are not read.

## Web page

    ./web.py --demo   # try it with simulated signals
    ./web.py          # this computer only, http://localhost:9393
    ./web.py --lan    # also from other devices on your network

While it collects, the page shows a live spectrum and waterfall.

Start and stop the monitor, browse signals, view recordings as spectrograms, and label the ones
that are not LoRa. With `--lan`, anyone on your network can do all of that: there is no password,
so never forward the port to the internet.

## Direction finding

Open **Find a signal** on the web page (`/df`; practise with `--demo`). Pick a signal, point a
directional antenna, and measure the strength in at least four directions, better eight. The page
works out the bearing; bearings from two or more places give a location.

- `df.py` follows one signal and reports each packet's strength about half a second to a second
  after it is received (longer for slow settings). It works for other signals too, by strength alone.
  A Pi 4 can follow up to 500 kHz; for a wider signal that is not LoRa, follow 500 kHz inside it.
- Strength is in dB with the receiver gain taken off. It is not calibrated to dBm.
- The stated accuracy covers measurement scatter, not reflections, which can be far worse.
- Compass directions are typed in; the page cannot read the phone's compass.

### With a KrakenSDR's five antennas

    ./web.py --lan --radio kraken --array circle --size 0.1

Each packet gives a bearing by itself, from one spot: no turning an antenna. Set which way the
array faces on the page; save after a few packets, then do the same from another place.

- **Array**: five identical antennas in a circle, ANT0 to ANT4 on CH0 to CH4, clockwise seen
  from above (the KrakenSDR guide's order), `--size` the radius in metres; or `--array line`
  with `--size` the spacing, ANT0 on the left when facing the way it points. A line cannot
  tell front from back. Neighbours must be under half a wavelength apart (16.5 cm at 906 MHz);
  a 10 cm radius suits 900 MHz. All five cables must be the same length, within a centimetre.
- **Heading**: for a circle, the compass direction from its centre to ANT0. Turning the array
  changes the bearings: clear them after turning it.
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

A USB GPS (NMEA over serial) is logged while the web page runs, or with `./gps.py`. If it is not
found by itself, use `./web.py --gps /dev/ttyUSB0`. Positions are in the `track` table and are
matched to packets by time.

## Files

`monitor.py` and `kraken.py` run the B205mini and the KrakenSDR, `doa.py` turns five channels into a bearing, `lora_dsp.py` and `kernel.c` find LoRa with known settings, `bursts.py` finds any burst and LoRa
with unknown settings, `web.py`, `web.html` and `df.html` are the web pages,
`decode.py` reads Meshtastic headers, `df.py` and `dfsession.py` do the direction finding, `gps.py` reads the GPS, and `synth.py` makes test signals.

## License

[MIT](LICENSE)
