# LoRa monitor

Detects, identifies and records LoRa transmissions in the US 902–928 MHz band with an
Ettus USRP B205mini on a Raspberry Pi 4. It only receives. Payloads are not decoded.

Status: tested on simulated signals only; not yet run with the radio attached.

    sudo apt install uhd-host python3-uhd python3-numpy python3-scipy gcc make libfftw3-dev
    sudo uhd_images_downloader -t b2xx
    make                             # build the C kernel (once)
    ./monitor.py                     # cycle through the bands, 60 s each
    ./monitor.py --band meshtastic   # stay on one
    ./monitor.py --report            # summary
    make test                        # simulated signals, no radio needed

Connect a 902–928 MHz antenna to **RX2**, and the radio to a blue USB 3 port.

| band | centre | width | looks for |
|---|---|---|---|
| meshtastic | 906.875 MHz | 1 MHz | SF7–11 / 250 kHz, SF11 / 125 kHz |
| lorawan | 904.6 MHz | 2 MHz | US915 sub-band 2 uplinks |
| meshcore | 910.525 MHz | 1 MHz | SF7–8 / 62.5 kHz, SF10–11 / 250 kHz |

Bands are defined at the top of `monitor.py`. A signal outside them is not seen.

Each packet adds a row to `data/detections.db` (time, frequency, SF, bandwidth, SNR, sync word,
airtime) and a SigMF recording in `data/clips/`; the oldest recordings go once they reach 5 GB
(`--max-mb`). The network name comes from the sync word, so it is a strong hint, not proof.

## License

[MIT](LICENSE)
