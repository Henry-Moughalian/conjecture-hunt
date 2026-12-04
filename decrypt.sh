#!/bin/sh
# Unlock one night's full results on your Mac:  ./decrypt.sh results/private/2026-12-04.tgz.enc
# Prompts for the HIT_PASSWORD you saved as a GitHub secret. Output goes to ./unlocked/<date>/
set -e
f="$1"; [ -f "$f" ] || { echo "usage: ./decrypt.sh results/private/<date>.tgz.enc"; exit 1; }
d="unlocked/$(basename "$f" .tgz.enc)"; mkdir -p "$d"
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in "$f" -out "$d/night.tgz"
tar xzf "$d/night.tgz" -C "$d" && rm "$d/night.tgz"
echo "Unlocked into $d"; find "$d" -name COUNTEREXAMPLES_FOUND.json
