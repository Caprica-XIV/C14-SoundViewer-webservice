#!/usr/bin/env bash
# Compile dist/C14-webservice pour Linux (SteamOS, Ubuntu, Arch…).
# Prérequis : python3 >= 3.10 avec le module venv, et PulseAudio ou PipeWire (pipewire-pulse),
# présents par défaut sur SteamOS et les distributions de bureau.
# Pour un binaire compatible avec le plus de systèmes, compiler sur une distribution ancienne
# (la glibc de la machine de compilation est la version minimale requise).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements-dev.txt
.venv/bin/python -m pytest -q

# --collect-data soundcard : fichier pulseaudio.py.h lu par soundcard au démarrage
.venv/bin/python -m PyInstaller --onefile --clean --noconfirm --collect-data soundcard \
    --name C14-webservice webservice.py
ls -lh dist/C14-webservice
