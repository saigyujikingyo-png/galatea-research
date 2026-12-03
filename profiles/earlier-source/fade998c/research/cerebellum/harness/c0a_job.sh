#!/bin/bash
# Experiment harness: C0-a tiny-transformer latency benchmark on this node (2026-11-02)
cd ~/nemotron-ft || exit 1
while [ -e "$HOME/galatea-native/HOLD" ]; do sleep 30; done
echo "$(date +%s.%N) C0A_start" >> ~/galatea-native/telemetry/$(hostname).markers.log
( source env.sh && exec venv/bin/python -u ~/galatea-native/cerebellum/c0a_latency.py --out ~/galatea-native/cerebellum/c0a-$(hostname).json ) > ~/galatea-native/cerebellum/c0a.log 2>&1 < /dev/null
rc=$?; echo "$(date +%s.%N) C0A_done rc=$rc" >> ~/galatea-native/telemetry/$(hostname).markers.log; exit $rc
