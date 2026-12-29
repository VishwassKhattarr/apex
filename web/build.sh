#!/bin/sh
# Builds the browser demo into web/dist. Needs Emscripten (sudo apt install emscripten).
#   web/build.sh && python3 -m http.server -d web/dist
set -e
cd "$(dirname "$0")"
mkdir -p dist
em++ -std=c++17 -O2 -I../sim web.cpp ../sim/simulator.cpp -o dist/apex.js \
  -sMODULARIZE -sEXPORT_NAME=createApex -sALLOW_MEMORY_GROWTH \
  -sEXPORTED_FUNCTIONS=_race_new,_race_step,_race_state,_race_points,_race_length,_race_walls \
  --embed-file ../results/agent_1.bin@agent.bin
cp index.html dist/
touch dist/.nojekyll
