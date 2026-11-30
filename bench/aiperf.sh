#!/bin/zsh
# AIPerf serving benchmark: one engine resident at a time, concurrency 1, thinking off.
# Usage: bench/aiperf.sh <qwen|inkling> <engine...>   engines: minf ollama omlx
# Env: OMLX_API_KEY (required for omlx), TRIALS (3), REQUESTS (3), CELLS ("1024:256 4096:512 16384:1024 32768:1024"),
#      DSPARK (inkling draft gguf for minf --dspark), OUT (output directory)
[ -z "$AIPERF_AWAKE" ] && exec env AIPERF_AWAKE=1 caffeinate -i zsh "$0" "$@"
ROOT=${0:A:h:h}
MODEL=$1; shift
ENGINES=($@)
TRIALS=${TRIALS:-3}
REQUESTS=${REQUESTS:-3}
CELLS=(${=CELLS:-1024:256 4096:512 16384:1024 32768:1024})
OUT=${OUT:-$ROOT/.tmp/aiperf/$MODEL}
AIPERF=$ROOT/.venv/bin/aiperf
case $MODEL in
  qwen)
    MINF_MODEL=qwen; MINF_DIR=models/qwen3.8-27b-mtw; OLLAMA_MODEL=qwen3.8:27b; OMLX_MODEL=qwen3.8-27b
    TOKENIZER=$ROOT/models/mlx-community__Qwen3.8-27B-4bit
    SAMPLING='"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0' ;;
  inkling)
    MINF_MODEL=inkling; MINF_DIR=models/inkling-2-mini-mtw; OLLAMA_MODEL=inkling-2-mini; OMLX_MODEL=inkling-2-mini
    TOKENIZER=$ROOT/models/thinkingmachines__Inkling-2-Mini
    SAMPLING='"temperature":1.0,"presence_penalty":0' ;;
  *) echo "usage: $0 <qwen|inkling> <minf|ollama|omlx>..."; exit 1 ;;
esac
EXTRA="{$SAMPLING,\"reasoning_effort\":\"none\",\"ignore_eos\":true,\"stream_options\":{\"include_usage\":true}}"
PORTS=(8080 11434 8900 8911)
mkdir -p $OUT

log() { echo "[aiperf $(date +%H:%M:%S)] $*" | tee -a $OUT/run.log; }

stop_all() {
  pkill -f "minf serve" 2>/dev/null
  pkill -f "ollama serve|ollama runner" 2>/dev/null
  osascript -e 'quit app "Ollama"' 2>/dev/null
  osascript -e 'quit app "oMLX"' 2>/dev/null
  pkill -f "omlx-cli serve|omlx-server" 2>/dev/null
  for p in $PORTS; do lsof -nP -iTCP:$p -sTCP:LISTEN -t 2>/dev/null | xargs kill 2>/dev/null; done
  for i in {1..60}; do
    local busy=0
    pgrep -f "minf serve|ollama serve|ollama runner|omlx-cli serve|omlx-server" >/dev/null && busy=1
    for p in $PORTS; do lsof -nP -iTCP:$p -sTCP:LISTEN -t >/dev/null 2>&1 && busy=1; done
    [ $busy = 0 ] && { sleep 5; return 0; }
    sleep 1
  done
  log "ERROR: engines still running"; exit 1
}

start_engine() {
  case $1 in
    minf)
      local -a draft=()
      [ -n "$DSPARK" ] && draft=(--dspark $DSPARK)
      (cd $ROOT && nohup build/minf serve --models $MINF_MODEL=$MINF_DIR --port 8080 --ctx 65536 --cache-gb 12 "${draft[@]}" > $OUT/minf.log 2>&1 &)
      URL=http://127.0.0.1:8080; NAME=$MINF_MODEL; KEY=""; HEALTH=$URL/health ;;
    ollama)
      OLLAMA_CONTEXT_LENGTH=65536 OLLAMA_KEEP_ALIVE=2h nohup ollama serve > $OUT/ollama.log 2>&1 &
      URL=http://127.0.0.1:11434; NAME=$OLLAMA_MODEL; KEY=""; HEALTH=$URL/api/version ;;
    omlx)
      [ -z "$OMLX_API_KEY" ] && { log "ERROR: OMLX_API_KEY not set"; exit 1; }
      cp ~/.omlx/settings.json $OUT/omlx-settings.orig.json
      nohup ~/.omlx/bin/omlx serve --model-dir $HOME/.omlx/models --port 8900 --api-key $OMLX_API_KEY --headless > $OUT/omlx.log 2>&1 &
      URL=http://127.0.0.1:8900; NAME=$OMLX_MODEL; KEY=$OMLX_API_KEY; HEALTH=$URL/v1/models ;;
  esac
  local -a auth=()
  [ -n "$KEY" ] && auth=(-H "Authorization: Bearer $KEY")
  for i in {1..300}; do curl -sf "${auth[@]}" $HEALTH >/dev/null && break; sleep 1; done
  local code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 900 "${auth[@]}" -H 'Content-Type: application/json' $URL/v1/chat/completions \
    -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":8,\"reasoning_effort\":\"none\"}")
  log "$1: warm-up HTTP $code"
  [ "$code" = 200 ]
}

run_engine() {
  local e=$1 c isl osl t seed
  start_engine $e || { log "ERROR: $e failed to start"; stop_all; return 1; }
  local -a auth=()
  [ -n "$KEY" ] && auth=(--api-key $KEY)
  for c in $CELLS; do
    isl=${c%%:*}; osl=${c##*:}
    for t in $(seq 1 $TRIALS); do
      seed=$(( isl + t * 7919 ))
      log "$e: isl $isl osl $osl trial $t"
      $AIPERF profile --model $NAME --url $URL "${auth[@]}" --endpoint-type chat --streaming --tokenizer $TOKENIZER \
        --prompt-corpus coding --isl $isl --isl-stddev 0 --osl $osl --use-legacy-max-tokens --use-server-token-count \
        --extra-inputs "$EXTRA" --concurrency 1 --request-count $REQUESTS --num-dataset-entries $REQUESTS \
        --random-seed $seed --request-timeout-seconds 1800 \
        --artifact-dir $OUT/$e/${isl}x${osl}/t$t --ui-type none --no-gpu-telemetry --no-server-metrics > $OUT/$e-${isl}x${osl}-t$t.log 2>&1 \
        || log "ERROR: aiperf failed ($e $c t$t), see $OUT/$e-${isl}x${osl}-t$t.log"
    done
  done
  stop_all
  [ $e = omlx ] && cp $OUT/omlx-settings.orig.json ~/.omlx/settings.json
  return 0
}

log "model $MODEL, engines $ENGINES, cells $CELLS, trials $TRIALS, requests $REQUESTS"
log "aiperf $($AIPERF --version 2>&1 | tail -1), ollama $(ollama --version 2>&1 | grep -o '[0-9.]*$' | tail -1), omlx $(~/.omlx/bin/omlx --version 2>&1 | tail -1)"
stop_all
for e in $ENGINES; do run_engine $e; done
log "done"
