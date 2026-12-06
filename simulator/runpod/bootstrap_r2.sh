#!/usr/bin/env bash
# Runner for the r2 job matrix on a RunPod CPU pod.
# Expects: repo cloned at $WORK/repo (branch r2), GH_TOKEN, GH_REPO, MAX_HOURS, AUTO_STOP.
# Runs the `r2` job matrix (runpod/make_jobs.py), pushes records (no checkpoints) to the
# orphan branch r/r2 every 10 min and at the end, writes r/status-r2, then stops the pod.
set -u
WORK=${WORK:-/workspace}
REPO=$WORK/repo
SIM=$REPO/simulator
RUNS=$WORK/runs_r2
MAX_HOURS=${MAX_HOURS:-2}
PAR=${PAR:-$(nproc)}
mkdir -p "$RUNS" "$WORK/logs"
printf '#!/bin/sh\necho "$GH_TOKEN"\n' > "$WORK/askpass.sh"; chmod +x "$WORK/askpass.sh"
export GIT_ASKPASS=$WORK/askpass.sh GIT_TERMINAL_PROMPT=0
exec > >(tee -a "$WORK/logs/bootstrap.log") 2>&1

stop_pod() { [ "${AUTO_STOP:-1}" = "1" ] && runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null; }
( sleep "$(python3 -c "print(int(float('$MAX_HOURS')*3600))")"; echo "MAX_HOURS reached"; stop_pod ) &

pip install -q numpy==2.2.6
cd "$SIM"
python -m fanet_redesign test > "$WORK/logs/tests.txt" 2>&1; tail -1 "$WORK/logs/tests.txt"
python -m fanet_redesign hash > "$WORK/logs/hash.txt"; cat "$WORK/logs/hash.txt"
python runpod/make_jobs.py r2 "$RUNS" --selected "$REPO/campaign/r2026.09.21-pilot03/tuning/selected_final" > "$WORK/jobs_r2.txt"
echo "jobs: $(wc -l < "$WORK/jobs_r2.txt")  parallel: $PAR"

push_results() {   # $1 = state (running|done)
  local tmp=$WORK/push; rm -rf "$tmp"; mkdir -p "$tmp"
  mkdir -p "$tmp/runs_r2"; tar --exclude=checkpoint.pkl --exclude='*.tmp' -C "$RUNS" -cf - . | tar -C "$tmp/runs_r2" -xf -
  cp "$WORK/logs/hash.txt" "$WORK/logs/tests.txt" "$WORK/jobs_r2.txt" "$tmp/" 2>/dev/null
  local done_n; done_n=$(find "$RUNS" -name DONE | wc -l)
  cat > "$tmp/status.json" <<EOF
{"state": "$1", "done": $done_n, "jobs": $(wc -l < "$WORK/jobs_r2.txt"), "code_sha256": "$(cat "$WORK/logs/hash.txt")", "utc": "$(date -u +%FT%TZ)", "pod": "${RUNPOD_POD_ID:-}"}
EOF
  (cd "$tmp" && git init -q && git checkout -q -b r/r2 && git add -A && \
   git -c user.name="rachis-pod" -c user.email="pod@rachis.co" commit -q -m "r2 results ($1, $done_n done)" && \
   git push -q -f "https://x-access-token@github.com/$GH_REPO.git" r/r2) && echo "pushed r/r2 ($1, $done_n)"
}

( while true; do sleep 600; push_results running; done ) &
PUSHER=$!

bash runpod/run_jobs.sh "$WORK/jobs_r2.txt" "$PAR"
# one resume pass for anything that failed transiently
bash runpod/run_jobs.sh "$WORK/jobs_r2.txt" "$PAR"
kill $PUSHER 2>/dev/null
push_results done
stop_pod
