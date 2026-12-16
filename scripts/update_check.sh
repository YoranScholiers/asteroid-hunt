#!/usr/bin/env bash
# Monthly library-update check. Host timer asteroid-update-check runs it daily; it only does work when the last
# finished check is at least 28 days old (or with --force), and it postpones itself when disk or memory is short.
#
# It never adopts anything, never touches the :latest images and never restarts a container:
#   1. look up what is newer: KBMOD's main branch, newer builds of the pinned base images
#   2. build CANDIDATE images with the newest versions (asteroid-hunt/kbmod:candidate-<date>, server:candidate-<date>)
#   3. compare the candidate's package list with requirements-worker.lock; nothing newer -> quiet note, done
#   4. unit tests in the current and in the candidate image
#   5. reference searches on cached images (no downloads) in both images; they take the GPU lock like any job, so
#      they wait for running searches and respect "Pause GPU". The runs are ARCHIVED (not on the site, not linked).
#   6. report.md in $DATA_DIR/updates/<date>/ (python -m hunt.updatecheck report): ONE push only when the update passed
#      every check (adopting needs the user's yes); otherwise a line in the quiet daily summary
#
# Usage: scripts/update_check.sh [--force] [--full] [--candidate IMAGE]
#        scripts/update_check.sh --adopt $DATA_DIR/updates/<date>   (copies that check's lock files and pins into
#                                                                    the repo; then test, commit, scripts/update.sh)
#   --full            run tests + reference searches even when nothing is newer (to check the check itself)
#   --candidate IMG   use an existing image as the candidate instead of building one
#   --refs N          only the first N reference searches (quick test of the check itself)
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
force=0; full=0; candidate=""; adopt=""; nrefs=99
while [ $# -gt 0 ]; do
  case "$1" in
    --force) force=1 ;; --full) full=1 ;;
    --candidate) candidate=$2; shift ;;
    --refs) nrefs=$2; shift ;;
    --adopt) adopt=$2; shift ;;
    *) echo "usage: $0 [--force] [--full] [--candidate IMAGE] [--refs N] | --adopt DIR"; exit 2 ;;
  esac
  shift
done
DATA_DIR=$(grep -E '^DATA_DIR=' .env | cut -d= -f2-)
[ -d "$DATA_DIR" ] || { echo "DATA_DIR ($DATA_DIR) is not mounted"; exit 1; }
UPD=$DATA_DIR/updates
mkdir -p "$UPD"

pinned() { grep -E "^ARG $1=" Dockerfile | head -1 | cut -d= -f2-; }

# ------------------------------------------------------------------ --adopt: only edits files in the repo
if [ -n "$adopt" ]; then
  d=$(cd "$adopt" && pwd)
  python3 - "$d" <<'EOF'
import json, sys
f = json.load(open(sys.argv[1] + "/facts.json"))
if f.get("state") != "ready":
    sys.exit(f"this check did not pass (state {f.get('state')!r}): not adopting it")
EOF
  cp "$d/candidate-worker.lock" requirements-worker.lock
  cp "$d/candidate-build.lock" requirements-build.lock
  python3 - "$d" <<'EOF'
import json, re, sys
f = json.load(open(sys.argv[1] + "/facts.json"))
s = open("Dockerfile").read()
for arg, new in f["candidate_args"].items():
    s, n = re.subn(rf"^ARG {arg}=.*$", f"ARG {arg}={new}", s, count=1, flags=re.M)
    assert n == 1, arg
open("Dockerfile", "w").write(s)
EOF
  echo "Adopted the versions of $d into requirements-worker.lock, requirements-build.lock and the Dockerfile."
  echo "Next: git diff; run the tests; commit; scripts/update.sh (rebuilds, waits for an idle queue, restarts)."
  exit 0
fi

# ------------------------------------------------------------------ due? enough room?
exec 9>"$UPD/.lock"
flock -n 9 || { echo "another update check is running"; exit 0; }
STATE=$UPD/state.json
if [ "$force" = 0 ] && [ -f "$STATE" ]; then
  age=$(python3 -c "import json,time;print(int((time.time()-json.load(open('$STATE')).get('last_finished',0))/86400))")
  if [ "$age" -lt 28 ]; then echo "last check $age days ago: not due"; exit 0; fi
fi
root=$(docker info -f '{{.DockerRootDir}}')
free_gb=$(df -BG --output=avail "$root" | tail -1 | tr -dc 0-9)
mem_gb=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ -z "$candidate" ] && [ "$free_gb" -lt 45 ]; then echo "only ${free_gb} GB free for docker images (need 45): postponed"; exit 0; fi
if [ "$mem_gb" -lt 6 ]; then echo "only ${mem_gb} GB memory available (need 6): postponed"; exit 0; fi

D=$(date +%F); STAMP=$(date +%Y%m%d%H%M)
OUT=$UPD/$D; [ -e "$OUT" ] && { D=$D-$(date +%H%M); OUT=$UPD/$D; }   # a second check on the same day
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log.txt") 2>&1
echo "== update check $D ($(date +%H:%M)); docker has ${free_gb} GB free, ${mem_gb} GB memory available"
FACTS=$OUT/facts.json
echo "{\"date\": \"$D\"}" > "$FACTS"
cp requirements-worker.lock "$OUT/current-worker.lock"; cp requirements-build.lock "$OUT/current-build.lock"
fset() {   # fset key json-value
  python3 - "$FACTS" "$1" "$2" <<'EOF'
import json, sys
p, k, v = sys.argv[1:]
f = json.load(open(p)); f[k] = json.loads(v); json.dump(f, open(p, "w"), indent=1)
EOF
}
jstr() { python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$1"; }
# one-off container from a given image, with the usual mounts (+ tests); never the running dashboard
run_in() { local img=$1; shift; CHECK_IMAGE=$img docker compose run --rm --no-deps -T \
             -v "$REPO/tests:/work/tests:ro" updatecheck "$@"; }
LATEST=asteroid-hunt/kbmod:latest
report() {
  run_in "$LATEST" python -m hunt.updatecheck report "/data/updates/$D" || echo "report failed"
  python3 -c "import json,time;json.dump(dict(last_finished=time.time(), last_dir='$D'), open('$STATE','w'))"
}
fail() { echo "FAILED: $1"; fset error "$(jstr "$1")"; report; exit 0; }

# ------------------------------------------------------------------ 1. what is newer
newest_digest() { docker buildx imagetools inspect "$1" 2>/dev/null | awk '/^Digest:/ {print $2; exit}'; }
pins="[]"; other="[]"; declare -A cargs
add_pin() { pins=$(python3 -c 'import json,sys;l=json.loads(sys.argv[1]);l.append(dict(what=sys.argv[2],old=sys.argv[3],new=sys.argv[4]));print(json.dumps(l))' "$pins" "$@"); }
add_other() { other=$(python3 -c 'import json,sys;l=json.loads(sys.argv[1]);l.append(sys.argv[2]);print(json.dumps(l))' "$other" "$1"); }
for arg in CUDA_IMAGE UBUNTU_IMAGE PY_IMAGE; do
  cur=$(pinned $arg); tag=${cur%@*}; old=${cur#*@}
  new=$(newest_digest "$tag") || true
  [ -n "$new" ] || fail "could not look up the newest build of $tag (Docker Hub)"
  cargs[$arg]="$tag@$new"
  [ "$new" != "$old" ] && add_pin "base image $tag" "${old:7:12}" "${new:7:12}"
done
kb_old=$(pinned KBMOD_REF)
kb_new=$(git ls-remote https://github.com/dirac-institute/kbmod.git refs/heads/main | cut -f1)
[ -n "$kb_new" ] || fail "could not look up KBMOD's main branch (GitHub)"
cargs[KBMOD_REF]=$kb_new
[ "$kb_new" != "$kb_old" ] && add_pin "KBMOD (main branch)" "${kb_old:0:10}" "${kb_new:0:10}"
fo_old=$(pinned FIND_ORB_REF)
fo_new=$(git ls-remote https://github.com/Bill-Gray/find_orb.git HEAD | cut -f1) || true
[ -n "$fo_new" ] && [ "$fo_new" != "$fo_old" ] && \
  add_other "Find_Orb (orbit fitting) has newer commits (${fo_old:0:10} -> ${fo_new:0:10}); not part of this check"
if [ -n "$candidate" ]; then     # an existing image: it was not built from these newer pins
  [ "$pins" != "[]" ] && add_other "newer, but not in the given candidate image: $(python3 -c '
import json, sys
print("; ".join(p["what"] + " " + p["old"] + " -> " + p["new"] for p in json.loads(sys.argv[1])))' "$pins")"
  pins="[]"; for k in "${!cargs[@]}"; do cargs[$k]=$(pinned "$k"); done
fi
fset pins_found "$pins"; fset other "$other"
fset candidate_args "$(python3 -c 'import json,sys;print(json.dumps(dict(a.split("=",1) for a in sys.argv[1:])))' \
  $(for k in "${!cargs[@]}"; do echo "$k=${cargs[$k]}"; done))"

# ------------------------------------------------------------------ 2. candidate images
if [ -z "$candidate" ]; then
  candidate=asteroid-hunt/kbmod:candidate-$D
  echo "== building $candidate (newest versions; this takes a while)"
  ba=(--build-arg PIP_LOCK=0 --build-arg UPDATE_STAMP="$STAMP" --build-arg VERSION="candidate-$D")
  for k in "${!cargs[@]}"; do ba+=(--build-arg "$k=${cargs[$k]}"); done
  docker build --progress=plain --target worker "${ba[@]}" -t "$candidate" . > "$OUT/build-worker.log" 2>&1 \
    || fail "building the candidate image failed (updates/$D/build-worker.log)"
  docker build --progress=plain --target server "${ba[@]}" -t "asteroid-hunt/server:candidate-$D" . \
    > "$OUT/build-server.log" 2>&1 || fail "building the candidate server image failed (updates/$D/build-server.log)"
  fset images "$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1:]))' "$candidate" "asteroid-hunt/server:candidate-$D")"
else
  echo "== using the existing image $candidate as the candidate"
  fset images "[$(jstr "$candidate")]"
fi
srv_candidate=asteroid-hunt/server:candidate-$D
docker image inspect "$srv_candidate" >/dev/null 2>&1 || srv_candidate=""

# ------------------------------------------------------------------ 3. its versions
{ grep '^#' requirements-worker.lock
  docker run --rm --entrypoint pip "$candidate" freeze --all | grep -v '^kbmod @' | LC_ALL=C sort -f; } > "$OUT/candidate-worker.lock"
{ grep '^#' requirements-build.lock
  docker run --rm --entrypoint sh "$candidate" -c '
    req=$(python3 -c "import tomllib;print(\" \".join(tomllib.load(open(\"/opt/kbmod/pyproject.toml\",\"rb\"))[\"build-system\"][\"requires\"]))")
    pip install -q --dry-run --ignore-installed --report /tmp/r.json $req >/dev/null 2>&1
    python3 -c "import json;[print(i[\"metadata\"][\"name\"]+\"==\"+i[\"metadata\"][\"version\"]) for i in json.load(open(\"/tmp/r.json\"))[\"install\"]]"' \
    | LC_ALL=C sort -f; } > "$OUT/candidate-build.lock"
grep -q '==' "$OUT/candidate-build.lock" || fail "could not list KBMOD's build tools in the candidate image"
n=$(run_in "$LATEST" python -m hunt.updatecheck changes "/data/updates/$D" | tail -1)   # (the CUDA image prints a banner first)
echo "== $n newer versions or pins"
if [ "$n" = 0 ] && [ "$full" = 0 ]; then report; exit 0; fi

# ------------------------------------------------------------------ 4. tests
tests_json="{}"
for which in current candidate; do
  img=$([ $which = current ] && echo "$LATEST" || echo "$candidate")
  echo "== unit tests, $which image"
  rc=0; run_in "$img" sh -c "cd /work && python -m unittest discover -s tests" > "$OUT/tests-$which.txt" 2>&1 || rc=$?
  summ="$(grep -E '^Ran [0-9]+ tests' "$OUT/tests-$which.txt" | tail -1), $(grep -E '^(OK|FAILED)' "$OUT/tests-$which.txt" | tail -1)"
  tests_json=$(python3 -c 'import json,sys;d=json.loads(sys.argv[1]);d[sys.argv[2]]=dict(ok=sys.argv[3]=="0",summary=sys.argv[4]);print(json.dumps(d))' \
    "$tests_json" "$which" "$rc" "$summ")
  echo "   $summ"
done
if [ -n "$srv_candidate" ]; then   # the small server image: its own Python, stdlib-only tests
  rc=0; docker run --rm --user "$(id -u):$(id -g)" -v "$REPO:/src:ro" -w /src -e PYTHONDONTWRITEBYTECODE=1 "$srv_candidate" \
    python -m unittest tests.test_server tests.test_ledger tests.test_worker > "$OUT/tests-server.txt" 2>&1 || rc=$?
  summ="$(grep -E '^Ran [0-9]+ tests' "$OUT/tests-server.txt" | tail -1), $(grep -E '^(OK|FAILED)' "$OUT/tests-server.txt" | tail -1)"
  echo "== server image tests: $summ"
  # counted with the candidate: both must pass
  tests_json=$(python3 -c 'import json,sys;d=json.loads(sys.argv[1]);c=d["candidate"];ok=sys.argv[2]=="0"
c["ok"]=c["ok"] and ok; c["summary"]+="; server image: "+sys.argv[3];print(json.dumps(d))' "$tests_json" "$rc" "$summ")
fi
fset tests "$tests_json"

# ------------------------------------------------------------------ 5. reference searches (cached images only)
REFS=(
  "asteroid speeds, 8 Jul 2019 CCD 27|decam_2019-07-08_308.8_-19.2_c27_mba|--night 2019-07-08 --ra 308.8 --dec -19.2 --ccd 27 --proposal 2019A-0337 --vmin-arcsec-h 6.0 --vmax-arcsec-h 60.0 --max-exposures 40 --max-epochs-decam 40"
  "distant-object speeds, Neptune field 6 Aug 2013 CCD 28|decam_2013-08-06_336.4_-10.6_c28|--night 2013-08-06 --ra 336.4 --dec -10.6 --ccd 28 --proposal 2013B-0531"
)
refs="[]"; i=0
for r in "${REFS[@]}"; do
  i=$((i+1)); [ $i -le "$nrefs" ] || break
  IFS='|' read -r label base args <<< "$r"
  names=()
  for which in cur cand; do
    img=$([ $which = cur ] && echo "$LATEST" || echo "$candidate")
    name=${base}_upd${STAMP}_$which
    echo "== reference search: $label, $([ $which = cur ] && echo current || echo candidate) image -> $name"
    # shellcheck disable=SC2086
    run_in "$img" python -m hunt decam-run $args --offline --no-mpc-check --prototype --seed 1 --name "$name" \
      > "$OUT/ref-$name.txt" 2>&1 || echo "   search failed (updates/$D/ref-$name.txt)"
    tail -n 3 "$OUT/ref-$name.txt" | sed 's/^/   /'
    [ -d "$DATA_DIR/runs/$name" ] && echo "archived $(date -u +%FT%TZ) (update check $D: reference search, $([ $which = cur ] && echo current || echo candidate) image)" \
      > "$DATA_DIR/runs/$name/ARCHIVED"
    names+=("$name")
  done
  refs=$(python3 -c 'import json,sys;l=json.loads(sys.argv[1]);l.append(dict(label=sys.argv[2],current=sys.argv[3],candidate=sys.argv[4]));print(json.dumps(l))' \
    "$refs" "$label" "${names[0]}" "${names[1]}")
done
fset references "$refs"

# ------------------------------------------------------------------ 6. report
report
echo "== done $(date +%H:%M): $OUT/report.md"
