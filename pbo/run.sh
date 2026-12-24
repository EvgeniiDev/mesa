#!/bin/bash
# Textures from a buffer object (mesa#4144): dEQP-GLES 3 and 3.1 with two OpenGL drivers. What differs?
#   ./run.sh both [MINUTES]      each driver for at most MINUTES (10), then what differs
#   ./run.sh old [MINUTES]       one driver alone, for its own gap; the comparison comes once both have run
#   ./run.sh new [MINUTES]
#   ./run.sh compare             only the comparison, without the GPU
# The cases are in parts of about 2000 that take well under a minute. Each part that is done stays. SIGTERM, Ctrl+C and the time
# limit end the run within two seconds and lose only the part that was running; the same command goes on from there in this boot.
# It stops by itself at the first GPU fault in the kernel log, at the first case that hangs, and after a part in which a case crashed, a case without
# RGB32 didn't pass or the driver says that it lost the GPU. Then it starts nothing more and says so: please don't repeat it.
# Installs nothing. No root, window or sound. Writes only out-deqp/.
# Exit: 0 both drivers did all parts and nothing got worse   1 something got worse   2 STOPPED by a fault, a hang or a lost GPU   3 not finished yet, or ended early   4 couldn't start
cd "$(dirname "$(readlink -f "$0")")" || exit 4
what=${1:-} min=${2:-10}
[[ $what =~ ^(old|new|both|compare)$ && $min =~ ^[1-9][0-9]?$ && $# -le 2 ]] || { sed -n '2,/^# Exit/p' "$0"; exit 4; }
o=$PWD/out-deqp/$(uname -r)-$(cut -c1-8 /proc/sys/kernel/random/boot_id); mkdir -p "$o/old" "$o/new" || exit 4
say() { echo "DEQP $*" | tee -a "$o/RESULT"; }
for v in $(env | grep -oE '^(MESA_|GALLIUM_|LIBGL_|EGL_|__EGL|AGX_|ASAHI_|AURORA_|LD_LIBRARY_PATH|LD_PRELOAD)[A-Z_a-z0-9]*'); do unset "$v"; done
# dEQP opens libEGL.so and libGLESv2.so, which only developer packages bring. So it gets links to the system's libraries under these names.
mkdir -p "$o/links"; for l in EGL.so.1 GLESv2.so.2; do
   f=$(ldconfig -p | awk -v l="lib$l" '$1 == l && /AArch64/ { print $NF; exit }'); [[ -n $f ]] || { say "NOT RUN: this system has no lib$l"; exit 4; }; ln -sfn "$f" "$o/links/lib${l%.*}"
done
driver() { with=(env LD_LIBRARY_PATH="$PWD/$1:$PWD/lib:$o/links" __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/lib/egl.json" EGL_PLATFORM=surfaceless MESA_SHADER_CACHE_DISABLE=true); }
args=(--deqp-surface-type=pbuffer --deqp-surface-width=256 --deqp-surface-height=256 --deqp-gl-config-name=rgba8888d24s8ms0 --deqp-visibility=hidden --deqp-log-images=disable --deqp-shadercache=disable)
jobs=$(nproc); ((jobs > 12)) && jobs=12
parts=$(ls parts); total=$(wc -w <<< "$parts"); child='' stop=''
trap 'stop="ended from outside"' TERM INT HUP

# The kernel log since the start of this run: only lines that name a GPU or memory event (the M5 runner's own pattern)
bad='out of memory|oom[-_ ]kill|killed process [0-9]+ .*total-vm|fail[- ]stop|gpu (fault|timeout|wedged|recovery)|agx.*fault|dart.*fault|firmware (crash|panic)|channel .* timed out|device wedged|no (completion-)?stamp progress|GPU work of a client failed|fw event tag=|refused (a )?submission|deadline exceeded|fw event ([0-9]+ w=|fault_info=|conflicting)|kick timeout site=|channel error (engine=|ack)|ContextKill of the timed|recovery (gen|record)|GPU firmware [(]|GPU cores still on|watchdog gave up|fault_info=|ChannelError|recovery (exceeded|phase)'
log() { if [[ -n ${KLOG:-} ]]; then cat "$KLOG"; else journalctl -q -k -b --no-pager -o short-monotonic --after-cursor "$cursor"; fi; }   # KLOG: a file instead, to test this script
events() { log 2>/dev/null | grep -vi 'firmware crash storage' | sed 's/default/dflt/Ig' | grep -iE "$bad"; }

# deqp-runner starts each program in a process group of its own, but all of them stay in the session that setsid made
end_part() { [[ -z $child ]] || { pkill -TERM -s "$child"; sleep 0.5; pkill -KILL -s "$child"; wait "$child"; } 2>/dev/null; child=''; }

drive() {   # one driver; returns 0 all parts done, 2 stopped, 3 not finished
   local k=$1 end=$((SECONDS + min * 60)) longest=0 p d t rc want got e seen since
   driver "$k"; "${with[@]}" ./modules/gles2/deqp-gles2 "${args[@]}" '--deqp-case=dEQP-GLES2.info.*' --deqp-log-filename="$o/$k/info.qpa" > "$o/$k/info.txt" 2>&1 || true
   grep -aqE "$(cat "$k/IS")" "$o/$k/info.qpa" 2>/dev/null || { say "NOT RUN: $k isn't the driver of this kit, or it didn't start: $(tail -1 "$o/$k/info.txt")"; return 4; }
   say "$k $(cat "$k/IS"): $(grep -aoE '(Apple M|llvmpipe|AMD )[^<"]*' "$o/$k/info.qpa" | head -1), $jobs at a time, at most $min min, $(date -u +%FT%TZ)"
   for p in $parts; do
      [[ -s $o/$k/$p.csv ]] && continue
      [[ -n $stop ]] && { say "$k: $stop before part $p"; return 3; }
      ((end - SECONDS > longest + 2)) || { say "$k: no time left for part $p of $total"; return 3; }
      d=$o/$k/part; rm -rf "${d:?}"; mkdir "$d" || return 4; t=$SECONDS; : > "$d/suite.toml"
      for s in gles3 gles31; do
         printf '[[deqp]]\ndeqp = "%s"\ncaselists = ["%s"]\ntests_per_group = 100\ntimeout = 60.0\ndeqp_args = [%s]\n\n' "$PWD/modules/$s/deqp-$s" "$PWD/parts/$p/$s.txt" "$(printf '"%s",' "${args[@]}")" >> "$d/suite.toml"
      done
      "${with[@]}" setsid ./deqp-runner suite --suite "$d/suite.toml" --output "$d/out" --jobs "$jobs" > "$d/log.txt" 2>&1 & child=$!
      seen='' since=$SECONDS
      while kill -0 "$child" 2>/dev/null; do
         sleep 1; e=$(events | head -3)
         if [[ -n $e ]]; then
            end_part; cp "$d/log.txt" "$o/$k/stopped-$p.txt"
            say "STOPPED: a GPU event in the kernel log with $k in part $p. Please don't repeat it."; sed 's/^/DEQP    /' <<< "$e" | tee -a "$o/RESULT"; return 2
         fi
         if [[ -n $(slow) ]]; then end_part; hang "$k" "$p" "a case hung for 60 seconds"; return 2; fi
         e=$(grep '^Pass:' "$d/log.txt" | tail -1 | sed 's/,* *Duration.*//'); [[ $e = "$seen" ]] || { seen=$e; since=$SECONDS; }   # a program that can't even be ended
         if ((SECONDS - since > 120)); then end_part; hang "$k" "$p" "no result for two minutes"; return 2; fi
         [[ -z $stop ]] || { end_part; say "$k: $stop in part $p"; return 3; }
         ((SECONDS < end)) || { end_part; say "$k: the time was over in part $p of $total"; return 3; }
      done
      wait "$child"; rc=$?; child=''
      want=$(cat parts/"$p"/*.txt | wc -l) got=$(grep -c '^dEQP' "$d/out/results.csv" 2>/dev/null)
      [[ -n $(slow) ]] && { hang "$k" "$p" "a case hung for 60 seconds"; return 2; }
      [[ $got = "$want" ]] || { cp "$d/log.txt" "$o/$k/stopped-$p.txt"; say "STOPPED: $k has ${got:-0} results for the $want cases of part $p (exit $rc): $(tail -1 "$d/log.txt")"; return 2; }
      if why="deqp-runner crashed (exit $rc)"; ((rc > 1)) || lost "$d/out/results.csv" "$d/log.txt" "$d/out"; then   # it ends with 1 if a case fails
         cp "$d/log.txt" "$o/$k/stopped-$p.txt"; cp "$d/out/results.csv" "$o/$k/stopped-$p.csv"
         say "STOPPED: $why, with $k in part $p. Please don't repeat it. ($(cut -d, -f2 "$d/out/results.csv" | sort | uniq -c | awk '{printf "%s%s %s", n++ ? ", " : "", $2, $1}'))"; return 2
      fi
      grep '^dEQP' "$d/out/results.csv" | cut -d, -f1,2 | sort > "$o/$k/$p.tmp" && mv "$o/$k/$p.tmp" "$o/$k/$p.csv"
      t=$((SECONDS - t)); ((t > longest)) && longest=$t; echo "$k part $p of $total: $t s, $(cut -d, -f2 "$o/$k/$p.csv" | sort | uniq -c | awk '{printf "%s %s  ", $2, $1}')"
   done
   sleep 2; e=$(events | head -3)   # the kernel may write a little later
   [[ -z $e ]] || { say "STOPPED: a GPU event in the kernel log with $k after the last part. Please don't repeat it."; sed 's/^/DEQP    /' <<< "$e" | tee -a "$o/RESULT"; return 2; }
   rm -rf "${o:?}/$k/part"; say "$k: all $total parts done, no GPU event in the kernel log"; return 0
}
# Did the GPU get lost without a line in the kernel log? Then the programs go on, and all cases after that end at once with "Crash" or "Fail".
# With both drivers, only cases with RGB32 may fail. Everything else counts as a lost GPU. deqp-runner keeps what the drivers print in its folder.
words='ASAHI_SUBMIT.*failed|batch failed after submission|the kernel refused|no kernel queue|quarantining|(wait|transfer) failed|DEVICE_LOST|CONTEXT_LOST|context is lost|GPU abort'
lost() {   # results or -, output of programs... ; why: what it looks like
   local r=$1 n; shift
   why=$(grep -rahoE -m1 ".*($words).*" "$@" 2>/dev/null | head -1 | cut -c1-200)
   [[ -z $why ]] || { why="the driver lost the GPU: $why"; return 0; }
   [[ $r != - ]] || return 1
   n=$(awk -F, '/^dEQP/ && $2 !~ /^(Pass|Fail|Skip|Warn|ExpectedFail|KnownIssue)$/ { print $1 " " $2 }' "$r")
   [[ -z $n ]] || { why="$(wc -l <<< "$n") cases ended early, first $(head -1 <<< "$n")"; return 0; }
   n=$(awk -F, '/^dEQP/ && $1 !~ /rgb32/ && $2 !~ /^(Pass|Skip|Warn)$/ { print $1 " " $2 }' "$r")
   [[ -z $n ]] || { why="$(wc -l <<< "$n") cases without RGB32 don't pass, so the GPU may be lost. First $(head -1 <<< "$n")"; return 0; }
   return 1
}
# A case that deqp-runner ended after 60 seconds: "Timeout", or a "Crash" that took as long (third column)
slow() { awk -F, '($2 == "Crash" && $3 >= 55) || $2 == "Timeout" { print $1; exit }' "$d/out/results.csv" 2>/dev/null; }
hang() { cp "$o/$1/part/log.txt" "$o/$1/stopped-$2.txt"; say "STOPPED: $3 with $1 in part $2. Please don't repeat it. $(slow)"; }

# Cases with another result, three more times on their own with both drivers, to tell a real difference from chance
again() {
   local n k r rc; n=$(wc -l < "$o/differs.txt"); ((n >= 1 && n <= 100)) || return 0
   : > "$o/again.txt"
   for _ in 1 2 3; do for k in new old; do driver "$k"
      while read -r c _; do
         [[ -z $stop ]] || return 0
         s=$(grep -oE '^dEQP-GLES[0-9]+' <<< "$c"); s=gles${s#dEQP-GLES}
         # dEQP looks for its files in the folder it is started from. GLES 3.1 ends with "Failed to open file" anywhere else
         (cd "modules/$s" && exec "${with[@]}" timeout -k 2 60 "./deqp-$s" "${args[@]}" "--deqp-case=$c" --deqp-log-filename=/dev/null) > "$o/alone.txt" 2>&1; rc=$?
         ! grep -q 'Failed to open file' "$o/alone.txt" || { say "NOT REPEATED: a file of the kit is missing, this says nothing about the GPU: $(grep -m1 'Failed to open file' "$o/alone.txt")"; return 0; }
         r=$(grep -oE '^  (Pass|Fail|NotSupported|QualityWarning|CompatibilityWarning|InternalError|ResourceError|Crash)' "$o/alone.txt" | head -1 | tr -d ' ')
         echo "$c $k ${r:-Crash}" >> "$o/again.txt"
         [[ -z $(events | head -1) ]] || { say "STOPPED: a GPU event in the kernel log with $k in $c alone. Please don't repeat it."; return 2; }
         why=''; if ((rc > 1)) || [[ -z $r ]]; then why="it hung or crashed (exit $rc)"; else lost - "$o/alone.txt" || true; fi   # dEQP itself ends with 0 or 1
         [[ -z $why || -n $stop ]] || { say "STOPPED: $why, with $k in $c alone. Please don't repeat it."; return 2; }
      done < "$o/differs.txt"
   done; done
}

compare() {   # 0 nothing got worse, 1 something did, 3 not finished
   local p k n=0 b
   for k in old new; do : > "$o/$k.all"; done
   for p in $parts; do [[ -s $o/old/$p.csv && -s $o/new/$p.csv ]] && { cat "$o/old/$p.csv" >> "$o/old.all"; cat "$o/new/$p.csv" >> "$o/new.all"; n=$((n + 1)); }; done
   ((n)) || { say "nothing to compare yet"; return 3; }
   for k in old new; do say "$k: $(wc -l < "$o/$k.all") cases: $(cut -d, -f2 "$o/$k.all" | sort | uniq -c | awk '{printf "%s %s  ", $2, $1}')"; done
   awk -F, 'NR == FNR { was[$1] = $2; next } was[$1] != $2 { print $1, was[$1], $2 }' "$o/old.all" "$o/new.all" > "$o/differs.txt"
   [[ $1 != rerun ]] || again || return 2
   sort "$o/differs.txt" | while read -r c was is; do
      say "differs: $c   old $was, new $is$([[ -s $o/again.txt ]] && awk -v c="$c" '$1 == c { r[$2] = r[$2] " " $3 } END { if (length(r)) printf "   alone: old%s, new%s", r["old"], r["new"] }' "$o/again.txt")"
   done
   b=$(awk '$3 !~ /^(Pass|Skip|Warn)$/ || ($2 == "Pass" && $3 != "Pass")' "$o/differs.txt" | wc -l)
   say "END: $n of $total parts compared, $(wc -l < "$o/differs.txt") cases differ, $b of them got worse$( ((n < total)) && echo '; NOT FINISHED')"
   ((b == 0)) || return 1; ((n == total)) || return 3
}

if [[ $what = compare ]]; then compare only; exit; fi
if [[ -z ${KLOG:-} ]]; then
   cursor=$(journalctl -q -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p'); [[ -n $cursor ]] || { say "NOT RUN: this user can't read the kernel log"; exit 4; }
fi
say "$(uname -r) | ./run.sh $*"; rc=0
for k in new old; do [[ $what = both || $what = "$k" ]] || continue; drive "$k"; r=$?; ((r)) || say "$k: $(grep -c "rgb32.*,Pass" "$o/$k/01.csv") of $(grep -c rgb32 "$o/$k/01.csv") rgb32 cases pass"; ((r == 2 || r == 4)) && exit $r; ((r > rc)) && rc=$r; [[ -z $stop ]] || break; done
if [[ -z $stop ]]; then compare rerun; else compare only; fi; r=$?; ((rc == 3 && r == 0)) && r=3; exit $r
