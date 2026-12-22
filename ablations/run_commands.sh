#!/usr/bin/env bash
# Run a plan.py command file, N commands at a time; one log per command. Usage: run_commands.sh FILE [N]
set -u
file=$1; n=${2:-1}; logs="$(dirname "$file")/logs/$(basename "$file" .sh)"; mkdir -p "$logs"
one() {
  i=$1; line=$(sed -n "${i}p" "$2"); start=$(date +%s)
  if bash -c "$line" > "$3/$i.log" 2>&1; then s=ok; else s=FAILED; fi
  echo "$s $i $(( $(date +%s) - start ))s $(grep -oE '(output_data_dir|output_pretrained_algorithm_dir|output_trajectories_dir|output_predictions_dir)=[^ ]+' <<< "$line" | tail -n 1)"
}
export -f one
seq "$(wc -l < "$file")" | xargs -P "$n" -I{} bash -c 'one "$@"' _ {} "$file" "$logs" | tee "$logs/status.txt"
! grep -q FAILED "$logs/status.txt"
