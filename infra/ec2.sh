#!/usr/bin/env bash
# EC2 helper for the mini-project: bake a ready-to-run machine image once, fan experiment queues out over
# several g5.xlarge instances, watch them, pull results back, and stop everything.
#
#   infra/ec2.sh bake                          # once: base DLAMI + torch 2.10.0 + models/pool -> our AMI
#   infra/ec2.sh fanout infra/queues/r1_*.txt  # one instance per queue file; each runs its queue in tmux
#   infra/ec2.sh status                        # our instances, and every queue's progress
#   infra/ec2.sh pull                          # rsync results/ and runs/*/*.log back from running instances
#   infra/ec2.sh run NAME QUEUE                # push code and run another queue on an existing instance
#   infra/ec2.sh up N PREFIX                   # just launch N instances, PREFIX-1 .. PREFIX-N
#   infra/ec2.sh ssh NAME [command]
#   infra/ec2.sh start NAME...  |  stop NAME... | stop --all  |  terminate NAME... | terminate --all
#   infra/ec2.sh allow-ip                      # add this machine's public IP to the SSH security group
#
# Instances are tagged Project=$TAG_PROJECT and addressed by their Name tag. When an instance's last queue
# ends it stops itself after AUTO_STOP_MIN minutes; its disk and results are kept, so `pull` before then
# or `start` it later. Stopped instances still pay for their disk: `terminate` them when done.
# Settings: infra/config.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=infra/config.sh
source "$ROOT/infra/config.sh"
STATE="$ROOT/infra/.state"
mkdir -p "$STATE"
SSH_OPTS=(-i "$KEY_PATH" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
          -o ServerAliveInterval=30)

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[$(date +%H:%M:%S)] $*" >&2; }
aws_() { aws --profile "$BTM_AWS_PROFILE" --region "$REGION" "$@"; }
rssh() { local ip=$1; shift; ssh "${SSH_OPTS[@]}" "$SSH_USER@$ip" "$@"; }

ids_named() {  # ids of our non-terminated instances whose Name tag is $1 (wildcards allowed)
  aws_ ec2 describe-instances --filters "Name=tag:Project,Values=$TAG_PROJECT" "Name=tag:Name,Values=$1" \
    "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].InstanceId' --output text
}

one_id() {
  local ids
  ids=$(ids_named "$1")
  set -- $ids
  [ $# -ge 1 ] || die "no instance named $1"
  [ $# -eq 1 ] || die "several instances share that name: $*"
  echo "$1"
}

state_of() { aws_ ec2 describe-instances --instance-ids "$1" --query 'Reservations[0].Instances[0].State.Name' --output text; }
ip_of() { aws_ ec2 describe-instances --instance-ids "$1" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }

wait_ssh() {
  local ip=$1 i
  for i in $(seq 60); do
    rssh "$ip" -o ConnectTimeout=5 true 2>/dev/null && return 0
    sleep 5
  done
  die "no SSH to $ip after 5 minutes (is your IP allowed? try: infra/ec2.sh allow-ip)"
}

ensure_ip() {  # make sure the security group lets this machine in on port 22
  local ip
  ip=$(curl -fsS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]') || { log "could not look up this machine's IP; skipping the SSH rule check"; return 0; }
  if aws_ ec2 describe-security-groups --group-ids "$SG_ID" \
       --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp' --output text \
     | tr '\t' '\n' | grep -qx "$ip/32"; then
    return 0
  fi
  log "allowing SSH from $ip/32 in $SG_ID"
  aws_ ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 22 --cidr "$ip/32" >/dev/null
}

subnets() {  # subnets of the security group's VPC, in zones that offer $INSTANCE_TYPE
  local vpc zones
  vpc=$(aws_ ec2 describe-security-groups --group-ids "$SG_ID" --query 'SecurityGroups[0].VpcId' --output text)
  zones=$(aws_ ec2 describe-instance-type-offerings --location-type availability-zone \
            --filters "Name=instance-type,Values=$INSTANCE_TYPE" --query 'InstanceTypeOfferings[].Location' --output text \
          | tr '\t' ',')
  aws_ ec2 describe-subnets --filters "Name=vpc-id,Values=$vpc" "Name=availability-zone,Values=$zones" \
    --query 'Subnets[].SubnetId' --output text
}

launch_one() {  # launch_one AMI NAME -> instance id; tries each zone in turn when one is out of capacity
  local ami=$1 name=$2 root size subnet out
  [ -z "$(ids_named "$name")" ] || die "an instance named $name already exists"
  root=$(aws_ ec2 describe-images --image-ids "$ami" --query 'Images[0].RootDeviceName' --output text)
  size=$(aws_ ec2 describe-images --image-ids "$ami" \
           --query "Images[0].BlockDeviceMappings[?DeviceName=='$root'].Ebs.VolumeSize | [0]" --output text)
  if ! [[ "$size" =~ ^[0-9]+$ ]] || [ "$size" -lt "$DISK_GB" ]; then size=$DISK_GB; fi
  [ -n "${SUBNETS:-}" ] || SUBNETS=$(subnets)
  for subnet in $SUBNETS; do
    if out=$(aws_ ec2 run-instances --image-id "$ami" --instance-type "$INSTANCE_TYPE" --key-name "$KEY_NAME" \
        --subnet-id "$subnet" --security-group-ids "$SG_ID" --instance-initiated-shutdown-behavior stop \
        --block-device-mappings "[{\"DeviceName\":\"$root\",\"Ebs\":{\"VolumeSize\":$size,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=$TAG_PROJECT},{Key=Name,Value=$name}]" \
                             "ResourceType=volume,Tags=[{Key=Project,Value=$TAG_PROJECT},{Key=Name,Value=$name}]" \
        --query 'Instances[0].InstanceId' --output text 2>&1); then
      echo "$out"; return 0
    fi
    case "$out" in
      *InsufficientInstanceCapacity*|*Unsupported*) log "  $name: no $INSTANCE_TYPE capacity in $subnet's zone, trying the next" ;;
      *) echo "$out" >&2; return 1 ;;
    esac
  done
  log "  $name: no zone has $INSTANCE_TYPE capacity right now"; return 1
}

ensure_running() {  # start the instance if it is stopped; wait until it runs
  local id=$1 s
  s=$(state_of "$id")
  if [ "$s" = stopping ]; then aws_ ec2 wait instance-stopped --instance-ids "$id"; s=stopped; fi
  if [ "$s" = stopped ]; then log "starting $id"; aws_ ec2 start-instances --instance-ids "$id" >/dev/null; fi
  aws_ ec2 wait instance-running --instance-ids "$id"
}

push_code() {  # rsync the working tree (not models/pool/runs/results/.git) to the instance
  local ip=$1 ver
  ver=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)
  git -C "$ROOT" diff --quiet HEAD 2>/dev/null || ver="$ver-dirty"
  rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
    --exclude /.git/ --exclude /models/ --exclude /pool/ --exclude /runs/ --exclude /results/ \
    --exclude /infra/.state/ --exclude /.code_version --exclude __pycache__/ --exclude /submission.zip \
    "$ROOT/" "$SSH_USER@$ip:$REMOTE_DIR/"
  rssh "$ip" "echo $ver > $REMOTE_DIR/.code_version"
}

start_queue() {  # start_queue IP QUEUE_FILE: run the queue in a tmux session named after it
  local ip=$1 q=$2 abs rel qname
  [ -f "$q" ] || die "no such queue file: $q"
  abs="$(cd "$(dirname "$q")" && pwd)/$(basename "$q")"
  rel=${abs#"$ROOT/"}
  [ "$rel" != "$abs" ] || die "the queue file must be inside the repository: $q"
  qname=$(basename "$q" .txt)
  rssh "$ip" "sudo shutdown -c 2>/dev/null; \
    if tmux has-session -t '=$qname' 2>/dev/null; then echo 'queue $qname is already running there' >&2; exit 1; fi; \
    cd $REMOTE_DIR && tmux new-session -d -s '$qname' 'AUTO_STOP_MIN=$AUTO_STOP_MIN bash infra/run_queue.sh $rel'"
  log "queue $qname started on $ip"
}

need_ami() { [ -n "$AMI_ID" ] || die "no baked image yet: run infra/ec2.sh bake first (or set AMI_ID)"; }

# ---------------------------------------------------------------------------------------------- commands

cmd_bake() {
  local name="$FANOUT_PREFIX-builder" id ip ami s
  ensure_ip
  id=$(launch_one "$BASE_AMI" "$name")
  trap 'log "bake failed; the builder $name ($id) is still there: infra/ec2.sh terminate $name"' ERR
  log "builder $id launched from $BASE_AMI"
  aws_ ec2 wait instance-running --instance-ids "$id"
  ip=$(ip_of "$id"); wait_ssh "$ip"; push_code "$ip"
  log "installing torch and downloading models/pool on the builder"
  rssh "$ip" "bash $REMOTE_DIR/infra/setup_instance.sh"
  log "stopping the builder and creating the image"
  aws_ ec2 stop-instances --instance-ids "$id" >/dev/null
  aws_ ec2 wait instance-stopped --instance-ids "$id"
  ami=$(aws_ ec2 create-image --instance-id "$id" --name "$TAG_PROJECT-$(date +%Y%m%d-%H%M%S)" \
          --tag-specifications "ResourceType=image,Tags=[{Key=Project,Value=$TAG_PROJECT}]" \
          "ResourceType=snapshot,Tags=[{Key=Project,Value=$TAG_PROJECT}]" --query ImageId --output text)
  while :; do
    s=$(aws_ ec2 describe-images --image-ids "$ami" --query 'Images[0].State' --output text)
    [ "$s" = available ] && break
    [ "$s" = pending ] || die "image $ami is $s"
    log "image $ami pending..."; sleep 30
  done
  echo "$ami" > "$STATE/ami_id"
  trap - ERR
  aws_ ec2 terminate-instances --instance-ids "$id" >/dev/null
  log "image $ami ready (saved to infra/.state/ami_id); builder terminated"
}

cmd_up() {
  local n=${1:?usage: up N PREFIX} prefix=${2:?usage: up N PREFIX} k id ids=() ip
  need_ami; ensure_ip
  for k in $(seq "$n"); do
    if id=$(launch_one "$AMI_ID" "$prefix-$k"); then ids+=("$id"); log "launched $prefix-$k ($id)"
    else log "could not launch $prefix-$k (instance quota?)"; fi
  done
  [ ${#ids[@]} -gt 0 ] || die "nothing launched"
  aws_ ec2 wait instance-running --instance-ids "${ids[@]}"
  for id in "${ids[@]}"; do ip=$(ip_of "$id"); wait_ssh "$ip"; push_code "$ip"; done
  cmd_status
}

cmd_fanout() {
  [ $# -ge 1 ] || die "usage: fanout QUEUE_FILE..."
  local q name id ids=() names=() queues=() failed=() i ip
  need_ami; ensure_ip
  for q in "$@"; do
    [ -f "$q" ] || die "no such queue file: $q"
    name="$FANOUT_PREFIX-$(basename "$q" .txt)"
    id=$(ids_named "$name")
    if [ -n "$id" ]; then
      log "reusing $name ($id)"; ensure_running "$id"
    elif id=$(launch_one "$AMI_ID" "$name"); then
      log "launched $name ($id)"
    else
      log "could not launch $name (instance quota?)"; failed+=("$q"); continue
    fi
    ids+=("$id"); names+=("$name"); queues+=("$q")
  done
  [ ${#ids[@]} -gt 0 ] || die "nothing launched"
  aws_ ec2 wait instance-running --instance-ids "${ids[@]}"
  for i in "${!ids[@]}"; do
    ip=$(ip_of "${ids[$i]}"); wait_ssh "$ip"; push_code "$ip"; start_queue "$ip" "${queues[$i]}"
  done
  if [ ${#failed[@]} -gt 0 ]; then
    log "NOT started (launch failed): ${failed[*]}"
    log "run them later on an instance that is free: infra/ec2.sh run NAME QUEUE"
  fi
}

cmd_run() {
  local name=${1:?usage: run NAME QUEUE} q=${2:?usage: run NAME QUEUE} id ip
  id=$(one_id "$name"); ensure_running "$id"
  ip=$(ip_of "$id"); wait_ssh "$ip"; push_code "$ip"; start_queue "$ip" "$q"
}

cmd_status() {
  local rows name id s ip t
  rows=$(aws_ ec2 describe-instances --filters "Name=tag:Project,Values=$TAG_PROJECT" \
           "Name=instance-state-name,Values=pending,running,stopping,stopped" \
           --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,State.Name,PublicIpAddress,LaunchTime]' \
           --output text | sort)
  [ -n "$rows" ] || { echo "no $TAG_PROJECT instances"; return 0; }
  while read -r name id s ip t; do
    printf '%-28s %-20s %-9s %-15s launched %s\n' "$name" "$id" "$s" "$ip" "$t"
    if [ "$s" = running ]; then
      rssh "$ip" -o ConnectTimeout=5 "bash $REMOTE_DIR/infra/run_queue.sh --status" </dev/null 2>/dev/null \
        || echo "    (no answer over SSH)"
    fi
  done <<< "$rows"
}

cmd_pull() {
  local rows id ip n=0
  rows=$(aws_ ec2 describe-instances --filters "Name=tag:Project,Values=$TAG_PROJECT" "Name=instance-state-name,Values=running" \
           --query 'Reservations[].Instances[].[InstanceId,PublicIpAddress]' --output text)
  mkdir -p "$ROOT/results" "$ROOT/runs"
  while read -r id ip; do
    [ -n "$id" ] || continue
    log "pulling from $id ($ip)"
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$SSH_USER@$ip:$REMOTE_DIR/results/" "$ROOT/results/" </dev/null \
      || log "  no results/ there yet"
    rsync -azm -e "ssh ${SSH_OPTS[*]}" --include='*/' --include='*.log' --include='*.json' --include='*.jsonl' \
      --exclude='*' "$SSH_USER@$ip:$REMOTE_DIR/runs/" "$ROOT/runs/" </dev/null 2>/dev/null || true
    n=$((n + 1))
  done <<< "$rows"
  log "pulled from $n running instance(s) into results/ and runs/ (stopped instances: start them first)"
}

ids_from_args() {  # NAME... or --all -> ids
  if [ "${1:-}" = --all ]; then ids_named '*'; else local n; for n in "$@"; do one_id "$n"; done; fi
}

cmd_start() { local ids; ids=$(ids_from_args "$@"); [ -n "$ids" ] || die "nothing to start"
  # shellcheck disable=SC2086
  aws_ ec2 start-instances --instance-ids $ids >/dev/null; log "starting: $ids"; }

cmd_stop() { local ids; ids=$(ids_from_args "$@"); [ -n "$ids" ] || { log "nothing to stop"; return 0; }
  # shellcheck disable=SC2086
  aws_ ec2 stop-instances --instance-ids $ids >/dev/null; log "stopping: $ids"; }

cmd_terminate() {
  local ids ans
  ids=$(ids_from_args "$@"); [ -n "$ids" ] || { log "nothing to terminate"; return 0; }
  echo "terminate (deletes their disks, including any results not pulled): $ids"
  read -r -p "type yes to continue: " ans
  [ "$ans" = yes ] || die "cancelled"
  # shellcheck disable=SC2086
  aws_ ec2 terminate-instances --instance-ids $ids >/dev/null; log "terminating: $ids"
}

cmd_ssh() {
  local name=${1:?usage: ssh NAME [command]} id ip; shift
  id=$(one_id "$name"); ip=$(ip_of "$id")
  [ "$ip" != None ] || die "$name has no public IP (stopped? infra/ec2.sh start $name)"
  exec ssh "${SSH_OPTS[@]}" -t "$SSH_USER@$ip" "$@"
}

cmd=${1:-}; shift || true
case "$cmd" in
  bake) cmd_bake "$@" ;;
  up) cmd_up "$@" ;;
  fanout) cmd_fanout "$@" ;;
  run) cmd_run "$@" ;;
  status) cmd_status "$@" ;;
  pull) cmd_pull "$@" ;;
  start) cmd_start "$@" ;;
  stop) cmd_stop "$@" ;;
  terminate) cmd_terminate "$@" ;;
  ssh) cmd_ssh "$@" ;;
  allow-ip) ensure_ip ;;
  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
