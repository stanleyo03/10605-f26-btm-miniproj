# Settings for infra/ec2.sh. Each one can be overridden from the environment, e.g.
#   AUTO_STOP_MIN=off infra/ec2.sh fanout infra/queues/r1_*.txt

: "${BTM_AWS_PROFILE:=cmu10605}"
: "${REGION:=us-east-1}"
: "${INSTANCE_TYPE:=g5.xlarge}"
: "${KEY_NAME:=cmu10605-hw4}"
: "${KEY_PATH:=$HOME/.ssh/cmu10605-hw4.pem}"
: "${SG_ID:=sg-0bb798514760db938}"            # cmu10605-hw4-ssh (port 22)
: "${BASE_AMI:=ami-0a654363d2b9a01db}"        # Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) 20261113
: "${DISK_GB:=80}"                            # root volume; raised to the image's size if that is larger
: "${SSH_USER:=ubuntu}"
: "${REMOTE_DIR:=/home/ubuntu/btm}"
: "${TAG_PROJECT:=btm-miniproj}"              # every instance we launch carries Project=$TAG_PROJECT
: "${FANOUT_PREFIX:=btm}"                     # fanout names instances $FANOUT_PREFIX-<queue name>
: "${AUTO_STOP_MIN:=30}"                      # minutes after its last queue ends that an instance stops itself; "off" to keep it up
: "${AMI_ID:=$(cat "$ROOT/infra/.state/ami_id" 2>/dev/null || true)}"   # written by `ec2.sh bake`
