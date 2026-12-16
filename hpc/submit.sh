#!/bin/bash
set -e

# Require the user to specify the experiment name
if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Error: You must provide an experiment name and a model type!"
    echo "Usage: ./submit.sh <experiment_name> <model_type> [none|traditional|counterfactual|both]"
    echo "Valid options: baseline, area, topographic, phase-split"
    echo "Valid models: ealstm, lstm"
    exit 1
fi

EXP_NAME=$1
MODEL_TYPE=$2
MULTITASK=${3:-none}
case "$MULTITASK" in
    none) JOB_ARRAY="0-9%5" ;;
    traditional|counterfactual|both)
        if [ "$MODEL_TYPE" != "lstm" ]; then
            echo "Multi-task training requires lstm."
            exit 1
        fi
        JOB_ARRAY="0-3%4"
        ;;
    *) echo "Optional third argument: none, traditional, counterfactual, or both"; exit 1 ;;
esac

# 1. Load Secrets
if [ -f "secrets.env" ]; then
    # Silent fix: Remove \r characters if they exist
    sed -i 's/\r//' secrets.env
    source secrets.env
else
    echo "Error: secrets.env not found!"
    echo "Please create 'secrets.env' with EMAIL=... and ACCOUNT=..."
    exit 1
fi

# 2. Automate Log Folder Creation
if [ ! -d "logs" ]; then
    mkdir -p logs
    echo "Created 'logs' directory."
fi

# 3. Submit to SLURM
echo "Submitting experiment: $EXP_NAME | model: $MODEL_TYPE | multi-task: $MULTITASK | array: $JOB_ARRAY"

sbatch \
    --account=$ACCOUNT \
    --mail-user=$EMAIL \
    --array="$JOB_ARRAY" \
    --export=ALL,EXP_NAME=$EXP_NAME,MODEL_TYPE=$MODEL_TYPE,MULTITASK=$MULTITASK \
    hpc/job.sh
