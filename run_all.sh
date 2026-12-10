#!/bin/sh

#THIS SCRIPT RUNS ALL SIMULATIONS IN PARALLEL COMPUTE CANADA STYLE
#LAST MODIFIED ON DECEMBER 2ND BY M. H. KENT 

#Move to the directory containing this script
cd "$(dirname "$0")" || exit 1

#Define simulation parameters
TIMESTEPS=1500
NUM_ROBOTS=3
NUM_DRONES=3
MESS_FREQUENCY=10
MESS_COUNT=200 #We set this to a large number so we continuously get a mess every tilmestep on all simulations 
NUM_SEEDS=72
MAX_JOBS=12

#Create a directory for simulation logs
mkdir -p logs || exit 1

#Randomly generate unique, reproducible seeds using NumPy
python -c '
import sys
import numpy as np
rng = np.random.default_rng(42)
seeds = rng.choice(2**32, size=int(sys.argv[1]), replace=False)
for seed in seeds:
    print(seed)
' "$NUM_SEEDS" > logs/simulation_seeds.txt || exit 1

#Ensure all seeds were generated successfully
if [ "$(wc -l < logs/simulation_seeds.txt)" -ne "$NUM_SEEDS" ]; then
    echo "Failed to generate the required number of seeds."
    exit 1
fi

PIDS=""
FAILED=0

#Wait for the oldest active job and record its exit status
wait_oldest() {
    set -- $PIDS
    if ! wait "$1"; then
        FAILED=1
    fi
    shift
    PIDS="$*"
}

#Run all simulations
while IFS= read -r SEED; do
    set -- $PIDS
    if [ "$#" -ge "$MAX_JOBS" ]; then
        wait_oldest
    fi

    echo "Starting simulation with seed $SEED"
    python main.py \
    	--timesteps "$TIMESTEPS" \
    	--seed "$SEED" \
    	--robot-count "$NUM_ROBOTS" \
    	--drone-count "$NUM_DRONES" \
    	--mess-frequency "$MESS_FREQUENCY" \
    	--mess-count "$MESS_COUNT" \
    	> "logs/seed_${SEED}.log" 2>&1 &

    PIDS="$PIDS $!"
done < logs/simulation_seeds.txt

#Wait for all remaining simulations
echo "Waiting for all simulations to finish..."
for PID in $PIDS; do
    if ! wait "$PID"; then
        FAILED=1
    fi
done

if [ "$FAILED" -ne 0 ]; then
    echo "One or more simulations failed. Check the logs directory."
    exit 1
fi

echo "All simulations completed successfully!"
echo "Generating final results..."
if ! python make_all_results.py; then
    echo "Results generation failed."
    exit 1
fi

echo "All simulations and results generation completed!"
