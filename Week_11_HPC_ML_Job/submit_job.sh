#!/bin/bash
#SBATCH --job-name=university_ml
#SBATCH --output=ml_output_%j.txt
#SBATCH --error=ml_error_%j.txt
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

echo "Starting University Enquiry Classification job"
echo "Job ID: ${SLURM_JOB_ID:-not-set}"
echo "Host: $(hostname)"
echo "Start time: $(date)"

# Confirm Python is available on the compute node.
python3 --version
python3 hpc_ml_job.py

exit_code=$?
echo "End time: $(date)"
echo "Program exit code: ${exit_code}"
exit "${exit_code}"
