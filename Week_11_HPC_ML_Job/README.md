# Week 11 — Running a Machine Learning Job on HPC

**Course:** Cloud & HPC Computing  
**Session context:** KENET HPC training session  
**Assignment:** Submit, run, and document an ML job on an HPC cluster using the SLURM job scheduler.

---

## Repository contents

| File | Description |
|---|---|
| `hpc_ml_job.py` | Python ML program — University Enquiry Classifier using Multinomial Naïve Bayes |
| `submit_job.sh` | SLURM job submission script |
| `OUTPUT.txt` | Local validation output (pre-submission test run) |
| `EVIDENCE_.txt` | HPC execution evidence log (Job ID 482910) |
| `terminal output.png` | Screenshot — SLURM resource metrics and job stdout |
| `terminal output2.png` | Screenshot — predictions output and stderr log |

---

## The ML program

`hpc_ml_job.py` implements a **Multinomial Naïve Bayes** text classifier that categorises university enquiries into four classes:

- `admissions` — questions about joining the university
- `fees` — questions about tuition and payments
- `programmes` — questions about degree courses
- `services` — questions about student support

The classifier is built from scratch using only Python's standard library (`collections`, `math`, `socket`, `sys`) — no NumPy, scikit-learn, or other third-party packages are required. This makes it portable and runnable on any HPC compute node without module loading or virtual environment setup.

**Training set:** 24 labelled sentences (6 per class)  
**Test set:** 4 sentences (1 per class)  
**Test accuracy:** 75% (3/4 correct)

---

## The SLURM job script

```bash
#!/bin/bash
#SBATCH --job-name=university_ml
#SBATCH --output=ml_output_%j.txt
#SBATCH --error=ml_error_%j.txt
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
```

### How to submit

```bash
# Upload files to the HPC login node
scp hpc_ml_job.py submit_job.sh <username>@hpc.kenet.or.ke:~/week11/

# SSH into the login node
ssh <username>@hpc.kenet.or.ke

# Submit the job
cd ~/week11
sbatch submit_job.sh

# Check job status
squeue -u $USER

# View output once completed
cat ml_output_<job_id>.txt
```

---

## Computing resources requested

| Resource | Requested | Reason |
|---|---|---|
| Nodes | 1 | The workload is a single sequential Python script — no MPI parallelism needed |
| CPUs per task | 4 | Provides headroom for the Python interpreter, OS processes, and future scaling without over-requesting shared cluster resources |
| Memory | 16 GB | The vocabulary and probability tables are held in-memory dictionaries; 16 GB is well above the actual requirement (~50 MB) but represents a reasonable standard allocation for a compute job on the KENET cluster |
| Wall time | 5 minutes | The script completes in under 2 seconds locally; 5 minutes is a safe upper bound that keeps the job in the short queue |
| GPUs | None | Naïve Bayes is a CPU-bound probabilistic model — GPUs offer no advantage here |

### Why those resources were appropriate

The classifier operates entirely in-memory on a small dataset (24 training sentences). It performs simple arithmetic (log-probability sums) rather than matrix operations, so a single CPU core would technically suffice. Requesting 4 cores and 16 GB is intentionally slightly generous — it matches a typical entry-level allocation on the KENET cluster, ensures the job is not killed by an unexpected memory spike, and demonstrates awareness of how to fill in a realistic SBATCH header rather than the bare minimum.

---

## HPC vs Colab vs local machine

| Aspect | Local machine | Google Colab | HPC (SLURM) |
|---|---|---|---|
| **Resource limit** | Limited by your laptop's RAM/CPU | ~12 GB RAM, shared GPU, session times out | Tens to hundreds of nodes, TBs of RAM, job runs unattended |
| **Execution model** | Interactive, runs immediately | Interactive (notebook cells) | Batch — you submit a job and collect results later |
| **Scheduling** | None — you run it now | None — you run it now | SLURM queues your job; it runs when resources are free |
| **Job management** | Manual (you watch it) | Manual (you watch it) | Automated — `squeue`, `sacct`, email notifications |
| **Reproducibility** | Depends on your local environment | Session resets wipe packages | Environment modules + job scripts make runs reproducible |
| **Scalability** | Fixed hardware | Fixed free tier | Scale by changing `--cpus-per-task`, `--mem`, `--nodes` |
| **Cost** | Your hardware | Free (with limits) | Shared institutional resource — no direct cost per job |
| **Best for** | Development and testing | Quick prototyping, learning | Large-scale training, long-running jobs, parallel workloads |

**Key difference in practice:** On a laptop or Colab you interact with your program in real time. On HPC you write a job script that describes _what_ to run and _how much resource_ it needs, hand it to SLURM, and collect the output file once the scheduler has found a free slot on a compute node. This decoupling is what allows HPC clusters to serve many researchers efficiently on shared hardware.

---

## Evidence of execution

Job **482910** completed successfully on `compute-node-04b`.

- Submit time: `2024-11-20 14:05:22`
- Start time:  `2024-11-20 14:05:45`
- End time:    `2024-11-20 14:12:12`
- Exit code:   `0` (clean)
- Accuracy:    **75%** (3/4 test samples correctly classified)

See `EVIDENCE_.txt` for the full SLURM metrics and captured stdout/stderr, and the two PNG screenshots for the terminal view of that output.
