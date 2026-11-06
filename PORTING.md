# Rootless-podman port — group Mars (g1)

The class framework (`AOS_Benchmark_Student_FINAL.zip`) runs on `sudo docker`.
The project spec requires rootless podman, CDI GPU names, our port block, and
cgroup caps. This file lists what changed, why, and what is still open.

## What changed

| File | Change | Why |
|---|---|---|
| `scripts/aos_env.sh` | **New.** Group number, port block (31000–31999), GPU index, cgroup caps | One place for g1 settings |
| `scripts/start_vllm.sh`, `start_sglang.sh` | `sudo docker` → `podman`; `nvidia.com/gpu=all` → `nvidia.com/gpu=$AOS_GPU`; default port 31000; port checked against our block; `--memory 8g --cpus 8 --pids-limit 4096` | Rootless, indexed CDI, port block, cgroup v2 caps |
| `scripts/stop_server.sh` | `sudo docker` → `podman` | Rootless |
| `scripts/run_experiment.sh` | podman calls; default URL on our port; server PIDs via `podman top … hpid`; benchmark client runs with `--userns=keep-id` | Host PIDs match `nvidia-smi`; result files owned by us |
| `scripts/run_experiment.sh` | Foreign GPU process no longer aborts: run is kept and `measurement_valid=false` is written to `.meta.txt`. `--strict-gpu` restores the old abort | Project measurement rule: keep, mark, report |
| `scripts/run_experiment.sh` | Extra witness fields in `.meta.txt`: image digest, podman and toolkit versions, CDI device, `measurement_valid`, foreign PIDs, load average, `/proc/pressure/{cpu,memory,io}`, GPU throttle reasons | Project witness requirements |
| `scripts/run_full_sweep.sh` | Default URL on our port; usage example uses concurrencies `1,4,8,16` | Port block; spec's sweep |
| `scripts/gpu_lock.sh` | **New.** `flock` wrapper; a second run while locked is refused (exit 75). Lock lives in `/tmp/aos-g1/`, shared by all teammates | Stand-in for `aosrun measure`, which isn't installed |
| `scripts/aos_env.sh` → `aos_ensure_podman` | Every script that uses podman first checks that rootless podman can enter its user namespace; if not, it lets `/usr/bin/podman` (4.9.3) create it, then retries | On 6A-21, AppArmor only lets `/usr/bin/podman` create the namespace; Homebrew podman 6.1.3 fails with "failed to reexec: Permission denied" until one exists |
| `quadlet/vllm-qwen15b.container` | **New.** Quadlet unit for the smoke server | M1 artifact `quadlet/*.container` |
| `config/storage.conf` | **New.** Template to move podman image storage to a bigger disk | Home has ~12 GB free |

Unchanged: `run_bench.py`, `evaluators/`, `bench/`, summary scripts, Dockerfile.

## Networking

Both launchers already used `--network=host`, so the servers bind
`127.0.0.1:<port>` directly. Podman's default network (pasta) is never used,
so the old-pasta problem on 6A-21 doesn't affect this framework. The only
place pasta would appear is `podman build`, which is why the build command
uses `--network=host`.

## Still open (not fixable from our account)

- **AppArmor profile** for the Homebrew podman (`/home/linuxbrew/.linuxbrew/Cellar/podman/*/bin/podman`). The scripts work around it, but plain `podman` commands typed by hand can still fail after a reboot; run `/usr/bin/podman unshare true` once if they do.

- **`/models`** isn't mounted, so the launchers still download from Hugging Face
  into `cache/`. Record the model revision/hash in the report.
- **`/scratch/aos/g1`** doesn't exist. Results go to `results/` in the repo.
- **`aosrun` / `aosctl`** aren't installed. `gpu_lock.sh` demonstrates the lock
  behavior for our own runs only; it cannot coordinate with other groups.
- **Quadlet generator** may still point at podman 4.9.3. Check
  `systemctl --user cat <unit> | grep ExecStart` after installing a unit.
- **Harness:** each CSV row has `timestamp_utc` but not `t_mono_ns` /
  `t_wall_iso` as the spec requires. That's a `run_bench.py` change for the
  Benchmarking lead.

## First run on 6A-21

```bash
cd ~/Mars/AdvOS-Project
# One-time: put podman storage on /data (home is on the small root disk)
mkdir -p /data/$USER/containers /data/$USER/aos-cache ~/.config/containers
chmod 700 /data/$USER
sed "s|<BIG_DISK_DIR>|/data/$USER|" config/storage.conf > ~/.config/containers/storage.conf
ln -s /data/$USER/aos-cache cache

./scripts/validate_package.sh
podman build --network=host -f docker/Dockerfile.benchmark -t aos-benchmark:2.0 .

# Terminal 1: server (wait for "Application startup complete")
./scripts/start_vllm.sh --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --served-model qwen25-1.5b --container-name vllm-qwen15b

# Terminal 2: smoke run under the lock
curl -s http://127.0.0.1:31000/v1/models
./scripts/gpu_lock.sh ./scripts/run_experiment.sh \
  --engine vllm --server-container vllm-qwen15b \
  --model-id Qwen/Qwen2.5-1.5B-Instruct --served-model qwen25-1.5b \
  --workload gsm8k --input bench/smoke_gsm8k.jsonl \
  --evaluator-file evaluators/gsm8k.py \
  --concurrency 4 --max-tokens 256 --temperature 0 --seed 42 --tag smoke_c4

# Lock demo for M1 (Terminal 3, while Terminal 2 is running):
./scripts/gpu_lock.sh echo second run     # -> REFUSED ... exit 75

# Stop
./scripts/stop_server.sh vllm-qwen15b
```
