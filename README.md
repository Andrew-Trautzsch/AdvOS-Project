# AdvOS Project — Group Mars (g1)

Containerized open-weight LLM inference on the shared A40 cluster.
_Fall 2026 · CS7/63201 Advanced Operating Systems_

| | |
|---|---|
| Group | **Mars** (g1) |
| Node | `6A-{20, 21}.arc.kent.edu` |
| Scratch (write here only) | `/scratch/aos/g1/` |
| Models (read-only) | `/models/` |
| Research question(s) | _<fill in: RQ?>_ |

**Team**
- Infrastructure & Container Lead — `Andrew Trautzsch`
- Inference & Benchmarking Lead — `Hao Zhou`
- Evaluation & Analysis Lead — `Joao Vitor Macambira Donaton`

---

## Connecting

Login shell note: the cluster drops you into `sh` (dash). Run `bash` first so
normal bash builtins and our scripts behave as expected.

```vpn
# 1. Connect to VPN
Use global protect to connect to vpn-arc.kent.edu with _stu email
```sh
# 2. SSH in
ssh <user>@<login-host>          # <-- fill in your login host / jump host
#    (from there, hop to the assigned node if needed)
ssh 6A-{20, 21}.arc.kent.edu

# 3. switch to bash
bash

# 4. go to the repo
cd ~/Mars/AdvOS-Project
```

_<fill in anything cluster-specific: VPN, key setup, jump host, etc.>_

---

## Initial environment check

`docs/initCheck.sh` is a read-only probe of the weeks 0–3 prerequisites
(host/OS, GPU + driver + CUDA, cgroup v2 delegation, podman + Quadlet, CDI
GPU device names, `/models` + `/scratch`, port block, git + python). It
changes nothing and takes no lock.

```sh
cd ~/Mars/AdvOS-Project/docs
bash initCheck.sh -g 1 | tee output.txt
```

- `-g 1` sets our group number (enables the port-block and `/scratch` checks).
- `| tee output.txt` prints to the screen **and** saves a copy to `output.txt`.
- Run it on the **GPU node** — on a login node the GPU section reports "not found".

Review any line marked `not found` / `not mounted` / `<unset>` before M1.

---

## Current status (weeks 0–3 blockers)

Confirmed healthy on 6A-20: NVIDIA A40, driver 580.173.02, CUDA 13.0,
cgroup v2 unified with `cpu memory pids` delegated, port block free.

Waiting on staff provisioning (no root, no module system on the node):
- [ ] **podman** (brings Quadlet) — not installed
- [ ] **nvidia-container-toolkit** + published **CDI spec** (`nvidia.com/gpu`) — not present
- [ ] **subuid/subgid** range for our user — not set (needed for rootless)
- [ ] `/models` (read-only) and `/scratch/aos/g1` — not mounted yet

Later-milestone items (M5 / reservations): `aosctl`, `aosrun`, booked slots.

---

## Repo layout

```
AdvOS-Project/
├── README.md              # this file
├── docs/
│   ├── initCheck.sh       # read-only environment check
│   └── output.txt         # committed check output (M0 artifact)
├── quadlet/               # Podman Quadlet unit files (M1/M2)
├── bench/                 # benchmark queries + harness (M3)
└── eval/                  # rubric + labels (M4)
```

## Cluster rules (do not violate)

- Write outputs to `/scratch/aos/g1/` **only**. `/models` is read-only.
- Do **not** commit model weights or scratch outputs to git (see `.gitignore`).
- Never change driver state directly — use `aosctl` inside a reservation.
- Measurement runs go through `aosrun measure` (holds the node lock); use
  `CLOCK_MONOTONIC` for all timing.# AdvOS-Project
Fall 2026 Advanced Operating Systems Project
