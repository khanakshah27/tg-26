# Red-team lab guide (defensive, lab-only)

**What TrustGuard does and does not do.** TrustGuard **never launches attacks** and does not drive Metasploit or any other offensive tool.
It can *consume* labelled traffic that you recorded yourself in an isolated lab you own, and it can import tool metadata as a low-authority knowledge source.
Generating the traffic is up to you and the tools your lab course or team already uses (the open-source Metasploit Framework is one common choice; follow
its own documentation at https://docs.metasploit.com/). This repository intentionally ships no attack code, no module list and no payloads.

> This is a deliberate narrowing of the original plan (a Metasploit RPC runner). Without a real capture the app uses a **mock lab**, always labelled `mock-metasploit`.

## 1. Build an isolated lab
1. Use a **host-only** (or otherwise fully isolated) virtual network with no route to the internet or to production networks, e.g. `192.168.56.0/24`.
2. Put a deliberately vulnerable target VM on it (for example a Metasploitable-style image) and a machine you operate. Only machines you own.
3. Take a snapshot so you can reset the targets.

## 2. Record traffic
Capture on the lab interface with any packet-capture tool and save a **classic pcap** (not pcapng), one scenario per file (scan, login guessing, web attack,
beaconing, normal browsing). Flood captures (DoS / DDoS) come from separate tools; import them the same way.

## 3. Describe the capture
Next to each file add a small JSON with the same base name:

```json
{ "family": "PortScan", "targets": ["192.168.56.101"], "source": "my-lab-2026-12" }
```
`family` must be one of `Benign, DoS, DDoS, PortScan, BruteForce, WebExploit, Botnet`. Flows touching a target get that label; other flows are `Benign`.
CSV files already in the 13-feature schema (see `trustguard/config.py`, columns + `label`) work too. Put files in `data/redteam_captures/`.

## 4. Unlock imports (code-enforced guardrails)
Imports are refused unless **all** of these hold:
* `TRUSTGUARD_REDTEAM_I_OWN_THESE_TARGETS=yes` is set in the environment;
* every declared target is a private / loopback / link-local address;
* every target is listed in `redteam_allowlist.yaml` (ranges wider than /24 and public addresses are ignored).

Each accept or refusal is appended to `data/redteam_audit.jsonl`.

## 5. Use it
* UI: **Red-team lab** → pick a capture → *Import* → *Feed to TrustGuard*, optionally with label-flip / hidden-trigger poisoning on top; see the Judge's verdict and the *Why?* drawer.
* Experiments: `python scripts/run_experiments.py --dataset metasploit` uses imported captures (sessions = phases; the drift knob moves from the first to the last session),
  or the labelled **mock fixtures** in `data/redteam_samples/` when there are none (the script prints which).
* Knowledge base: `trustguard.redteam.kb_import.import_metadata` ingests tool-module metadata you supply (JSON list of `name`, `description`, optional `cves`, `family`) as signed
  entries with `source="metasploit"`, whose authority prior (0.40) is far below MITRE / NVD / CISA KEV: an offensive tool's descriptions are not authoritative evidence.

## Honest limitations
* Lab traffic has different statistics from production traffic; a detector trained or tested on it will not transfer unchanged.
* The built-in flow builder handles classic pcap, Ethernet/IPv4, TCP/UDP only; for anything else export flows with CICFlowMeter or similar and import the CSV.
* Mock data is synthetic, produced by the project's own generator. It is never real Metasploit output and the UI says so.
