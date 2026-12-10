# ONCOPIPE 2026.1 — research use only, NOT a clinical device
Raw reads → 12 sub-pipelines → privacy firewall on every crossing → GCAM-Net (numpy) → 11-page structural PDF + poster.

    pip install -r requirements.txt
    python -m oncopipe run -c config/pipeline.yaml     # outputs/runs/<run>/report/*.pdf
    python -m oncopipe selftest | stage <key> | list-tools | verify-ledger | report --from <run dir>

**All molecular data are simulated** by deterministic in-silico engines (same run id + seed = same result). Real tools run only when
you add an adapter (adapters/README.md). The training cohort is synthetic, so model metrics describe the simulator, not biology.
DP is Laplace per declared field (ε per field, not a composed budget). Secrets: ONCOPIPE_KEY env var or outputs/.oncopipe_key (0600).
