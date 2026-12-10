"""Core runtime: configuration, run context, privacy zones, firewall and audit ledger.

Zone lattice (data may only move to the same or the next zone, never down):
    raw -> deidentified -> aggregate -> model -> report
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VERSION = "2026.1"
ZONES = ["raw", "deidentified", "aggregate", "model", "report"]
ZONE_SHORT = {"raw": "raw", "deidentified": "deid", "aggregate": "agg", "model": "model", "report": "report"}


class FirewallViolation(RuntimeError):
    """Raised (fail-closed) when a crossing would leak identifiers or downgrade a zone."""


# --------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict:
    import yaml

    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path)
    return cfg


def canonical(obj) -> bytes:
    """Canonical JSON serialisation (sorted keys, no whitespace, numpy aware)."""

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.str_,)):
            return str(o)
        raise TypeError(f"not serialisable: {type(o)}")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=default).encode()


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def seed_for(base_seed: int, *names: str) -> int:
    h = hashlib.sha256(("|".join([str(base_seed), *names])).encode()).digest()
    return int.from_bytes(h[:8], "big") % (2**32)


# --------------------------------------------------------------------------- ledger
class Ledger:
    """Hash-chained, HMAC-signed, append-only JSONL ledger."""

    def __init__(self, path: Path, key: bytes, resume: bool = False):
        self.path, self.key = Path(path), key
        self.entries: list[dict] = []
        if self.path.exists():
            if resume:
                self.entries = [json.loads(l) for l in open(self.path)]
            else:
                self.path.unlink()

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else "0" * 64

    def append(self, **fields) -> dict:
        entry = {"idx": len(self.entries) + 1, "ts": round(time.time(), 3), "prev": self.head, **fields}
        body = canonical(entry)
        entry["hash"] = sha256(body)
        entry["sig"] = hmac.new(self.key, body, hashlib.sha256).hexdigest()
        self.entries.append(entry)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    @staticmethod
    def verify_file(path: Path, key: bytes) -> tuple[bool, int, str]:
        prev, n = "0" * 64, 0
        with open(path) as fh:
            for line in fh:
                e = json.loads(line)
                h, sig = e.pop("hash"), e.pop("sig")
                body = canonical(e)
                if e["prev"] != prev or sha256(body) != h:
                    return False, n, f"chain broken at entry {e['idx']}"
                if not hmac.compare_digest(sig, hmac.new(key, body, hashlib.sha256).hexdigest()):
                    return False, n, f"bad signature at entry {e['idx']}"
                prev, n = h, n + 1
        return True, n, prev


# --------------------------------------------------------------------------- PHI scanner
PHI_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "mrn": re.compile(r"\bMRN[-:\s]?\d{5,}\b", re.I),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,2}[-.\s])?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"),
    "dob": re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "zip": re.compile(r"\bZIP\s*:?\s*\d{5}(?:-\d{4})?\b", re.I),
    "street": re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s(?:St|Ave|Rd|Blvd|Dr|Ln)\b"),
}


def scan_phi(text: str, declared_names: list[str] | None = None) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for cls, rx in PHI_PATTERNS.items():
        found = [m.group(0) for m in rx.finditer(text)]
        if found:
            hits[cls] = found
    for nm in declared_names or []:
        if nm and nm.lower() in text.lower():
            hits.setdefault("name", []).append(nm)
    return hits


def redact_phi(text: str, declared_names: list[str] | None = None) -> tuple[str, set[str]]:
    classes: set[str] = set()
    for cls, rx in PHI_PATTERNS.items():
        text, n = rx.subn(f"[{cls.upper()}]", text)
        if n:
            classes.add(cls)
    for nm in declared_names or []:
        if nm:
            text, n = re.subn(re.escape(nm), "[NAME]", text, flags=re.I)
            if n:
                classes.add("name")
    return text, classes


# --------------------------------------------------------------------------- firewall
@dataclass
class DPSpec:
    """Differential-privacy declaration for a stage artifact: field -> (lo, hi) public range."""

    fields: dict[str, tuple[float, float]] = field(default_factory=dict)
    integer: set[str] = field(default_factory=set)


class Firewall:
    def __init__(self, cfg: dict, key: bytes, ledger: Ledger, vault_path: Path, rng: np.random.Generator):
        self.cfg, self.key, self.ledger, self.vault_path, self.rng = cfg, key, ledger, vault_path, rng
        p = cfg["privacy"]
        self.k_min, self.eps, self.sens_frac = p["k_min"], p["epsilon"], p["dp_sensitivity_fraction"]
        self.fail_closed = p.get("fail_closed", True)
        ids = cfg["case"]["identifiers"]
        nm = ids.get("name", "")
        self.declared_names = [nm] + nm.split() if nm else []
        self.blocked_classes: set[str] = set()
        self.pseudonymised = 0
        self.dp_fields = 0
        self.quarantined = 0
        self.vault: dict[str, str] = {}
        self.k_value: int | None = None

    # -- pseudonymisation
    def token(self, value: str, label: str) -> str:
        t = "PT-" + hmac.new(self.key, f"{label}|{value}".encode(), hashlib.sha256).hexdigest()[:12].upper()
        self.vault[t] = value
        self.pseudonymised += 1
        return t

    def write_vault(self):
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.vault_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(self.vault, fh, indent=1)

    # -- quasi-identifiers
    @staticmethod
    def generalise(age: int, zip5: str, sex: str, stage: str) -> tuple:
        band = f"{(age // 10) * 10}-{(age // 10) * 10 + 9}"
        stage_group = "I" if stage.startswith("I") and not stage.startswith(("II", "IV")) else (
            "II" if stage.startswith("II") and not stage.startswith("III") else ("III" if stage.startswith("III") else "IV"))
        return (band, zip5[:3] + "**", sex, stage_group)

    def k_anonymity(self, qi: tuple, population_qi: list[tuple]) -> int:
        return 1 + sum(1 for q in population_qi if q == qi)

    # -- differential privacy
    def apply_dp(self, payload: dict, spec: DPSpec) -> int:
        n = 0
        for f, (lo, hi) in spec.fields.items():
            if f not in payload or not isinstance(payload[f], (int, float)):
                continue
            delta = (hi - lo) * self.sens_frac
            noisy = float(payload[f]) + float(self.rng.laplace(0.0, delta / self.eps))
            noisy = min(max(noisy, lo), hi)
            payload[f] = int(round(noisy)) if f in spec.integer else round(noisy, 5)
            n += 1
        self.dp_fields += n
        payload["_dp"] = {"mechanism": "laplace", "epsilon_per_field": self.eps, "fields": sorted(spec.fields), "n": n}
        return n

    # -- the crossing
    def cross(self, stage: str, payload: dict, src: str, dst: str, dp: DPSpec | None, qi_k: int | None) -> dict:
        si, di = ZONES.index(src), ZONES.index(dst)
        if di < si:
            raise FirewallViolation(f"zone downgrade {src}->{dst} refused for {stage}")
        out = copy.deepcopy(payload)

        if src == "raw" and dst != "raw":
            out = self._deidentify(out)

        if di >= ZONES.index("aggregate"):
            k = qi_k if qi_k is not None else self.k_value
            if k is None or k < self.k_min:
                self.quarantined += 1
                if self.fail_closed:
                    raise FirewallViolation(f"k-anonymity {k} < {self.k_min}; {stage} quarantined")
            out["_k"] = k
            if dp:
                self.apply_dp(out, dp)

        # fail-closed egress scan on everything that has left the raw zone
        if dst != "raw":
            hits = scan_phi(json.dumps(out, default=str), self.declared_names)
            if hits:
                self.blocked_classes |= set(hits)
                if self.fail_closed:
                    raise FirewallViolation(f"PHI {sorted(hits)} detected in {stage} egress ({src}->{dst})")
        return out

    def _deidentify(self, payload: dict) -> dict:
        ident = payload.pop("identifiers", None)
        notes = payload.pop("notes", None)
        if ident:
            payload["patient_token"] = self.token(ident["mrn"], "patient")
            for k, v in ident.items():
                if k in ("dob", "zip"):
                    self.blocked_classes.add(k)
            for k in ("name", "mrn", "email", "phone", "address"):
                if k in ident:
                    self.blocked_classes.add({"name": "name", "mrn": "mrn", "email": "email", "phone": "phone", "address": "street"}[k])
            self.pseudonymised += len(ident) - 1
        if notes:
            clean, classes = redact_phi(notes, self.declared_names)
            payload["notes_redacted"] = clean
            self.blocked_classes |= classes
        return payload


# --------------------------------------------------------------------------- context
@dataclass
class RunContext:
    cfg: dict
    run_dir: Path
    key: bytes
    ledger: Ledger
    firewall: Firewall
    seed: int
    artifacts: dict[str, dict] = field(default_factory=dict)
    meta: dict[str, dict] = field(default_factory=dict)
    knowledge: object = None
    tools: object = None

    def rng(self, *names: str) -> np.random.Generator:
        return np.random.default_rng(seed_for(self.seed, *names))

    def load(self, stage: str) -> dict:
        """Downstream stages may only read *sealed* artifacts."""
        if stage not in self.artifacts:
            art_path = self.run_dir / "artifacts" / f"{stage}.json"
            if not art_path.exists():
                raise KeyError(f"artifact {stage} not available")
            self.artifacts[stage] = json.load(open(art_path))["payload"]
        return self.artifacts[stage]


def get_key(run_dir: Path) -> bytes:
    env = os.environ.get("ONCOPIPE_KEY")
    if env:
        return env.encode()
    kp = run_dir.parent.parent / ".oncopipe_key"
    if kp.exists():
        return kp.read_bytes()
    kp.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    fd = os.open(kp, os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    return key
