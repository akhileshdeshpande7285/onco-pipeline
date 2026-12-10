"""Open-knowledge lookups (NCBI, Ensembl, UniProt, Open Targets, GDC, cBioPortal).

Every query is logged for the provenance appendix. Statuses:
  live         - answered by the remote API this run
  cache        - answered from the on-disk cache
  offline      - live lookups disabled or skipped by the circuit breaker
  unreachable  - tried and failed (network, HTTP error, timeout)
Lookups never block the pipeline: all stage results come from the in-silico engine / adapters;
knowledge responses are recorded as annotations only.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .core import sha256

UA = {"User-Agent": "oncopipe/2026.1 (research)", "Accept": "application/json"}


class Knowledge:
    def __init__(self, cfg: dict, base_dir: Path):
        k = cfg.get("knowledge", {})
        self.live = k.get("live", True)
        self.timeout = k.get("timeout_s", 4)
        self.cache = base_dir / k.get("cache_dir", ".cache")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log: list[dict] = []
        self._fails = 0

    def _fetch(self, url: str, data: bytes | None = None, headers: dict | None = None) -> dict:
        req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def query(self, stage: str, source: str, label: str, url: str, data: dict | None = None):
        key = sha256(f"{url}|{json.dumps(data, sort_keys=True)}".encode())[:24]
        cpath = self.cache / f"{key}.json"
        t0 = time.time()
        status, result = "offline", None
        if self.live and self._fails < 2:
            try:
                body = json.dumps(data).encode() if data else None
                hdr = {"Content-Type": "application/json"} if data else None
                result = self._fetch(url, body, hdr)
                cpath.write_text(json.dumps(result))
                status, self._fails = "live", 0
            except Exception:
                self._fails += 1
                status = "unreachable"
        if result is None and cpath.exists():
            result, status = json.loads(cpath.read_text()), "cache"
        elif result is None and self._fails >= 2 and status == "offline":
            status = "offline"
        self.log.append({"stage": stage, "source": source, "query": label, "status": status,
                         "ms": int((time.time() - t0) * 1000)})
        return result

    # ---- convenience wrappers (all public, unauthenticated endpoints)
    def ncbi(self, stage, term):
        q = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmode": "json", "retmax": 5})
        return self.query(stage, "ncbi", term, f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{q}")

    def ensembl(self, stage, gene):
        return self.query(stage, "ensembl", gene, f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{gene}?content-type=application/json")

    def uniprot(self, stage, gene):
        q = urllib.parse.urlencode({"query": f"gene_exact:{gene} AND organism_id:9606", "format": "json", "size": 1})
        return self.query(stage, "uniprot", gene, f"https://rest.uniprot.org/uniprotkb/search?{q}")

    def opentargets(self, stage, gene):
        gql = {"query": "query($q:String!){search(queryString:$q,entityNames:[\"target\"],page:{index:0,size:1}){hits{id name}}}",
               "variables": {"q": gene}}
        return self.query(stage, "opentargets", gene, "https://api.platform.opentargets.org/api/v4/graphql", gql)

    def gdc(self, stage, project):
        return self.query(stage, "gdc", project, f"https://api.gdc.cancer.gov/projects/{project}")

    def cbioportal(self, stage, gene, study):
        return self.query(stage, "cbioportal", f"{gene}/{study}", f"https://www.cbioportal.org/api/genes/{gene}")

    def counts(self) -> dict:
        c = {"live": 0, "cache": 0, "offline": 0, "unreachable": 0}
        for e in self.log:
            c[e["status"]] = c.get(e["status"], 0) + 1
        return c
