import numpy as np
from oncopipe import nn, tools
from oncopipe.core import scan_phi, Ledger

def test_gradients(): assert nn.grad_check()[0]
def test_params(): assert nn.GCAMNet(0).n_params == 27034
def test_catalog(): assert tools.summary()["n_tools"] == 105 and tools.summary()["n_domains"] == 33
def test_phi(): assert "email" in scan_phi("a@b.org") and not scan_phi("TMB 2.8")
def test_ledger(tmp_path):
    L = Ledger(tmp_path / "l.jsonl", b"k"); L.append(a=1); L.append(b=2)
    assert Ledger.verify_file(tmp_path / "l.jsonl", b"k")[0]
    t = (tmp_path / "l.jsonl").read_text().replace('"a": 1', '"a": 9'); (tmp_path / "l.jsonl").write_text(t)
    assert not Ledger.verify_file(tmp_path / "l.jsonl", b"k")[0]
