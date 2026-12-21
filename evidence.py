"""Summarize unmodified verifier outputs and validate staged compiler products."""
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter,defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
results = root / "results"
expected = dict(minp=8, ssd=6, moe=14, index=18, mla=26, nsa=3, gqa=16)
records = []
for run in ["minp_ssd_nsa_gqa_mla","moe_index"]:
    records.extend(json.loads((results / f"npu-manifest-{run}.json").read_text()))
assert all(r["device"]=="npu" and r["status"]=="PASS" for r in records)
assert len(set((r["op"],r["case"]) for r in records))==len(records)
assert Counter(r["op"] for r in records)==expected

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

kernels=defaultdict(list)
# Triton and the target-specific debug writer use different dump keys.
binaries = {digest(path) for path in (root/"dumps").glob("*/*.npubin")}
for obj in sorted((root / "dumps").glob("*/*.o")):
    siblings = [obj.with_suffix(ext) for ext in [".ttir.mlir",".opentile.mlir",".opentileir.mlir"]]
    assert all(path.is_file() and path.stat().st_size for path in siblings), obj
    assert obj.read_bytes()[:4]==b"\x7fELF" and digest(obj) in binaries,obj
    kernels[obj.stem].append({"directory":obj.parent.name,"sha256":digest(obj)})
assert {"_row_max","_mask","_unpack","_index_reduce","_expert","_bmm","_weight","_normalize","_delta","_grad_scores"} <= set(kernels)
tests={}
verdicts = {}
for xml in [results/"test_minp.xml",results/"edge.xml",results/"edge-recheck.xml"]:
    if not xml.exists():
        continue
    if xml.name == "edge-recheck.xml" and xml.stat().st_mtime < (results/"edge.xml").stat().st_mtime:
        continue
    nodes = ET.parse(xml).findall(".//testcase")
    for node in nodes:
        verdicts[(node.get("classname"),node.get("name"))] = not any(
            node.find(tag) is not None for tag in ["failure","skipped","error"])
    tests[xml.name]={"total":len(nodes),"failed_or_skipped":[node.attrib["name"] for node in nodes
        if any(node.find(tag) is not None for tag in ["failure","skipped","error"])]}
assert len(verdicts) == 103 and all(verdicts.values()), [k for k,v in verdicts.items() if not v]
extra=json.loads((results/"ssd-extra.json").read_text())
assert all(r["status"]=="PASS" and r["device"]=="npu" for r in extra)
ssd=defaultdict(set)
for r in records+extra:
    if r["op"]=="ssd":
        ssd[r["case"]].add(r["seed"])
assert len(ssd)==6 and all(len(seeds)==3 for seeds in ssd.values())
smoke=json.loads((results/"npu-smoke-minp_ssd_moe_index_mla_nsa_gqa.json").read_text())
assert {r["op"] for r in smoke if r["device"]=="npu" and r["status"]=="PASS"} == set(expected)
summary = dict(manifest=expected, count=len(records), target="opentile_ascend", tests=tests,
               extra_ssd_runs=len(extra), adapter_smoke=len(smoke),
               unique_regressions_passed=len(verdicts),
               sources={src.name:digest(src) for src in sorted((root/"src").glob("*.py"))},
               artifacts={name:len(items) for name,items in kernels.items()})
print(json.dumps(summary,indent=2))
(results/"summary.json").write_text(json.dumps(summary,indent=2))
(results/"objects.json").write_text(json.dumps(kernels,indent=2))
