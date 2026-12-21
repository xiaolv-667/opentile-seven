"""Two additional correctness seeds for each of the six SSD manifest cases."""
import json
import zlib
from verify import check, cases, cpu, Path, os
assert not cpu
rows = []
for label,w in cases("ssd","manifest"):
    for delta in (1,2):
        seed = (zlib.crc32(("ssd"+label).encode())+delta) % 2**32
        result = check("ssd",w,seed)
        rows.append(dict(op="ssd",case=label,seed=seed,physical=os.environ["TILEOPS_PHYSICAL_DEVICE"],
                         device="npu",status="PASS",**result))
        print("PASS",label,seed)
assert len(rows)==12
(Path(__file__).resolve().parents[1]/"results"/"ssd-extra.json").write_text(json.dumps(rows,indent=2))
