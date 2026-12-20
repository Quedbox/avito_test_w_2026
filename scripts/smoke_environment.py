import ctypes
import json
import os
import platform

from avito_rank import config as C
from avito_rank.features.tabular import build_tabular, raw_day
from avito_rank.metrics import ndcg
from avito_rank.train import fit, predict


class Memory(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong),
        ("load", ctypes.c_ulong),
        ("total", ctypes.c_ulonglong),
        ("avail", ctypes.c_ulonglong),
        ("page", ctypes.c_ulonglong),
        ("avail_page", ctypes.c_ulonglong),
        ("virtual", ctypes.c_ulonglong),
        ("avail_virtual", ctypes.c_ulonglong),
        ("extended", ctypes.c_ulonglong),
    ]


m = Memory()
m.length = ctypes.sizeof(m)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
print(
    "RAM GB total/available",
    m.total / 2**30,
    m.avail / 2**30,
    "CPU",
    os.cpu_count(),
    flush=True,
)
for d in [2, 3]:
    df = raw_day("train", d, [*C.KEYS, "day", "pctr", "target"])
    assert df.groupby("search_id").day.nunique().max() == 1
    print("BASELINE", d, len(df), df.search_id.nunique(), ndcg(df, "pctr"), flush=True)
x = raw_day("train", 0)
ids = x.search_id.drop_duplicates().iloc[:1500]
x = x[x.search_id.isin(ids)].reset_index(drop=True)
f = build_tabular(x)
print("SMOKE", f.shape, flush=True)
b = fit(f, "cat_norm", 20, 6, True)
print("GPU OK", predict(b, f)[:5], flush=True)
(C.METADATA / "environment.json").write_text(
    json.dumps(
        {
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "ram_gb": m.total / 2**30,
            "python": platform.python_version(),
            "catboost_gpu_smoke": True,
        },
        indent=2,
    )
)
