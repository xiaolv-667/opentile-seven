"""Compile representative signatures without creating a device context."""
import traceback
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from attention import _normalize
from minp import _row_max, _mask
from linear import _weight, _bmm
from fp8 import _expert, _index_reduce, _unpack
from gqa import _delta, _grad_scores

CASES = [
    (_row_max, "*fp16 *fp32 *fp32", [513,1024]),
    (_mask, "*fp16 *i16 *fp32 *i16", [513,-1024,1024]),
    (_bmm, "*fp16 *fp16 *fp32", [64,128,128,1,32,32,32]),
    (_bmm, "*bf16 *bf16 *bf16", [73,24,73,2,32,32,32]),
    (_weight, "*fp16 *fp32 *fp32 *i32 *fp16", [2,4,64,64,True]),
    (_unpack, "*u8 *fp16 i32", [1024]),
    (_expert, "*fp16 *fp32 *fp16 *fp32 *i32 *bf16", [65,256,256]),
    (_index_reduce, "*fp32 *fp32 *fp32 *i32 *i32 *fp32 i32", [32,1,137,4,4,True,True,32]),
    (_normalize, "*fp32 *fp16 *fp16 fp32", [32,1024,32,32]),
    (_normalize, "*fp32 *bf16 *bf16 fp32", [4096,128,0,1024]),
    (_delta, "*fp16 *fp16 *fp32", [128,128]),
    (_grad_scores, "*fp32 *fp32 *fp32 *fp32 *fp16 *fp16 fp32", [73,11,-1,2.0,256]),
]
if __name__ == "__main__":
    import sys
    failures = []
    for fn,types,values in CASES:
        if len(sys.argv)>1 and fn.__name__ not in sys.argv[1:]:
            continue
        name = fn.__name__
        print("BEGIN",name,values,flush=True)
        try:
            sig = dict(zip(fn.arg_names,types.split()+["constexpr"]*len(values),strict=True))
            attrs = {(i,):[["tt.divisibility",16]] for i,x in enumerate(types.split()) if x.startswith("*")}
            src = ASTSource(fn,signature=sig, constexprs=dict(zip(fn.arg_names[-len(values):],values)),attrs=attrs)
            kernel = triton.compile(src,target=GPUTarget("opentile_ascend","Ascend950PR_9579",32),
                                    options={"autoblockify":False})
            assert all(kernel.asm.get(k) for k in ("ttir","opentile","opentileir","npubin"))
            print("COMPILED", name,len(kernel.asm["npubin"]),flush=True)
        except Exception:
            traceback.print_exc()
            failures.append(name)
    print("FAILED", failures)
    sys.exit(bool(failures))
