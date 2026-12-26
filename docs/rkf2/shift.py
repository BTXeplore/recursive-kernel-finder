"""RKF2 A2 interrupt study. No arguments runs an authorized 1-NPU batch.
Use --dry-run for the offline protocol check. Synthetic FP32 inputs only.
"""
from array import array
import base64
import ctypes as C
import hashlib
import io
import itertools
import json
import lzma
import math
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import tempfile
import time

ACL_FLOAT, ACL_FORMAT_ND = 0, 2
ACL_MEM_MALLOC_NORMAL_ONLY = 2
ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST = 1, 2
ACL_MODEL_RI_CAPTURE_MODE_GLOBAL = 0
ACL_EVENT_TIME_LINE = 0x8
NS = [497, 503, 510, 511, 512, 513]
tick = time.monotonic_ns


def design():
    """Thirty reference launches, five shuffled interruption blocks, seven tail probes."""
    rng=random.Random(915272)
    kinds=list("NWPIHCR")
    inserts=list("N"*30)
    for _ in range(5):
        part=kinds[:]
        rng.shuffle(part)
        inserts.extend(part)
    inserts.extend('N'*7)
    # Change capture starts of 19..23 by moving exactly 16 operations.
    shifts=[0]*30+[0,16]*21
    tail=shifts[30:]
    rng.shuffle(tail)
    shifts[30:]=tail
    rows=[]
    for block in range(3):
        cells=list(itertools.product(NS,range(4)))
        rng.shuffle(cells)
        for n,m in cells:
            i=len(rows)
            rows.append([i,n,m,rng.randrange(1,2**30),rng.randrange(1,2**30),
                         rng.randrange(2),shifts[i],inserts[i]])
    return rows


def positions(n, shift):
    return [*range(16,144,16),*range(240,336,16),352+n%16,400,416,
            432,n,*[v-shift for v in range(560,640,16)],656+n%16,*range(704,896,16)]


def captures(pad, mode, shift):
    def group(add, split):
        return [(False, k, add) for k in ([47, 49] if split else [96])]

    def tests(k):
        return [(True, 16, False)] * k

    def silent(n):
        return [(False, n, False)]

    r = pad % 16
    plan = (silent(16) + tests(8) + group(mode >= 2, mode & 1) + tests(6)
            + silent(16+r) + tests(1) + silent(32-r) + tests(3)
            + silent(pad-448) + tests(1) + silent(544-pad-shift) + tests(5)
            + silent(16+r+shift) + tests(1) + silent(32-r) + tests(12)
            + group(mode < 2, not mode & 1))
    n, adds, pos = 0, 0, []
    for test, count, add in plan:
        if test:
            pos.append(n)
        if count <= 0:
            raise ValueError("bad pad")
        n += count
        adds += count * add
    if (len(plan), n, adds, pos) != (47, 992, 96, positions(pad,shift)):
        raise ValueError("bad plan")
    return plan


P, I, U, N = C.c_void_p, C.c_int, C.c_uint32, C.c_size_t
L, Q, F, S = C.c_int64, C.c_uint64, C.c_float, C.c_char_p
PP, PL, PQ = C.POINTER(P), C.POINTER(L), C.POINTER(Q)
ref = C.byref


def bind():
    libs = [C.CDLL(name, mode=C.RTLD_GLOBAL) for name in
            ("libascendcl.so", "libnnopbase.so", "libopapi.so")]
    api = {}

    def fn(name, *args, result=I):
        for lib in libs:
            f = getattr(lib, name, None)
            if f is not None:
                f.argtypes, f.restype = list(args), result
                api[name] = f
                return
        raise RuntimeError("missing CANN symbol " + name)

    fn("aclInit", S)
    fn("aclFinalize")
    fn("aclrtGetDeviceCount", C.POINTER(U))
    fn("aclrtSetDevice", I)
    fn("aclrtResetDevice", I)
    fn("aclrtGetSocName", result=S)
    fn("aclrtCreateStream", PP)
    fn("aclrtDestroyStream", P)
    fn("aclrtSynchronizeStream", P)
    fn("aclrtCreateEventExWithFlag", PP, U)
    fn("aclrtDestroyEvent", P)
    fn("aclrtRecordEvent", P, P)
    fn("aclrtEventElapsedTime", C.POINTER(F), P, P)
    fn("aclrtMalloc", PP, N, I)
    fn("aclrtFree", P)
    fn("aclrtMemcpy", P, N, P, N, I)
    fn("aclrtMemset", P, N, I, N)
    fn("aclCreateTensor", PL, Q, I, PL, L, I, PL, Q, P, result=P)
    fn("aclDestroyTensor", P)
    fn("aclCreateScalar", P, I, result=P)
    fn("aclDestroyScalar", P)
    fn("aclnnMulGetWorkspaceSize", P, P, P, PQ, PP)
    fn("aclnnAddGetWorkspaceSize", P, P, P, P, PQ, PP)
    fn("aclnnMul", P, Q, P, P)
    fn("aclnnAdd", P, Q, P, P)
    fn("aclmdlRICaptureBegin", P, I)
    fn("aclmdlRICaptureEnd", P, PP)
    fn("aclmdlRIExecuteAsync", P, P)
    fn("aclmdlRIDebugJsonPrint", P, S, U)
    fn("aclmdlRIDestroy", P)
    return api


def trial(seed, pad, mode, audit_seed, measure_seed, first, shift, role, report):
    plan = captures(pad, mode, shift)
    audit_rng, rng = random.Random(audit_seed), random.Random(measure_seed)
    api = bind()

    def ok(name, *args):
        rc = api[name](*args)
        if rc:
            raise RuntimeError("%s failed (%d)" % (name, rc))

    def handle(name, *args):
        p = P()
        ok(name, ref(p), *args)
        if not p.value:
            raise RuntimeError(name + " returned null")
        return p

    print("INIT")
    ok("aclInit", None)
    print("QUERY")
    count = U()
    ok("aclrtGetDeviceCount", ref(count))
    print("DEVICE", count.value)
    if count.value != 1:
        raise RuntimeError("expected one device")
    ok("aclrtSetDevice", 0)
    report['soc']=api["aclrtGetSocName"]().decode()
    if role=='I':
        ok('aclrtResetDevice',0)
        ok('aclFinalize')
        return
    print("STREAM")
    stream = handle("aclrtCreateStream")
    print("EVENTS")
    ea, eb = [handle("aclrtCreateEventExWithFlag", ACL_EVENT_TIME_LINE) for _ in range(2)]
    print("SOC", api["aclrtGetSocName"]().decode(), "seed", seed, "pad", pad)
    print("BEGIN WARM")
    n = 96 * 4096
    x = array("f", (1 + j % 253 for j in range(n)))
    y = array("f", (1 + (j * 5) % 251 for j in range(n)))
    if x.itemsize != 4:
        raise RuntimeError("expected FP32")
    expect = [array("f", (a*b for a, b in zip(x, y))), array("f", (a+b for a, b in zip(x, y)))]
    z = array("f", [0]) * n
    size = n * 4
    shape, stride = (L * 2)(96, 4096), (L * 2)(4096, 1)
    data, tensors = [], []
    for _ in range(3):
        d = handle("aclrtMalloc", size, ACL_MEM_MALLOC_NORMAL_ONLY)
        t = api["aclCreateTensor"](shape, 2, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 2, d)
        if not t:
            raise RuntimeError("null tensor")
        data.append(d)
        tensors.append(t)
    print("COPY")
    for d, host in zip(data, (x, y)):
        ok("aclrtMemcpy", d, size, host.buffer_info()[0], size, ACL_MEMCPY_HOST_TO_DEVICE)

    def check(add=False):
        ok("aclrtMemcpy", z.buffer_info()[0], size, data[2], size, ACL_MEMCPY_DEVICE_TO_HOST)
        if z != expect[add]:
            raise RuntimeError("BAD OUTPUT")

    def sync():
        ok("aclrtSynchronizeStream", stream)

    ws, cap = [None, None], [None, None]
    one, alpha = F(1), None

    def launch(add=False):
        k, ex = Q(), P()
        op = "aclnnAdd" if add else "aclnnMul"
        args = [tensors[0], tensors[1], alpha, tensors[2]] if add else tensors
        ok(op + "GetWorkspaceSize", *args, ref(k), ref(ex))
        if cap[add] is None:
            cap[add] = k.value
            if k.value:
                ws[add] = handle("aclrtMalloc", k.value, ACL_MEM_MALLOC_NORMAL_ONLY)
        if k.value != cap[add] or not ex.value:
            raise RuntimeError("workspace or executor mismatch")
        ok(op, ws[add], k.value, ex, stream)

    print("MUL")
    for _ in range(32):
        launch()
    sync()
    check()
    print("WARM 4096 scratch", cap[0])
    print("ADD")
    alpha = api["aclCreateScalar"](ref(one), ACL_FLOAT)
    if not alpha:
        raise RuntimeError("null scalar")
    for _ in range(32):
        launch(True)
    sync()
    check(True)
    print("ADD scratch", cap[1])
    launch()
    sync()
    check()
    print("MOD2M", *(d.value % 2097152 for d in data), "mode", mode)
    gs, pre, pos = [], [], 0
    capture_times=[]
    if role=='H':
        plan=[]
    for test, length, add in plan:
        started=tick()
        if test:
            print("T", len(gs), pos)
        else:
            print("PAD", length, int(add))
        sync()
        ok("aclmdlRICaptureBegin", stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL)
        for _ in range(length):
            launch(add)
        graph = P()
        ok("aclmdlRICaptureEnd", stream, ref(graph))
        if not graph.value:
            raise RuntimeError("null capture")
        sync()
        if test:
            capture_times.append(tick()-started)
        (gs if test else pre).append(graph)
        pos += length

    run = api["aclmdlRIExecuteAsync"]

    def many(g, reps):
        for _ in range(reps):
            rc = run(g, stream)
            if rc:
                raise RuntimeError("aclmdlRIExecuteAsync failed (%d)" % rc)

    def elapsed():
        ms = F()
        ok("aclrtEventElapsedTime", ref(ms), ea, eb)
        ns = math.floor(ms.value * 1e6 + 0.5)
        if ns <= 0:
            raise RuntimeError("nonpositive event interval")
        return ns

    if role=='R':
        # Same captures as C, with first replay of all 37 targets and an audit.
        for g in gs:
            many(g,1)
            sync()
        check()

    if role=='S':
        report['addr_mod']=[d.value%2097152 for d in data]
        report['capture_ns']=capture_times
        report['audit']=[]
        reference=expect[0].tobytes()
        order=list(range(37))
        audit_rng.shuffle(order)
        for j in order:
            start=tick()
            ok("aclrtMemset", data[2], size, 0, size)
            many(gs[j],1)
            sync()
            ok("aclrtMemcpy", z.buffer_info()[0],size,data[2],size,ACL_MEMCPY_DEVICE_TO_HOST)
            if z.tobytes()!=reference:
                raise RuntimeError('candidate mismatch')
            report['audit'].append([j,tick()-start])

        # Three live routes. F=default, D=productive dual, G=guarded dual.
        # All use exactly 64 blocks of 64 replays, with one sync per block.
        # Route work starts before selecting the graph and ends after the update.
        schedule=bill_order(audit_seed)
        ledger=[]
        e1=[0,0,0]
        e2=[0,0,0]
        explore=[False,True,False]
        choose=[False,False,False]
        for r,tags in enumerate(schedule):
            for tag in tags:
                start=tick()
                if tag==0:
                    j=25
                else:
                    j=25+int((2<=r<4 and explore[tag]) or (r>=4 and choose[tag]))
                many(gs[j],64)
                sync()
                if tag:
                    sample=tick()-start
                    if r<2:
                        e1[tag]+=sample
                        if r==1 and tag==2:
                            explore[tag]=e1[tag]>7744000
                    elif r<4:
                        e2[tag]+=sample
                        if r==3:
                            choose[tag]=explore[tag] and e1[tag]-e2[tag]>307200
                else:
                    sample=0
                total=tick()-start
                ledger.append([r,tag,j,sample,total])
        check()
        report['ledger']=ledger

        # Independent phase panel. No timing is fed back into the routes.
        prices=[]
        for sham in (first,1-first):
            for rep in range(-2,12):
                indices=list(range(37))
                rng.shuffle(indices)
                ev=rep%2==0
                one=[]
                for j in indices:
                    g=gs[0 if sham else j]
                    many(g,1)
                    sync()
                    if ev:
                        ok("aclrtRecordEvent",ea,stream)
                    start=tick()
                    many(g,4)
                    end=tick()
                    if ev:
                        ok("aclrtRecordEvent",eb,stream)
                    sync()
                    stop=tick()
                    if rep>=0:
                        one.append([j,elapsed() if ev else -1,stop-start,end-start])
                if rep>=0:
                    prices.append([sham,rep,one])
            check()
        report['prices']=prices

    if role in ('R','S','C'):
        topology=[]
        for name,graphs in (('target',gs),('pad',pre)):
            for j,g in enumerate(graphs):
                path=Path("graph_%s_%d.json"%(name,j))
                ok("aclmdlRIDebugJsonPrint",g,str(path).encode(),0)
                tasks=json.loads(path.read_bytes())
                extra=tasks[-1]['args']['Task Type']=='NOTIFY_RECORD'
                kernel=tasks[:-1] if extra else tasks
                hdr=tasks[0]['args']
                names=sorted({(x['name'],x['args']['Task Type'],
                              x['args'].get('Numblocks',x['args'].get('numBlocks'))) for x in kernel})
                sequential=[x['args']['Task Id'] for x in tasks]==list(range(len(tasks)))
                uniform=len({(x['args']['Model Id'],x['args']['Stream Id']) for x in tasks})==1
                topology.append([name,j,len(kernel),names,hdr['Model Id'],hdr['Stream Id'],
                                 tasks[-1]['name'] if extra else '',sequential,uniform])
        report['topology']=topology
    for g in gs+pre:
        ok("aclmdlRIDestroy",g)
    ok("aclDestroyScalar", alpha)
    for t, d in zip(tensors, data):
        ok("aclDestroyTensor", t)
        ok("aclrtFree", d)
    for d in ws:
        if d:
            ok("aclrtFree", d)
    print("FINISH")
    for event in (ea, eb):
        ok("aclrtDestroyEvent", event)
    ok("aclrtDestroyStream", stream)
    ok("aclrtResetDevice", 0)
    ok("aclFinalize")
    print("PASS", seed)


def write_pack(root):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        for x in sorted(root.iterdir()):
            if x.suffix not in ('.csv','.cpp','.py','.json','.txt'):continue
            data=x.read_bytes()
            info=tarfile.TarInfo(x.name)
            info.size=len(data)
            t.addfile(info,io.BytesIO(data))
    blob=lzma.compress(buf.getvalue(),preset=5)
    tag=hashlib.sha256(blob).hexdigest()
    dest=root.with_suffix('.tar.xz')
    dest.write_bytes(blob)
    dest.with_suffix('.b64.txt').write_text(tag+'\n'+base64.encodebytes(blob).decode('ascii'))
    print('PACK',dest,len(blob),tag,flush=True)

def bill_order(seed):
    rng=random.Random(seed ^ 0xa794)
    # Six permutations per sextet, last four as two complementary pairs.
    out=[]
    for _ in range(10):
        ps=list(itertools.permutations(range(3)))
        rng.shuffle(ps)
        out.extend(ps)
    for _ in range(2):
        p=rng.sample(range(3),3)
        out.extend([p,p[::-1]])
    return out


def main():
    work=design()
    for i,n,m,a,b,f,s,k in work:
        captures(n,m,s)
        assert len(bill_order(a))==64
    args=sys.argv[1:]
    if args==['--dry-run']:
        print('DRY OK',len(work),hashlib.sha256(json.dumps(work).encode()).hexdigest())
        return
    if len(args)==2:
        index,role=args
        if role not in ('P','I','H','C','R','S'):
            raise ValueError('role')
        result={}
        if role!='P':
            trial(*work[int(index)][:7],role,result)
        Path(role+'.json').write_text(json.dumps(result,separators=(',',':')))
        print('OK',role)
        return
    if args:
        raise SystemExit('Use --dry-run or run without arguments on one authorized NPU.')
    root=Path(tempfile.mkdtemp(prefix='rkfshift_',dir='/workspace'))
    print('ROOT',root,flush=True)
    (root/'run.py').write_bytes(Path(__file__).read_bytes())
    (root/'schedule.json').write_text(json.dumps(work))
    (root/'runtime.txt').write_text(str(Path('/usr/local/Ascend/cann').resolve())+' '+sys.version)
    origin=tick()
    def once(i,role):
        d=root/('%03d'%i)
        d.mkdir(exist_ok=True)
        begin=tick()
        q=subprocess.run([sys.executable,'-B','-u',str(root/'run.py'),str(i),role],
                         cwd=d,capture_output=True,timeout=90)
        if q.returncode or not q.stdout.endswith(('OK '+role+'\n').encode()):
            print('FAILED',i,role,q.stdout[-180:],q.stderr[-360:],flush=True)
            raise RuntimeError('child error')
        result=json.loads((d/(role+'.json')).read_bytes())
        return [role,begin-origin,tick()-origin,result]
    try:
        for i,*_,kind in work:
            if tick()-origin>1070_000_000_000:
                print('TIME LIMIT',flush=True)
                break
            before=tick()
            pad=None
            if kind not in ('N','W'):
                pad=once(i,kind)
            if kind!='N':
                time.sleep(max(0,7.0-(tick()-before)*1e-9))
            row=once(i,'S')
            item=[i,kind,before-origin,pad,row]
            (root/('result%d.json'%i)).write_text(json.dumps(item,separators=(',',':')))
            print('DONE',i,kind,round((tick()-origin)/1e9,2),flush=True)
    finally:
        write_pack(root)


if __name__=='__main__':
    main()
