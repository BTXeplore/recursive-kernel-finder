"""Stand-alone host checks on schedule bounds. No CANN execution."""
from pathlib import Path
import make_candidate as mk

def ceildiv(a,b):
    return (a+b-1)//b

def check():
    code = Path('v21', mk.KERNEL).read_text('utf8')
    out = Path('candidate', mk.KERNEL).read_text('utf8')
    assert mk.overlap_split_merge(mk.resident_projection(mk.measured_schedule(code))) == out
    for name in ('CMakeLists.txt','mk_p0_3_binding.cpp'):
        assert Path('v21',name).read_bytes()==Path('candidate',name).read_bytes()
    # Row/column reduction, with block labels standing for eight independent rows.
    row_pairs = [(j,j+1) for j in range(0,16,2)]
    assert [(row_pairs[j], row_pairs[j+1]) for j in range(0,8,2)] == [
        ((j, j+1), (j+2, j+3)) for j in range(0,16,4)]
    col_pairs = [(8*t+j,8*t+j+4) for t in range(2) for j in range(4)]
    assert list(zip(col_pairs[:4],col_pairs[4:])) == [
        ((j,4+j),(8+j,12+j)) for j in range(4)]
    plans=set()
    for m in range(1,3073):
        groups=next(d for d in range(ceildiv(m,256),25) if 24%d==0)
        split=ceildiv(16384,24//groups*256)*256
        active=ceildiv(16384,split)
        assert active<=24//groups
        waves=1 if m<=1536 else ceildiv(m,768)
        rows=ceildiv(m,waves)
        assert (rows-1)*4 < 65536
        assert 32*256*4<=32768
        for start in range(0,16384,split):
            n=min(split,16384-start)
            assert 0<n and n%256==0
            if groups==1:
                assert waves==1 and n<=1024
                assert 32*n*4<=131072
                credit=[True, True]
                ready=[False,False]
                def stage(i):
                    a=i%2
                    assert credit[a] and not ready[a]
                    credit[a], ready[a]=False,True
                    last=min(32*(i+1),m)
                    assert (last-1)*16384+start+n<=16384*m
                stage(0)
                for i in range(ceildiv(m,32)):
                    if (i+1)*32<m:
                        stage(i+1)
                    assert ready[i%2] and not credit[i%2]
                    credit[i%2],ready[i%2]=True,False
                    for width in (16,32):
                        assert ((start//split)*m+min((i+1)*32,m))*width<=active*m*width
                assert all(credit) and not any(ready)
        for r in range(1,min(8,ceildiv(rows,48))+1):
            plans.add((active,r))
    for active,r in plans:
        for width,kb in ((16,12),(32,24)):
            size=r*width
            assert 4*active*size<=1024*kb
            assert size%8==0 and size//8<=255 and 0<active-1<=255
            seen=[[] for _ in range(size)]
            for c in range(0,size,64):
                for k in range(1,active):
                    for lane in range(min(64,size-c)):
                        x=size+c+(size//8)*8*(k-1)+lane
                        assert x<active*size
                        seen[c+lane].append(x)
            for j in range(size):
                assert seen[j]==[k*size+j for k in range(1,active)]
    print('PASS. 3072 2D heights, 256 resident heights,',len(plans),'split-merge layouts. No NPU run.')

if __name__=='__main__':
    check()
