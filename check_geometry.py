"""CPU sanity checks, requiring just the bundled panoramas, numpy and PIL."""
from geometry import *
from raybank import bank,w,h
def test():
    for i in (0,1,2,3):
        mem,a,t,hist=scene(i,True)
        q=a['query'][8]
        assert list(mem)==METHODS
        assert not set(a['query']).intersection(a['angles'])
        assert a['ray_coverage']>.99 and a['single_coverage']<.85
        assert np.allclose(a['angles'][a['pose']],np.sign(q)*22)
        assert np.mean(abs(mem['ray'][0]*1.-t[8]))<2
        ids,meta=bank(a['angles'],q,True)
        assert meta['retained']==3290 and meta['written']==8100
        ids0,meta0=bank([q,q],q,True)
        assert np.array_equal(ids0,np.arange(w*h)) and meta0['retained']==w*h
        assert len(set(ids))==meta['unique_read']
        identity,_,_=ray_read([t[8]],[q],q)
        assert np.array_equal(identity,t[8])
        for m in METHODS:
            assert np.array_equal(mem[m][0],scene(i)[0][m][0])
    print('Geometry, identity, coverage, merge and reference separation verified.')
if __name__=='__main__': test()
