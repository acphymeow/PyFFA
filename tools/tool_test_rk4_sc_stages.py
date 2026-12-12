"""Analytic ramp-force integration test of the production stage wiring."""
from pathlib import Path
import importlib.util,sys,os
os.environ['NUMBA_NUM_THREADS']='1'
import numpy as np
from numba import njit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
path=ROOT/'src/FFAG_RK4_Fused.py'
spec=importlib.util.spec_from_file_location('stage_test_kernel',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

# Replace only the physical RHS with an exactly integrable test force.
# The real production four-stage assembly and its SC interpolation are used.
@njit
def ramp_rhs(y,active,stale,sc,q,c,rest,mag,add,rf,rf2,has_second,v2,p2,rate,voltage,previous,options):
    derivative=(sc[0],sc[1],sc[2],0.,0.,0.,rate) if active else (0.,0.,0.,0.,0.,0.,rate)
    return derivative,(0.,0.,0.),(0.,0.,0.),-1,0.
module.particle_rhs=ramp_rhs
kernel=module.make_fused_increment((0,0,0,False,False,0,False,False,0,False))

checks=0
for n in (0,3):
    for dt in (.2,-.2):
        state=np.zeros((n,16));state[:,7:9]=1
        if n:
            state[0,7]=0
        state[:,10:13]=[2.,3.,4.]
        slope=np.tile([5.,-6.,7.],(n,1))
        def run(s):
            buffers=[np.zeros(n) for _ in range(7)]
            gap=np.full(n,-1,np.int32)
            derivative=np.zeros_like(state);increment=np.zeros_like(state)
            kernel(state,dt,1.,1.,1.,None,None,None,None,False,0.,0.,
                   (0.,0.,0.,0.),(0.,0.,0.,0.),*buffers,gap,derivative,increment,s)
            return increment
        before=state.copy()
        actual=run(slope)
        expected=dt*state[:,10:13]+.5*dt**2*slope
        if n:expected[0]=0
        np.testing.assert_allclose(actual[:,:3],expected,rtol=1e-14,atol=1e-15)
        np.testing.assert_array_equal(state,before)
        np.testing.assert_array_equal(actual[:,10:13],0.)
        np.testing.assert_array_equal(run(None),run(np.zeros_like(slope)))
        checks+=4
print(f'{checks} stage checks passed: ramp, reverse step, inactive, empty, zero slope, input preservation')
