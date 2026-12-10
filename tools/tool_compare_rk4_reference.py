"""Compare full arrays against the independent pre-refactor RK4 reference."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--directory', required=True)
parser.add_argument('--mpi', type=int, default=1)
args = parser.parse_args()
directory = Path(args.directory)
summary = {}
failures = []
for implementation in ['general', 'fused']:
    largest = {}
    count = 0
    for rank in range(args.mpi):
        with np.load(directory/f'reference_mpi{args.mpi}_rank{rank}.npz') as reference, \
             np.load(directory/f'{implementation}_mpi{args.mpi}_rank{rank}.npz') as actual:
            assert set(reference.files) == set(actual.files)
            for name in reference.files:
                a, b = actual[name], reference[name]
                assert a.shape == b.shape
                category = ('gap' if name.endswith('gap') else
                            'state' if name.endswith('state') else
                            'increment' if name.endswith('increment') else
                            'rhs' if name.endswith('rhs') or name.endswith('derivative') else 'fields')
                if category == 'gap':
                    passed = np.array_equal(a,b)
                elif category in ['state','increment']:
                    tolerance = np.array([2.e-10,.01,2.e-10,.01,2.e-10,1.e-23,
                                          0.,0.,0.,2.e-10,0.,0.,0.,0.,0.,0.])
                    passed = np.all(np.abs(a-b) <= tolerance+2.e-12*np.abs(b))
                else:
                    passed = np.allclose(a,b,rtol=2.e-11,atol=1.e-8)
                if not passed:
                    failures.append(dict(implementation=implementation,rank=rank,array=name,
                                         max_abs=float(np.max(np.abs(a-b),initial=0.))))
                largest[category] = max(largest.get(category,0.),float(np.max(np.abs(a-b),initial=0.)))
                count += 1
    summary[implementation] = dict(arrays=count,maximum_absolute_differences=largest)
report = dict(mpi=args.mpi,summary=summary,failures=failures,
              reference='independent pinned pre-refactor production source')
(directory/f'comparison_mpi{args.mpi}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
assert not failures, f'{len(failures)} array comparisons failed'
