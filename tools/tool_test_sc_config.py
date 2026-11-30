"""Check flat SC configuration mapping in both main_track solver branches.

Run from the repository root: python tools/tool_test_sc_config.py
Only the actual SC assignment blocks are executed; no tracking job is started.
"""

import ast
import copy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def main():
    config = runpy.run_path(str(ROOT/'examples/config_track.py'))['cf']
    sc = config['SC']
    assert sc['slice_method'] == 'largest_gap_h1'
    assert sc['halo_slices'] == 4 and sc['core_fraction'] == .995
    assert sc['occupied_buckets'] == 1 and sc['enable_LSC'] is True
    source = ROOT/'examples/main_track.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    blocks = []
    for node in ast.walk(function):
        if isinstance(node, ast.If) and any(
            isinstance(child, ast.Assign) and any(
                isinstance(target, ast.Attribute) and target.attr == 'enable_LSC'
                for target in child.targets) for child in node.body
        ):
            blocks.append(node)
    assert len(blocks) == 2, 'Expected the RK4 and Boris SC configuration blocks'
    checks = []
    for branch, block in enumerate(blocks):
        code = compile(ast.Module(body=[block], type_ignores=[]), str(source), 'exec')
        for method in ('largest_gap_h1', 'density_bins'):
            for enable_lsc in (False, True):
                case = copy.deepcopy(config)
                case['SC'].update(enable_SC=True, SC_type=1, slice_method=method, enable_LSC=enable_lsc)
                bunch = SimpleNamespace()
                exec(code, {'config': case, 'BunchObj': bunch})
                assert bunch.enable_LSC is enable_lsc
                expected = dict(method=method, halo_slices_per_side=4, retain_fraction=.995,
                                occupied_buckets=1, histogram_bins=2048, smooth_sigma_bins=1.5,
                                gap_density_fraction=.03, minimum_gap_bins=4)
                assert bunch.SC_longitudinal_grid == expected
                checks.append(f'branch {branch}: {method}, enable_LSC={enable_lsc}')
        for enabled, sc_type in ((False, 1), (True, 0), (True, 2)):
            case = copy.deepcopy(config)
            case['SC'].update(enable_SC=enabled, SC_type=sc_type)
            bunch = SimpleNamespace()
            exec(code, {'config': case, 'BunchObj': bunch})
            assert vars(bunch) == {}
            checks.append(f'branch {branch}: unrelated SC mode unchanged ({enabled}, {sc_type})')
    output = ROOT/'output/sc_config_validation'
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(dict(checks=checks), indent=2), encoding='utf-8')
    print(f'PASS: {len(checks)} configuration checks in both solver assignment blocks')


if __name__ == '__main__':
    main()
