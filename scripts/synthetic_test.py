"""Phase 0 check: inject a fake moving object into a synthetic image stack,
run a KBMOD shift-and-stack search, and confirm the injected object is recovered.

Based on KBMOD's README example (tests/test_readme_example.py), with a velocity
grid that covers the injected motion and an explicit pass/fail check.
"""

import sys
import time

from kbmod.fake_data.fake_data_creator import FakeDataSet, create_fake_times
from kbmod.search import StackSearch, Trajectory, kb_has_gpu
from kbmod.trajectory_generator import VelocityGridSearch

on_gpu = kb_has_gpu()
print(f"KBMOD sees a GPU: {on_gpu}")
if not on_gpu and "--allow-cpu" not in sys.argv:
    sys.exit("No GPU visible to KBMOD (pass --allow-cpu to run the CPU path anyway).")

# 10 epochs of a 512x512 field with one injected object (pixels, pixels/day, flux)
times = create_fake_times(10, t0=57130.2)
ds = FakeDataSet(512, 512, times, use_seed=42)
injected = Trajectory(x=40, y=60, vx=10.7, vy=15.3, flux=275.0)
ds.insert_object(injected)

# Search every pixel with vx, vy in [0, 20] px/day at 1 px/day steps (441 velocities)
candidates = list(VelocityGridSearch(21, 0.0, 20.0, 21, 0.0, 20.0))
print(f"Searching {len(candidates)} velocities x 512x512 start pixels on {'GPU' if on_gpu else 'CPU'}")

search = StackSearch(ds.stack_py.sci, ds.stack_py.var, ds.stack_py.psfs, ds.stack_py.zeroed_times)
search.set_min_obs(7)
t0 = time.time()
search.search_all(candidates, on_gpu)
print(f"Search took {time.time() - t0:.2f} s")

results = search.get_results(0, 10)
print("\nTop 5 results:")
for r in results[:5]:
    print(f"  x={r.x:4d} y={r.y:4d} vx={r.vx:6.2f} vy={r.vy:6.2f} lh={r.lh:8.2f} flux={r.flux:8.2f} obs={r.obs_count}")

best = results[0]
ok = (
    abs(best.x - injected.x) <= 2
    and abs(best.y - injected.y) <= 2
    and abs(best.vx - injected.vx) <= 1.0
    and abs(best.vy - injected.vy) <= 1.0
)
print(f"\nInjected: x={injected.x} y={injected.y} vx={injected.vx} vy={injected.vy}")
print("RESULT:", "PASS - injected object recovered as top candidate" if ok else "FAIL - top candidate does not match")
sys.exit(0 if ok else 1)
