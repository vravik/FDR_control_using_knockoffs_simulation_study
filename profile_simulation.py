import cProfile
import pstats
import numpy as np

from timeit import repeat

from tempfile import TemporaryDirectory
from time import perf_counter

from scenarios import make_scenarios
from src.dgps import NormalDGP
from src.methods import BHq,knockoff,knockoff_plus
from src.simulate import SimulationStudy

# PART 1: SCENARIOS
scenarios = {}
for sid, settings in make_scenarios().items():
    scenarios[sid] = {**settings, "n_reps":5}

# PART 2: WORKLOAD AND TIMER
def run_study(method):
    with TemporaryDirectory() as out_dir:
        study = SimulationStudy(
            scenarios, 
            seed=1234567891, 
            out_dir=out_dir,
            methods=[method]
            )
        return study.run()

def time_study(method):
    start = perf_counter()
    runs = run_study(method)
    stop = perf_counter()
    print(f"{method.name}: {len(runs)} fits in {stop-start:.3f} seconds")
    return runs

# PART 3: FUNCTION PROFILER
def profile_study(method, filename):
    with cProfile.Profile() as profiler:
        runs = run_study(method)
    stats = pstats.Stats(profiler).strip_dirs()
    stats.sort_stats("cumulative").print_stats(15)
    stats.sort_stats("time").print_stats(15)
    profiler.dump_stats(filename)
    return runs

# PART 4: LINE PROFILER
def line_profiler(method):
    from line_profiler import LineProfiler

    profiler = LineProfiler()
    profiler.add_function(SimulationStudy.run_scenario)
    profiler.add_function(NormalDGP.generate)
    profiler.add_function(type(method).fit)
    runs = profiler.runcall(run_study, method)
    profiler.print_stats()
    return runs



# PART 5: FIT BENCHMARK
def time_fits(data, rng):
    for method in [BHq(), knockoff(), knockoff_plus()]:
        method.fit(data=data, rng=rng,alpha=0.2)
        times = repeat(lambda: method.fit(data=data, rng=rng,alpha=0.2), number=3, repeat=3)
        print(method.name, "took", np.mean(times), "seconds per fit")


if __name__ == "__main__":
    for sid, settings in scenarios.items():
        print(sid, settings["k"], settings["A"],settings['rho'], settings["n_reps"])
    print("Total fits:", sum(s["n_reps"] for s in scenarios.values()))


    for n,p in [(300, 100), (3000, 1000)]:
        rng = np.random.default_rng(1234567891)
        data=NormalDGP(n,p).generate(rng,k=50)
        time_fits(data, rng);
    
    for _ in range(3):
        for method in [BHq(), knockoff(), knockoff_plus()]:
            time_study(method)

    for method in [BHq(), knockoff(), knockoff_plus()]:
        profile_study(method, f"{method}_before.prof")

    for method in [BHq(), knockoff(), knockoff_plus()]:
        line_profiler(method)

   