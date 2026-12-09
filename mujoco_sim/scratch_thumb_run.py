"""Run the real pipeline with the thumb added to FINGER_CLOSE (config.py untouched)."""
import sys
import numpy as np
import config as C
C.FINGER_CLOSE = np.array([1.1, 0.7, 0.0, C.INDEX_BASE_CURL, C.INDEX_TIP_CURL, 0.0, 0.0])
import run_sim
sys.argv = ["run_sim.py", "--headless", "--output", str(C.HERE / "output_thumb")]
run_sim.main()
