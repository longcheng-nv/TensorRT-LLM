"""Run the self-contained three-dimensional geometry/CFD/CAA harness."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pycartcaas.core3d.harness import main

if __name__=='__main__': raise SystemExit(main())
