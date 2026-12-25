import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
bad = [k for k in a.files if not np.array_equal(a[k], b[k])]
print(f"{sys.argv[1]} vs {sys.argv[2]}: {len(a.files)} arrays,", "ALL BITWISE EQUAL" if not bad and a.files == b.files else f"DIFFER {bad}")
sys.exit(bool(bad))
