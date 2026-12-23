import matplotlib.pyplot as plt
import numpy as np
fig = plt.figure()
ax = fig.add_subplot(111)
x = np.arange(2025, 2040 + 1)
year_count = x.shape[0]

plt_format = ({"cross": "X", "line": "-", "circle": "o--"})["line"]
series = np.arange(0, year_count, dtype=float)
series = series**2
series += np.random.rand(year_count)
ax.plot(x, series, plt_format)
plt.show()
