import numpy as np
import matplotlib.pyplot as plt


x= np.linspace(1,15)

y = np.linspace(15,75)

plt.plot(x, color="blue", label="Dataset 1",
    linestyle="--",
    linewidth=1,
    #marker="s",
    markersize=1)
plt.plot(y, label="Dataset 2", linestyle="-.")
plt.xlabel("Time")
plt.ylabel("Values")
plt.title("Line Plot")


plt.legend()


plt.show()