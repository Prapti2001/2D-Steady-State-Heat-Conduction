#!/usr/bin/env python
# coding: utf-8

# # Imports, properties, grid

# In[13]:


import numpy as np
import time

# -----------------------------
# Physical properties
# -----------------------------
a = 0.05          # half-width, m
b = 0.03          # half-height, m

k = 15.0          # thermal conductivity, W/(m K)
q = 2e6           # volumetric heat generation, W/m^3
h = 500.0         # convection coefficient, W/(m^2 K)
T_inf = 30.0      # ambient temperature, deg C
Tmax_fine = 163.70595483495688

# -----------------------------
# Grid
# -----------------------------
Nx = 11        # number of nodes in x-direction
Ny = 7         # number of nodes in y-direction

dx = a / (Nx - 1)
dy = b / (Ny - 1)

print("dx =", dx)
print("dy =", dy)

# Temperature array
T = np.ones((Nx, Ny)) * T_inf

print(T)


# # First Gauss-Seidel calculation

# In[14]:


# -----------------------------
# Gauss-Seidel parameters
# -----------------------------
tol = 1e-6
max_iter = 100000

S = q * dx**2 / k

for iteration in range(max_iter):

    T_old = T.copy()

    # Visit nodes using YOUR numbering:
    # i = 1,2,...,6
    # j = 1,2,...,4
    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):

            # --------------------------------
            # Node (1,1)
            # insulated + insulated corner
            # --------------------------------
            if i == 1 and j == 1:

                T[i-1, j-1] = (2*T[i, j-1] + 2*T[i-1, j] + S) / 4  # T[0,0] is T[1,1] according to our conventions

            # --------------------------------
            # x = 0 insulated boundary
            # excluding corners
            # --------------------------------
            elif i == 1 and 1 < j < Ny:      # This represents the points (1,2),(1,3)

                T[i-1, j-1] = (2*T[i, j-1] + T[i-1, j-2] + T[i-1, j] + S) / 4

            # --------------------------------
            # y = 0 insulated boundary
            # excluding corners
            # --------------------------------
            elif j == 1 and 1 < i < Nx:      # for bottom insulated boundary nodes (2,1),(3,1),(4,1),(5,1)

                T[i-1, j-1] = (T[i-2, j-1] + T[i, j-1] + 2*T[i-1, j] + S) / 4

            # --------------------------------
            # x = a convective boundary
            # excluding corners
            # --------------------------------
            elif i == Nx and 1 < j < Ny:     # for the nodes on the right convective boundary (6,2),(6,3)

                Bi_x = h * dx / k

                T[i-1, j-1] = (T[i-2, j-1] + T[i-1, j-2] + T[i-1, j] + 2*Bi_x*T_inf + S) / (4 + 2*Bi_x)

            # --------------------------------
            # Node (1, Ny)
            # insulated + convective corner
            # --------------------------------
            elif i == 1 and j == Ny:

                Bi_y = h * dy / k

                T[i-1, j-1] = (2*T[i, j-1] + 2*T[i-1, j-2] + 2*Bi_y*T_inf + S) / (4 + 2*Bi_y)

            # --------------------------------
            # y = b convective boundary
            # excluding corners
            # --------------------------------
            elif j == Ny and 1 < i < Nx:     # for top boundary nodes (2,4),(3,4),(4,4),(5,4)

                Bi_y = h * dy / k

                T[i-1, j-1] = (T[i-2, j-1] + T[i, j-1] + T[i-1, j-2] + 2*Bi_y*T_inf + S) / (4 + 2*Bi_y)

            # --------------------------------
            # Node (Nx, Ny)
            # convective + convective corner
            # --------------------------------
            elif i == Nx and j == Ny:      # (6,4)

                Bi_x = h * dx / k
                Bi_y = h * dy / k

                T[i-1, j-1] = (T[i-2, j-1] + T[i-1, j-2] + 2*Bi_x*T_inf + 2*Bi_y*T_inf + S) / (4 + 2*Bi_x + 2*Bi_y)

            # --------------------------------
            # Node (Nx, 1)
            # convective + insulated corner
            # --------------------------------
            elif i == Nx and j == 1:       # (6,1)

                Bi_x = h * dx / k

                T[i-1, j-1] = (T[i-2, j-1] + 2*T[i-1, j] + 2*Bi_x*T_inf + S) / (4 + 2*Bi_x)

                        # --------------------------------
            # Interior nodes
            # --------------------------------
            else:

                T[i-1, j-1] = (T[i-2, j-1] + T[i, j-1] + T[i-1, j-2] + T[i-1, j] + S) / 4

    # Convergence check
    error = np.max(np.abs(T - T_old))

    if error < tol:
        print("Converged!")
        print("Iterations =", iteration + 1)
        print("Maximum change =", error)
        break

else:
    print("Did not converge.")


# # Forming the linear system

# In[15]:


# ============================================================
# FORM THE LINEAR SYSTEM  A*T = B
# YOUR NUMBERING:
#
# T1  = (1,1)   T2  = (1,2)   T3  = (1,3)   T4  = (1,4)
# T5  = (2,1)   T6  = (2,2)   T7  = (2,3)   T8  = (2,4)
# T9  = (3,1)   T10 = (3,2)   T11 = (3,3)   T12 = (3,4)
# ...
#
# Total unknowns = 6 x 4 = 24
# ============================================================

N = Nx * Ny

A = np.zeros((N, N))
B = np.zeros(N)

# Convert YOUR (i,j) numbering into matrix position
# (1,1) -> 0 -> T1
# (1,2) -> 1 -> T2
# (1,3) -> 2 -> T3
# (1,4) -> 3 -> T4
# (2,1) -> 4 -> T5
# etc.

def node(i, j):
    return (i - 1) * Ny + (j - 1)


# # Building equation for every unknown node

# In[16]:


# ============================================================
# BUILD EQUATION FOR EVERY UNKNOWN NODE
# ============================================================

for i in range(1, Nx + 1):
    for j in range(1, Ny + 1):

        n = node(i, j)

        # ----------------------------------------------------
        # (1,1) : insulated + insulated corner
        #
        # 4T1 - 2T5 - 2T2 = S
        # ----------------------------------------------------
        if i == 1 and j == 1:

            A[n, n] = 4

            A[n, node(i+1, j)] = -2
            A[n, node(i, j+1)] = -2

            B[n] = S


        # ----------------------------------------------------
        # LEFT insulated boundary
        # (1,2), (1,3)
        #
        # -2T(i+1,j) - T(i,j-1)
        # +4T(i,j) - T(i,j+1) = S
        # ----------------------------------------------------
        elif i == 1 and 1 < j < Ny:

            A[n, n] = 4

            A[n, node(i+1, j)] = -2
            A[n, node(i, j-1)] = -1
            A[n, node(i, j+1)] = -1

            B[n] = S


        # ----------------------------------------------------
        # BOTTOM insulated boundary
        # (2,1), (3,1), (4,1), (5,1)
        #
        # -T(i-1,j) - T(i+1,j)
        # +4T(i,j) - 2T(i,j+1) = S
        # ----------------------------------------------------
        elif j == 1 and 1 < i < Nx:

            A[n, n] = 4

            A[n, node(i-1, j)] = -1
            A[n, node(i+1, j)] = -1
            A[n, node(i, j+1)] = -2

            B[n] = S


        # ----------------------------------------------------
        # TOP-LEFT CORNER
        # (1,Ny) = (1,4)
        #
        # -2T8 - 2T3
        # +(4 + 2Bi_y)T4
        # = S + 2Bi_y*T_inf
        # ----------------------------------------------------
        elif i == 1 and j == Ny:

            Bi_y = h * dy / k

            A[n, n] = 4 + 2*Bi_y

            A[n, node(i+1, j)] = -2
            A[n, node(i, j-1)] = -2

            B[n] = S + 2*Bi_y*T_inf


        # ----------------------------------------------------
        # RIGHT convective boundary
        # (Nx,2), (Nx,3)
        #
        # -2T(i-1,j) - T(i,j-1)
        # + (4+2Bi_x)T(i,j)
        # - T(i,j+1)
        # = S + 2Bi_x*T_inf
        # ----------------------------------------------------
        elif i == Nx and 1 < j < Ny:

            Bi_x = h * dx / k

            A[n, n] = 4 + 2*Bi_x

            A[n, node(i-1, j)] = -2
            A[n, node(i, j-1)] = -1
            A[n, node(i, j+1)] = -1

            B[n] = S + 2*Bi_x*T_inf


        # ----------------------------------------------------
        # TOP convective boundary
        # (2,4), (3,4), (4,4), (5,4)
        #
        # -T(i-1,j) - 2T(i,j-1)
        # +(4+2Bi_y)T(i,j)
        # -T(i+1,j)
        # = S + 2Bi_y*T_inf
        # ----------------------------------------------------
        elif j == Ny and 1 < i < Nx:

            Bi_y = h * dy / k

            A[n, n] = 4 + 2*Bi_y

            A[n, node(i-1, j)] = -1
            A[n, node(i+1, j)] = -1
            A[n, node(i, j-1)] = -2

            B[n] = S + 2*Bi_y*T_inf


        # ----------------------------------------------------
        # BOTTOM-RIGHT CORNER
        # (Nx,1) = (6,1)
        #
        # -2T5 - 2T6
        # +(4+2Bi_x)T1
        # = S + 2Bi_x*T_inf
        # ----------------------------------------------------
        elif i == Nx and j == 1:

            Bi_x = h * dx / k

            A[n, n] = 4 + 2*Bi_x

            A[n, node(i-1, j)] = -2
            A[n, node(i, j+1)] = -2

            B[n] = S + 2*Bi_x*T_inf


        # ----------------------------------------------------
        # TOP-RIGHT CORNER
        # (Nx,Ny) = (6,4)
        #
        # -2T(5,4) - 2T(6,3)
        # +(4+2Bi_x+2Bi_y)T(6,4)
        # = S + 2Bi_x*T_inf + 2Bi_y*T_inf
        # ----------------------------------------------------
        elif i == Nx and j == Ny:

            Bi_x = h * dx / k
            Bi_y = h * dy / k

            A[n, n] = 4 + 2*Bi_x + 2*Bi_y

            A[n, node(i-1, j)] = -2
            A[n, node(i, j-1)] = -2

            B[n] = S + 2*Bi_x*T_inf + 2*Bi_y*T_inf


        # ----------------------------------------------------
        # INTERIOR NODES
        #
        # -T(i-1,j) - T(i,j-1)
        # +4T(i,j)
        # -T(i,j+1) - T(i+1,j) = S
        # ----------------------------------------------------
        else:

            A[n, n] = 4

            A[n, node(i-1, j)] = -1
            A[n, node(i+1, j)] = -1
            A[n, node(i, j-1)] = -1
            A[n, node(i, j+1)] = -1

            B[n] = S


# # Display matrix + direct method

# In[17]:


# ============================================================
# DISPLAY THE 24 x 24 MATRIX
# ============================================================

print("Shape of A =", A.shape)

print("\nA =")
print(A)

print("\nB =")
print(B)

# ============================================================
# SOLVE A*T = B USING DIRECT METHOD
# ============================================================

T_direct = np.linalg.solve(A, B)

print("\nTemperature vector from Direct Method =")
print(T_direct)

print("\nMaximum temperature from Direct Method =",
      np.max(T_direct), "deg C")


# # Gauss-Seidel + CPU time

# In[18]:


# ============================================================
# SOLVE A*T = B USING GAUSS-SEIDEL
# ============================================================


tol = 1e-6
max_iter = 100000

# Initial guess: T_inf at every node
T_gs = np.ones(N) * T_inf

# Start timer
start_time = time.perf_counter()

for iteration in range(max_iter):

    T_old = T_gs.copy()

    # Gauss-Seidel iteration
    for i in range(N):

        # Sum of all terms except the diagonal term
        sigma = 0.0

        for j in range(N):
            if j != i:
                sigma += A[i, j] * T_gs[j]

        # Update temperature at node i
        T_gs[i] = (B[i] - sigma) / A[i, i]

    # Check convergence
    error = np.max(np.abs(T_gs - T_old))

    if error < tol:
        print("Gauss-Seidel converged!")
        print("Iterations =", iteration + 1)
        print("Maximum change =", error)
        break

else:
    print("Gauss-Seidel did not converge.")

# Stop timer
end_time = time.perf_counter()

CPU_time = end_time - start_time

print("CPU Time =", CPU_time, "s")


# # Temperature results + grid refinement error

# In[19]:


# ============================================================
# DISPLAY THE TEMPERATURE VECTOR
# ============================================================

print("\nTemperature vector from Gauss-Seidel =")
print(T_gs)


# ============================================================
# PUT THE 24 TEMPERATURES BACK INTO THE 6 x 4 GRID
# ============================================================

T_grid = T_gs.reshape(Nx, Ny)

print("\nTemperature distribution (6 x 4) =")
print(T_grid)


# ============================================================
# MAXIMUM TEMPERATURE
# ============================================================

max_temperature = np.max(T_gs)
max_node = np.argmax(T_gs) + 1

print("\nMaximum temperature =", max_temperature, "deg C")
print("Maximum temperature occurs at node T", max_node)


error = abs(max_temperature - Tmax_fine)
print("Grid refinement error =", error, "deg C")


# # Full-domain contour / isotherm plot

# In[20]:


# ============================================================
# ISOTHERM / TEMPERATURE CONTOUR PLOT - FULL DOMAIN
# ============================================================

import matplotlib.pyplot as plt

# Physical coordinates of the quarter-domain nodes
x = np.linspace(0, a, Nx)
y = np.linspace(0, b, Ny)

# ------------------------------------------------------------
# Create the full-domain coordinates
# ------------------------------------------------------------

x_full = np.concatenate((-x[:0:-1], x))
y_full = np.concatenate((-y[:0:-1], y))

# ------------------------------------------------------------
# Mirror the quarter-domain temperature distribution
# about x = 0 and y = 0
# ------------------------------------------------------------

T_full = np.block([
    [T_grid[:0:-1, :0:-1], T_grid[:0:-1, :]],
    [T_grid[:, :0:-1],      T_grid[:, :]]
])

X_full, Y_full = np.meshgrid(
    x_full,
    y_full,
    indexing='ij'
)

# ------------------------------------------------------------
# Contour plot
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

contour = plt.contourf(
    X_full,
    Y_full,
    T_full,
    levels=15
)

# Isotherm lines
lines = plt.contour(
    X_full,
    Y_full,
    T_full,
    levels=15,
    colors='black',
    linewidths=0.7
)

# Temperature values on the isotherms
plt.clabel(
    lines,
    inline=True,
    fontsize=8,
    fmt="%.1f"
)

# Colour bar
plt.colorbar(
    contour,
    label="Temperature (°C)"
)

# Mark grid points
plt.scatter(
    X_full,
    Y_full,
    s=20
)

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Steady-State Temperature Distribution - Full Domain")

plt.tight_layout()
plt.show()


# # Overall + full-domain energy balance

# In[21]:


# ============================================================
# OVERALL ENERGY BALANCE
# ============================================================

# Heat generated in the quarter-domain
Q_generated = q * a * b

# Heat loss by convection from x = a boundary
Q_conv_x = h * dy * (
    0.5 * (T_grid[-1, 0] - T_inf)
    + np.sum(T_grid[-1, 1:-1] - T_inf)
    + 0.5 * (T_grid[-1, -1] - T_inf)
)

# Heat loss by convection from y = b boundary
Q_conv_y = h * dx * (
    0.5 * (T_grid[0, -1] - T_inf)
    + np.sum(T_grid[1:-1, -1] - T_inf)
    + 0.5 * (T_grid[-1, -1] - T_inf)
)

# Total heat loss
Q_conv_total = Q_conv_x + Q_conv_y

# Percentage difference
percentage_difference = (
    abs(Q_generated - Q_conv_total)
    / Q_generated
) * 100

print("============================================")
print("OVERALL ENERGY BALANCE")
print("============================================")

print("Heat generated in quarter-domain =", Q_generated, "W/m")
print("Heat lost from x = a =", Q_conv_x, "W/m")
print("Heat lost from y = b =", Q_conv_y, "W/m")
print("Total heat lost by convection =", Q_conv_total, "W/m")
print("Percentage difference =", percentage_difference, "%")


# ============================================================
# FULL-DOMAIN ENERGY BALANCE
# ============================================================

Q_generated_full = 4.0 * Q_generated
Q_conv_x_full = 4.0 * Q_conv_x
Q_conv_y_full = 4.0 * Q_conv_y
Q_conv_total_full = 4.0 * Q_conv_total

print()
print("============================================")
print("FULL-DOMAIN ENERGY BALANCE")
print("============================================")

print(
    "Heat generated in full domain =",
    Q_generated_full,
    "W/m"
)

print(
    "Heat lost from x = ±a =",
    Q_conv_x_full,
    "W/m"
)

print(
    "Heat lost from y = ±b =",
    Q_conv_y_full,
    "W/m"
)

print(
    "Total heat lost by convection =",
    Q_conv_total_full,
    "W/m"
)

print(
    "Percentage difference =",
    percentage_difference,
    "%"
)


# # Gauss-Seidel convergence plot

# In[23]:


# ------------------------------------------------------------
# GAUSS-SEIDEL CONVERGENCE PLOT
# ------------------------------------------------------------

# Store convergence history by repeating the iteration
# with the same initial guess.

T_test = np.ones(N) * T_inf

errors = []

for iteration in range(max_iter):

    T_old = T_test.copy()

    for i in range(N):

        sigma = 0.0

        for j in range(N):
            if j != i:
                sigma += A[i, j] * T_test[j]

        T_test[i] = (B[i] - sigma) / A[i, i]

    error = np.max(np.abs(T_test - T_old))
    errors.append(error)

    if error < tol:
        break


plt.figure(figsize=(8, 5))

plt.semilogy(
    range(1, len(errors) + 1),
    errors
)

plt.xlabel("Iteration")
plt.ylabel("Maximum temperature change (°C)")
plt.title("Gauss-Seidel Convergence")

plt.grid(True)
plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:




