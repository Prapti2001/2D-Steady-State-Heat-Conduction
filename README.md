# 2D Steady-State Heat Conduction with Heat Generation

## Overview

This project presents the numerical solution of a two-dimensional steady-state heat conduction problem in a rectangular domain with uniform volumetric heat generation.

The problem is solved using two numerical approaches:
- Direct method using a system of linear equations
- Gauss–Seidel iterative method

The analysis includes temperature contours, convergence behaviour, maximum temperature estimation, and energy balance.

## Governing Equation

The governing equation for steady-state two-dimensional heat conduction with uniform volumetric heat generation is:

```text
d²T/dx² + d²T/dy² + q_dot/k = 0
```

where:
- T = Temperature
- k = Thermal conductivity
- q_dot = Volumetric heat generation rate

## Boundary Conditions

- **Insulated boundaries:** Zero temperature gradient normal to the boundary.
- **Convective boundaries:** Heat transfer between the solid surface and the surrounding fluid, governed by Newton's law of cooling.

## Numerical Methods

The governing equation is discretized using the finite difference method.

The resulting algebraic equations are solved using:

1. **Direct Method:** The system of equations is assembled in matrix form and solved using `numpy.linalg.solve()`.
2. **Gauss–Seidel Method:** An iterative method is used to obtain the temperature distribution until the prescribed convergence tolerance is reached.

## Analysis and Results

The implementation includes:

- Temperature distribution over the computational domain.
- Reconstruction of the full domain using symmetry.
- Temperature contour and isotherm plots.
- Comparison of direct and iterative solutions.
- Gauss–Seidel convergence history.
- Maximum temperature and its location.
- Comparison of maximum temperature with a fine-grid reference value.
- Energy balance between internal heat generation and convective heat loss.

## Computational Parameters

| Parameter | Value |
|---|---:|
| Domain half-width (a) | 0.05 m |
| Domain half-height (b) | 0.03 m |
| Thermal conductivity (k) | 15 W/(m K) |
| Volumetric heat generation (q_dot) | 2 × 10^6 W/m³ |
| Convection coefficient (h) | 500 W/(m² K) |
| Ambient temperature (T_inf) | 30°C |
| Grid size | 11 × 7 |

## Tools and Libraries

- Python
- NumPy
- Matplotlib

## Repository Contents

- Python implementation of the numerical solution.
- Temperature distribution and convergence visualizations.
- Numerical analysis of the solution.

## Results

### Steady-State Temperature Distribution

The following figure shows the temperature distribution over the full domain, including the temperature contours, isotherms, and computational grid points.

![Steady-State Temperature Distribution](results/SteadyStateTemperatureDistribution.png)
