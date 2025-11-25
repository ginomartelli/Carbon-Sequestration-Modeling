# Forest Carbon Storage Modeling

## Project Description
Numerical modeling of carbon dioxide storage in forests using differential equations to simulate carbon exchange between atmosphere, trees, and soil.

- Implemented 4 numerical methods: **Explicit Euler**, **Implicit Euler**, **Runge-Kutta 4**, and **Predictor-Corrector**
- Modeled carbon flow using parameters: α (tree sequestration), β (respiration), γ (litter transfer), δ (mineralization)
- Analyzed stability and convergence of different methods
- Studied parameter impacts on carbon concentrations

## Key Results
- **Implicit Euler**: Most stable, works with large time steps
- **Runge-Kutta 4**: Best balance of accuracy and stability  
- **Explicit Euler & Predictor-Corrector**: Become unstable with larger time steps
- Parameter analysis showed α most critical for atmospheric CO₂ reduction

Successfully modeled forest carbon storage dynamics. The project demonstrates how numerical methods can simulate complex environmental systems, with Implicit Euler providing the most robust solution for long-term simulations.
