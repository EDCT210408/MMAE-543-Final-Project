# Exoskeleton Control

State order: absolute link angles 1–3, then angular velocities 1–3.
Inputs: actuator joint torques; E maps human torque disturbances.
Outputs: absolute link angles. All linear variables are deviations from equilibrium.

Run `python model.py` to generate `state_space.npz`, then `python system_analysis.py`.
Regenerate the NPZ whenever model parameters change. Controller scripts can import `A, B, C, E` from `matrices`.

Model linearization uses implicit differentiation of the original nonlinear equations at the stationary equilibrium, equivalent to the original Jacobian method. Code is AI-assisted. Controllers are not yet implemented.
