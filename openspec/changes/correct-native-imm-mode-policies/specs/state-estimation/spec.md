# State Estimation Motion Model Delta

## MODIFIED Requirements

### Requirement: Configurable motion models
The system SHALL provide a trait/interface for motion models with implementations for: constant velocity (CV), constant acceleration (CA), constant turn rate and velocity (CTRV), and Cartesian coordinated turn. Each model SHALL define its state vector, transition function, transition Jacobian, and default process noise.
- **Jacobian:** the transition Jacobian of each of these four models SHALL be the derivative of its transition function at the evaluation point, at every turn rate including zero. At zero turn rate, the turn-rate column SHALL be the zero-turn-rate limit of the turning expressions. Near zero turn rate, the transition and the Jacobian SHALL be evaluated without cancellation error, so that both are continuous across zero turn rate.
- **Process noise:** the default process noise of each of these four models SHALL be symmetric and positive semidefinite for every positive elapsed time. For CTRV, the block on heading and turn rate [θ, ω] SHALL be the discrete white-noise form σ_ω² [[dt⁴/4, dt³/2], [dt³/2, dt²]], which is the convention the CV model uses on each axis. That block SHALL have no coupling to the other components.
- **Vertical extension:** the system SHALL provide a vertical extension of a planar motion model, whose state is the planar model's state followed by [z, vz]. The extension SHALL propagate the planar part with the planar model, advance z by vz·dt and hold vz. Its transition Jacobian and default process noise SHALL be block-diagonal: the planar model's blocks, then the CV per-axis blocks with a configured intensity σ_z.

#### Scenario: Swappable motion models
- **WHEN** a filter instance is configured with a CV model and the user switches to CTRV
- **THEN** the state vector dimension and transition dynamics SHALL update accordingly, with appropriate state augmentation or projection

#### Scenario: Custom motion model
- **WHEN** a user implements the motion model trait with custom dynamics (e.g., ballistic trajectory with drag)
- **THEN** the filter SHALL accept and use the custom model without modification to the filter code

#### Scenario: Process noise is positive semidefinite
- **WHEN** the default process noise of each of the four models is evaluated at elapsed times of 0.01 s, 0.1 s, 1 s and 2.3 s
- **THEN** each matrix is symmetric, and its smallest eigenvalue is at least −1e-12 times its largest

#### Scenario: CTRV heading and turn-rate process noise
- **WHEN** CTRV's default process noise is evaluated with turn-rate intensity σ_ω at elapsed time dt
- **THEN** its [θ, ω] block equals σ_ω² [[dt⁴/4, dt³/2], [dt³/2, dt²]]
- **AND** its entries coupling θ or ω to x, y or v are zero

#### Scenario: Jacobians match the transition derivative
- **WHEN** the CTRV and coordinated-turn Jacobians are evaluated at turn rates 0, ±1e-7, 2e-6, 1e-4, 1e-2 and 0.15 rad/s, with dt = 1 s, speed 100 m/s, and a heading or velocity direction that is not axis-aligned
- **THEN** every column agrees with a central-difference derivative of the transition function, within 1e-6 times the largest entry magnitude in that column

#### Scenario: Turn-rate column at zero turn rate
- **WHEN** the CTRV Jacobian is evaluated at zero turn rate, with heading θ, speed v and elapsed time dt
- **THEN** its turn-rate column is [−v sin θ dt²/2, v cos θ dt²/2, dt, 0, 1] on [x, y, θ, v, ω]
- **AND** when the coordinated-turn Jacobian is evaluated at zero turn rate with velocity (vx, vy), its turn-rate column is [−vy dt²/2, −vy dt, vx dt²/2, vx dt, 1] on [x, vx, y, vy, ω]

#### Scenario: Vertical extension of a planar model
- **WHEN** a planar model is extended with a vertical channel of intensity σ_z, and the extension is evaluated at elapsed time dt
- **THEN** its state is the planar state followed by [z, vz], and its transition advances z by vz·dt and leaves the planar part to the planar model
- **AND** its Jacobian is block-diagonal: the planar model's Jacobian, then [[1, dt], [0, 1]]
- **AND** its process noise is block-diagonal: the planar model's process noise, then σ_z² [[dt⁴/4, dt³/2], [dt³/2, dt²]]
