import numpy as np
from scipy.spatial.distance import cdist

class MagneticRotorSimulation:
    def __init__(self):
        # Physical constants
        self.mu0_over_4pi = 1e-7  # μ₀/4π in SI units
        self.softening = 1e-3     # Softening parameter to avoid singularities
        
        # Default parameters
        self.major_radius = 0.5
        self.minor_radius = 0.1
        self.magnets_per_track = 12
        self.track_separation = 0.3
        self.helical_phase = np.pi/4
        self.num_bars = 4
        self.bar_distance = 1.0
        self.bar_orientation = 1  # 1: N outward, -1: N inward
        self.bar_angle_offset = 0.0
        
        # Physics parameters
        self.moment_inertia = 0.1
        self.damping = 0.01
        self.dt = 0.005
        self.magnet_strength = 1.0
        
        # State variables
        self.angle = 0.0
        self.angular_velocity = 0.0
        self.current_torque = 0.0
        self.kinetic_energy = 0.0
        
        # Initialize geometry
        self._update_geometry()
    
    def update_parameters(self, **kwargs):
        """Update simulation parameters"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        self._update_geometry()
    
    def _update_geometry(self):
        """Update magnetic dipole positions and orientations"""
        self._create_rotor_magnets()
        self._create_external_bars()
    
    def _create_rotor_magnets(self):
        """Create positions and magnetic moments for rotor magnets"""
        if self.magnets_per_track == 0:
            self.rotor_positions = np.array([]).reshape(0, 3)
            self.rotor_moments = np.array([]).reshape(0, 3)
            return
            
        # Upper track - North poles pointing radially outward
        angles_upper = np.linspace(0, 2*np.pi, self.magnets_per_track, endpoint=False)
        
        # Lower track - South poles pointing radially outward (offset by helical phase)
        angles_lower = angles_upper + self.helical_phase
        
        # Z positions
        z_upper = self.track_separation * self.minor_radius
        z_lower = -self.track_separation * self.minor_radius
        
        # Upper track positions
        x_upper = self.major_radius * np.cos(angles_upper)
        y_upper = self.major_radius * np.sin(angles_upper)
        z_upper_array = np.full_like(x_upper, z_upper)
        
        # Lower track positions  
        x_lower = self.major_radius * np.cos(angles_lower)
        y_lower = self.major_radius * np.sin(angles_lower)
        z_lower_array = np.full_like(x_lower, z_lower)
        
        # Combine positions
        self.rotor_positions = np.vstack([
            np.column_stack([x_upper, y_upper, z_upper_array]),
            np.column_stack([x_lower, y_lower, z_lower_array])
        ])
        
        # Magnetic moments
        # Upper track: North poles pointing radially outward
        mx_upper = np.cos(angles_upper) * self.magnet_strength
        my_upper = np.sin(angles_upper) * self.magnet_strength
        mz_upper = np.zeros_like(mx_upper)
        
        # Lower track: South poles pointing radially outward (so moments point inward)
        mx_lower = -np.cos(angles_lower) * self.magnet_strength
        my_lower = -np.sin(angles_lower) * self.magnet_strength
        mz_lower = np.zeros_like(mx_lower)
        
        self.rotor_moments = np.vstack([
            np.column_stack([mx_upper, my_upper, mz_upper]),
            np.column_stack([mx_lower, my_lower, mz_lower])
        ])
    
    def _create_external_bars(self):
        """Create positions and magnetic moments for external bars"""
        if self.num_bars == 0:
            self.bar_positions = np.array([]).reshape(0, 3)
            self.bar_moments = np.array([]).reshape(0, 3)
            return
            
        # Angular positions of bars
        bar_angles = np.linspace(0, 2*np.pi, self.num_bars, endpoint=False) + self.bar_angle_offset
        
        # Bar positions (at fixed distance from center)
        x_bars = self.bar_distance * np.cos(bar_angles)
        y_bars = self.bar_distance * np.sin(bar_angles)
        z_bars = np.zeros_like(x_bars)  # Bars at z=0 (center height)
        
        self.bar_positions = np.column_stack([x_bars, y_bars, z_bars])
        
        # Magnetic moments for bars
        if self.bar_orientation == 1:  # N pointing outward (away from center)
            mx_bars = np.cos(bar_angles) * self.magnet_strength * 5  # Stronger bars
            my_bars = np.sin(bar_angles) * self.magnet_strength * 5
        else:  # N pointing inward (toward center)
            mx_bars = -np.cos(bar_angles) * self.magnet_strength * 5
            my_bars = -np.sin(bar_angles) * self.magnet_strength * 5
        
        mz_bars = np.zeros_like(mx_bars)
        
        self.bar_moments = np.column_stack([mx_bars, my_bars, mz_bars])
    
    def _rotate_rotor(self, positions, angle):
        """Rotate rotor positions by given angle around z-axis"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ])
        
        return positions @ rotation_matrix.T
    
    def _rotate_moments(self, moments, angle):
        """Rotate magnetic moments by given angle around z-axis"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ])
        
        return moments @ rotation_matrix.T
    
    def _calculate_dipole_field(self, source_pos, source_moment, target_pos):
        """Calculate magnetic field from dipole at target position"""
        if len(source_pos) == 0 or len(target_pos) == 0:
            return np.zeros_like(target_pos)
            
        # Vector from source to target
        r_vec = target_pos[:, np.newaxis, :] - source_pos[np.newaxis, :, :]  # (Nt, Ns, 3)
        r_mag = np.linalg.norm(r_vec, axis=2)  # (Nt, Ns)
        
        # Add softening to avoid singularities
        r_mag_soft = np.maximum(r_mag, self.softening)
        
        # Normalize r vectors
        r_unit = r_vec / r_mag_soft[:, :, np.newaxis]
        
        # Calculate m·r for each pair
        m_dot_r = np.sum(source_moment[np.newaxis, :, :] * r_unit, axis=2)  # (Nt, Ns)
        
        # Dipole field formula: B = (μ₀/4π)[3(m·r)r/r⁵ - m/r³]
        coeff = self.mu0_over_4pi / (r_mag_soft**3)[:, :, np.newaxis]
        
        term1 = 3 * m_dot_r[:, :, np.newaxis] * r_unit / r_mag_soft[:, :, np.newaxis]
        term2 = source_moment[np.newaxis, :, :]
        
        field_contrib = coeff * (term1 - term2)
        
        # Sum over all sources
        return np.sum(field_contrib, axis=1)
    
    def _calculate_torque(self):
        """Calculate torque on rotor from external magnetic fields"""
        if len(self.rotor_positions) == 0 or len(self.bar_positions) == 0:
            return 0.0
            
        # Get current rotor positions and moments
        current_rotor_pos = self._rotate_rotor(self.rotor_positions, self.angle)
        current_rotor_moments = self._rotate_moments(self.rotor_moments, self.angle)
        
        # Calculate field from external bars at rotor positions
        B_external = self._calculate_dipole_field(
            self.bar_positions, self.bar_moments, current_rotor_pos
        )
        
        # Calculate torque: τ = m × B for each magnet
        torques = np.cross(current_rotor_moments, B_external)
        
        # Sum z-components (rotation about z-axis)
        total_torque_z = np.sum(torques[:, 2])
        
        return total_torque_z
    
    def step(self):
        """Advance simulation by one time step"""
        # Calculate current torque
        self.current_torque = self._calculate_torque()
        
        # Calculate angular acceleration
        angular_acceleration = (self.current_torque - self.damping * self.angular_velocity) / self.moment_inertia
        
        # Update angular velocity and angle (Euler integration)
        self.angular_velocity += angular_acceleration * self.dt
        self.angle += self.angular_velocity * self.dt
        
        # Keep angle in [0, 2π) range
        self.angle = self.angle % (2 * np.pi)
        
        # Calculate kinetic energy
        self.kinetic_energy = 0.5 * self.moment_inertia * self.angular_velocity**2
    
    def reset(self):
        """Reset simulation to initial state"""
        self.angle = 0.0
        self.angular_velocity = 0.0
        self.current_torque = 0.0
        self.kinetic_energy = 0.0
    
    def get_rotor_state(self):
        """Get current rotor positions and moments"""
        if len(self.rotor_positions) == 0:
            return np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)
            
        current_pos = self._rotate_rotor(self.rotor_positions, self.angle)
        current_moments = self._rotate_moments(self.rotor_moments, self.angle)
        return current_pos, current_moments
    
    def get_bar_state(self):
        """Get external bar positions and moments"""
        return self.bar_positions.copy(), self.bar_moments.copy()
