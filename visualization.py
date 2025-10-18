import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def create_3d_visualization(simulation):
    """Create 3D visualization of the magnetic rotor system"""
    fig = go.Figure()
    
    # Get current state
    rotor_pos, rotor_moments = simulation.get_rotor_state()
    bar_pos, bar_moments = simulation.get_bar_state()
    
    # Add rotor magnets
    if len(rotor_pos) > 0:
        # Split into upper and lower tracks
        n_magnets = simulation.magnets_per_track
        
        if n_magnets > 0:
            # Upper track (North poles outward) - Red
            upper_pos = rotor_pos[:n_magnets]
            fig.add_trace(go.Scatter3d(
                x=upper_pos[:, 0],
                y=upper_pos[:, 1], 
                z=upper_pos[:, 2],
                mode='markers',
                marker=dict(size=8, color='red', symbol='circle'),
                name='Pista Superior (N↗)',
                hovertemplate='Pista Superior<br>x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>'
            ))
            
            # Lower track (South poles outward) - Blue
            if len(rotor_pos) > n_magnets:
                lower_pos = rotor_pos[n_magnets:]
                fig.add_trace(go.Scatter3d(
                    x=lower_pos[:, 0],
                    y=lower_pos[:, 1],
                    z=lower_pos[:, 2], 
                    mode='markers',
                    marker=dict(size=8, color='blue', symbol='circle'),
                    name='Pista Inferior (S↗)',
                    hovertemplate='Pista Inferior<br>x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>'
                ))
    
    # Add external bars
    if len(bar_pos) > 0:
        bar_color = 'green' if simulation.bar_orientation == 1 else 'orange'
        bar_label = 'Barras Externas (N↗)' if simulation.bar_orientation == 1 else 'Barras Externas (N↙)'
        
        fig.add_trace(go.Scatter3d(
            x=bar_pos[:, 0],
            y=bar_pos[:, 1],
            z=bar_pos[:, 2],
            mode='markers',
            marker=dict(size=15, color=bar_color, symbol='square'),
            name=bar_label,
            hovertemplate='Barra Externa<br>x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<extra></extra>'
        ))
        
        # Add bar length indicators (vertical lines)
        for i, pos in enumerate(bar_pos):
            bar_length = simulation.major_radius + simulation.minor_radius
            z_top = bar_length / 2
            z_bottom = -bar_length / 2
            
            fig.add_trace(go.Scatter3d(
                x=[pos[0], pos[0]],
                y=[pos[1], pos[1]],
                z=[z_bottom, z_top],
                mode='lines',
                line=dict(color=bar_color, width=8),
                showlegend=False,
                hoverinfo='skip'
            ))
    
    # Add toroidal frame (wireframe)
    theta = np.linspace(0, 2*np.pi, 50)
    phi = np.linspace(0, 2*np.pi, 20)
    
    # Major circle at z=0
    major_x = simulation.major_radius * np.cos(theta)
    major_y = simulation.major_radius * np.sin(theta)
    major_z = np.zeros_like(major_x)
    
    fig.add_trace(go.Scatter3d(
        x=major_x, y=major_y, z=major_z,
        mode='lines',
        line=dict(color='gray', width=2, dash='dot'),
        name='Toroide (centro)',
        hoverinfo='skip'
    ))
    
    # Add coordinate arrows
    arrow_length = simulation.major_radius * 0.3
    
    # X-axis arrow
    fig.add_trace(go.Scatter3d(
        x=[0, arrow_length], y=[0, 0], z=[0, 0],
        mode='lines+text',
        line=dict(color='red', width=6),
        text=['', 'X'],
        textposition='middle right',
        name='Eixo X',
        hoverinfo='skip'
    ))
    
    # Y-axis arrow  
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, arrow_length], z=[0, 0],
        mode='lines+text',
        line=dict(color='green', width=6),
        text=['', 'Y'],
        textposition='middle right',
        name='Eixo Y',
        hoverinfo='skip'
    ))
    
    # Z-axis arrow
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[0, arrow_length],
        mode='lines+text', 
        line=dict(color='blue', width=6),
        text=['', 'Z'],
        textposition='middle right',
        name='Eixo Z',
        hoverinfo='skip'
    ))
    
    # Update layout
    max_range = max(simulation.major_radius + simulation.minor_radius, simulation.bar_distance) * 1.2
    
    fig.update_layout(
        title=f"Rotor Toroidal - Ângulo: {np.degrees(simulation.angle):.1f}° | ω: {simulation.angular_velocity:.3f} rad/s",
        scene=dict(
            xaxis=dict(range=[-max_range, max_range], title='X (m)'),
            yaxis=dict(range=[-max_range, max_range], title='Y (m)'), 
            zaxis=dict(range=[-max_range/2, max_range/2], title='Z (m)'),
            aspectmode='cube',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.0),
                center=dict(x=0, y=0, z=0)
            )
        ),
        height=600,
        margin=dict(l=0, r=0, t=50, b=0)
    )
    
    return fig

def create_flux_lines(simulation, num_lines=8):
    """Create illustrative magnetic flux lines"""
    # This is a simplified visualization of flux lines
    # In practice, would need to integrate field lines
    
    fig = go.Figure()
    
    if simulation.num_bars == 0:
        return fig
        
    # Simple radial flux lines from bars
    bar_pos, _ = simulation.get_bar_state()
    
    for bar in bar_pos:
        # Create radial lines from each bar
        angles = np.linspace(0, 2*np.pi, num_lines)
        
        for angle in angles:
            # Line from bar toward center
            start = bar * 1.1
            end = bar * 0.3
            
            fig.add_trace(go.Scatter3d(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                z=[start[2], end[2]],
                mode='lines',
                line=dict(color='lightblue', width=2),
                showlegend=False,
                hoverinfo='skip'
            ))
    
    return fig
