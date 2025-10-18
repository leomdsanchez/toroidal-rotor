import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import time
from physics_engine import MagneticRotorSimulation
from visualization import create_3d_visualization, create_flux_lines

# Page configuration
st.set_page_config(
    page_title="Simulador de Rotor Toroidal Magnético",
    page_icon="🧲",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧲 Simulador Físico 3D de Rotor Toroidal Magnético")
st.markdown("---")

# Initialize session state
if 'simulation' not in st.session_state:
    st.session_state.simulation = MagneticRotorSimulation()
if 'running' not in st.session_state:
    st.session_state.running = False
if 'history' not in st.session_state:
    st.session_state.history = {
        'time': [],
        'torque': [],
        'angular_velocity': [],
        'angle': [],
        'kinetic_energy': []
    }

# Sidebar controls
st.sidebar.header("⚙️ Parâmetros do Rotor")

# Rotor parameters
st.sidebar.subheader("Configuração do Toroide")
major_radius = st.sidebar.slider("Raio maior do toroide (m)", 0.1, 1.0, 0.5, 0.01)
minor_radius = st.sidebar.slider("Raio menor do toroide (m)", 0.05, 0.3, 0.1, 0.01)
magnets_per_track = st.sidebar.slider("Ímãs por pista", 4, 32, 12, 1)
track_separation = st.sidebar.slider("Separação entre pistas", 0.1, 0.9, 0.3, 0.05)
helical_phase = st.sidebar.slider("Fase helicoidal (°)", 0, 180, 45, 5)

# External bars configuration
st.sidebar.subheader("Barras Magnéticas Externas")
num_bars = st.sidebar.selectbox("Número de barras", [2, 4, 6, 8, 10, 12], index=1)
bar_distance = st.sidebar.slider("Distância radial das barras (m)", 0.6, 2.0, 1.0, 0.1)
bar_orientation = st.sidebar.selectbox("Orientação das barras", ["N para dentro", "N para fora"], index=0)

# Physics parameters
st.sidebar.subheader("Parâmetros Físicos")
moment_inertia = st.sidebar.slider("Momento de inércia (kg⋅m²)", 0.001, 1.0, 0.1, 0.001)
damping = st.sidebar.slider("Amortecimento (N⋅m⋅s)", 0.0, 0.1, 0.01, 0.001)
dt = st.sidebar.slider("Passo temporal (s)", 0.001, 0.01, 0.005, 0.001)
magnet_strength = st.sidebar.slider("Força magnética (A⋅m²)", 0.1, 10.0, 1.0, 0.1)

# Update simulation parameters
st.session_state.simulation.update_parameters(
    major_radius=major_radius,
    minor_radius=minor_radius,
    magnets_per_track=magnets_per_track,
    track_separation=track_separation,
    helical_phase=np.radians(helical_phase),
    num_bars=num_bars,
    bar_distance=bar_distance,
    bar_orientation=1 if bar_orientation == "N para fora" else -1,
    moment_inertia=moment_inertia,
    damping=damping,
    dt=dt,
    magnet_strength=magnet_strength
)

# Main interface
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    if st.button("▶️ Iniciar Simulação", use_container_width=True):
        st.session_state.running = True
        
with col2:
    if st.button("⏸️ Pausar", use_container_width=True):
        st.session_state.running = False
        
with col3:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.simulation.reset()
        st.session_state.history = {
            'time': [],
            'torque': [],
            'angular_velocity': [],
            'angle': [],
            'kinetic_energy': []
        }
        st.session_state.running = False

# Create layout for visualization and plots
viz_col, data_col = st.columns([2, 1])

# Main visualization
with viz_col:
    st.subheader("🎯 Visualização 3D")
    fig_3d = create_3d_visualization(st.session_state.simulation)
    st.plotly_chart(fig_3d, use_container_width=True)

# Real-time data display
with data_col:
    st.subheader("📊 Dados em Tempo Real")
    
    # Current values
    current_torque = st.session_state.simulation.current_torque
    current_omega = st.session_state.simulation.angular_velocity
    current_angle = np.degrees(st.session_state.simulation.angle) % 360
    current_ke = st.session_state.simulation.kinetic_energy
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Torque (N⋅m)", f"{current_torque:.4f}")
        st.metric("Ângulo (°)", f"{current_angle:.1f}")
    with col_b:
        st.metric("ω (rad/s)", f"{current_omega:.3f}")
        st.metric("E.C. (J)", f"{current_ke:.4f}")

# Simulation loop
if st.session_state.running:
    # Run simulation step
    st.session_state.simulation.step()
    
    # Update history
    current_time = len(st.session_state.history['time']) * dt
    st.session_state.history['time'].append(current_time)
    st.session_state.history['torque'].append(current_torque)
    st.session_state.history['angular_velocity'].append(current_omega)
    st.session_state.history['angle'].append(current_angle)
    st.session_state.history['kinetic_energy'].append(current_ke)
    
    # Limit history size
    max_history = 1000
    for key in st.session_state.history:
        if len(st.session_state.history[key]) > max_history:
            st.session_state.history[key] = st.session_state.history[key][-max_history:]
    
    # Auto-refresh
    time.sleep(0.05)
    st.rerun()

# Time series plots
st.subheader("📈 Análise Temporal")

if len(st.session_state.history['time']) > 1:
    # Create subplots
    fig_time = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Torque vs Tempo', 'Velocidade Angular vs Tempo', 
                       'Torque vs Ângulo', 'Energia Cinética vs Tempo'),
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    # Torque vs time
    fig_time.add_trace(
        go.Scatter(x=st.session_state.history['time'], 
                  y=st.session_state.history['torque'],
                  name='Torque', line=dict(color='red')),
        row=1, col=1
    )
    
    # Angular velocity vs time
    fig_time.add_trace(
        go.Scatter(x=st.session_state.history['time'], 
                  y=st.session_state.history['angular_velocity'],
                  name='ω', line=dict(color='blue')),
        row=1, col=2
    )
    
    # Torque vs angle
    fig_time.add_trace(
        go.Scatter(x=st.session_state.history['angle'], 
                  y=st.session_state.history['torque'],
                  mode='markers+lines', name='τ(θ)', 
                  line=dict(color='green')),
        row=2, col=1
    )
    
    # Kinetic energy vs time
    fig_time.add_trace(
        go.Scatter(x=st.session_state.history['time'], 
                  y=st.session_state.history['kinetic_energy'],
                  name='E.C.', line=dict(color='orange')),
        row=2, col=2
    )
    
    fig_time.update_xaxes(title_text="Tempo (s)", row=1, col=1)
    fig_time.update_xaxes(title_text="Tempo (s)", row=1, col=2)
    fig_time.update_xaxes(title_text="Ângulo (°)", row=2, col=1)
    fig_time.update_xaxes(title_text="Tempo (s)", row=2, col=2)
    
    fig_time.update_yaxes(title_text="Torque (N⋅m)", row=1, col=1)
    fig_time.update_yaxes(title_text="ω (rad/s)", row=1, col=2)
    fig_time.update_yaxes(title_text="Torque (N⋅m)", row=2, col=1)
    fig_time.update_yaxes(title_text="Energia (J)", row=2, col=2)
    
    fig_time.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig_time, use_container_width=True)

# Parameter sweep analysis
st.subheader("🔍 Varredura Paramétrica")

if st.button("🚀 Executar Varredura de Parâmetros"):
    with st.spinner("Executando varredura paramétrica..."):
        # Phase sweep
        phases = np.linspace(0, np.pi, 10)
        # Bar position sweep  
        bar_angles = np.linspace(0, 2*np.pi/num_bars, 8)
        
        avg_torques = np.zeros((len(phases), len(bar_angles)))
        
        progress_bar = st.progress(0)
        total_iterations = len(phases) * len(bar_angles)
        current_iteration = 0
        
        for i, phase in enumerate(phases):
            for j, bar_angle_offset in enumerate(bar_angles):
                # Create temporary simulation
                temp_sim = MagneticRotorSimulation()
                temp_sim.update_parameters(
                    major_radius=major_radius,
                    minor_radius=minor_radius,
                    magnets_per_track=magnets_per_track,
                    track_separation=track_separation,
                    helical_phase=phase,
                    num_bars=num_bars,
                    bar_distance=bar_distance,
                    bar_orientation=1 if bar_orientation == "N para fora" else -1,
                    moment_inertia=moment_inertia,
                    damping=damping,
                    dt=dt,
                    magnet_strength=magnet_strength,
                    bar_angle_offset=bar_angle_offset
                )
                
                # Run for one full revolution
                torques = []
                for step in range(int(2*np.pi / (0.1 * dt))):  # Approx 1 revolution at low speed
                    temp_sim.step()
                    torques.append(temp_sim.current_torque)
                
                avg_torques[i, j] = np.mean(torques)
                
                current_iteration += 1
                progress_bar.progress(current_iteration / total_iterations)
        
        # Create heatmap
        fig_sweep = go.Figure(data=go.Heatmap(
            z=avg_torques,
            x=np.degrees(bar_angles),
            y=np.degrees(phases),
            colorscale='RdBu_r',
            zmid=0,
            colorbar=dict(title="Torque Médio (N⋅m)")
        ))
        
        fig_sweep.update_layout(
            title="Varredura: Fase Helicoidal vs Posição Angular das Barras",
            xaxis_title="Offset Angular das Barras (°)",
            yaxis_title="Fase Helicoidal (°)",
            height=400
        )
        
        st.plotly_chart(fig_sweep, use_container_width=True)

# Sanity tests
st.subheader("🧪 Testes de Sanidade")

col_test1, col_test2 = st.columns(2)

with col_test1:
    if st.button("Teste 1: Sem Barras Externas"):
        with st.spinner("Executando teste 1..."):
            # Create simulation without external bars
            test_sim = MagneticRotorSimulation()
            test_sim.update_parameters(
                major_radius=major_radius,
                minor_radius=minor_radius,
                magnets_per_track=magnets_per_track,
                track_separation=track_separation,
                helical_phase=np.radians(helical_phase),
                num_bars=0,  # No external bars
                bar_distance=bar_distance,
                bar_orientation=1,
                moment_inertia=moment_inertia,
                damping=damping,
                dt=dt,
                magnet_strength=magnet_strength
            )
            
            # Run simulation
            torques = []
            for step in range(1000):
                test_sim.step()
                torques.append(test_sim.current_torque)
            
            avg_torque = np.mean(torques)
            st.success(f"✅ Torque médio sem barras: {avg_torque:.6f} N⋅m")
            if abs(avg_torque) < 0.001:
                st.success("✅ Teste 1 PASSOU: ⟨τ⟩ ≈ 0")
            else:
                st.error("❌ Teste 1 FALHOU: ⟨τ⟩ ≠ 0")

with col_test2:
    if st.button("Teste 2: Inversão de Orientação"):
        with st.spinner("Executando teste 2..."):
            # Test with current orientation
            test_sim1 = MagneticRotorSimulation()
            test_sim1.update_parameters(
                major_radius=major_radius,
                minor_radius=minor_radius,
                magnets_per_track=magnets_per_track,
                track_separation=track_separation,
                helical_phase=np.radians(helical_phase),
                num_bars=num_bars,
                bar_distance=bar_distance,
                bar_orientation=1,  # N para fora
                moment_inertia=moment_inertia,
                damping=damping,
                dt=dt,
                magnet_strength=magnet_strength
            )
            
            torques1 = []
            for step in range(1000):
                test_sim1.step()
                torques1.append(test_sim1.current_torque)
            avg_torque1 = np.mean(torques1)
            
            # Test with inverted orientation
            test_sim2 = MagneticRotorSimulation()
            test_sim2.update_parameters(
                major_radius=major_radius,
                minor_radius=minor_radius,
                magnets_per_track=magnets_per_track,
                track_separation=track_separation,
                helical_phase=np.radians(helical_phase),
                num_bars=num_bars,
                bar_distance=bar_distance,
                bar_orientation=-1,  # N para dentro
                moment_inertia=moment_inertia,
                damping=damping,
                dt=dt,
                magnet_strength=magnet_strength
            )
            
            torques2 = []
            for step in range(1000):
                test_sim2.step()
                torques2.append(test_sim2.current_torque)
            avg_torque2 = np.mean(torques2)
            
            st.info(f"N para fora: {avg_torque1:.6f} N⋅m")
            st.info(f"N para dentro: {avg_torque2:.6f} N⋅m")
            
            ratio = -avg_torque2 / avg_torque1 if abs(avg_torque1) > 1e-6 else 0
            if abs(ratio - 1.0) < 0.1:
                st.success(f"✅ Teste 2 PASSOU: Razão = {ratio:.3f}")
            else:
                st.error(f"❌ Teste 2 FALHOU: Razão = {ratio:.3f}")

# Technical information
with st.expander("ℹ️ Informações Técnicas"):
    st.markdown("""
    ### Modelo Físico
    - **Campo de dipolo**: B = (μ₀/4π)[3(m⋅r)r/r⁵ - m/r³] com softening
    - **Torque**: τ = m × B_total (apenas campos externos)  
    - **Dinâmica**: α = (Στz - c⋅ω)/I
    - **Integração**: ω += α⋅Δt; θ += ω⋅Δt
    
    ### Configuração do Rotor
    - **Pista superior**: Polos Norte radialmente para fora
    - **Pista inferior**: Polos Sul radialmente para fora  
    - **Rotação**: Corpo rígido em torno do eixo Z
    
    ### Barras Externas
    - **Orientação uniforme**: Todas com mesma orientação
    - **Posição**: Distribuídas uniformemente em ângulo
    - **Campo**: Contribuem para torque no rotor
    """)

st.markdown("---")
st.markdown("**Simulador de Rotor Toroidal Magnético** - Implementação física completa com cálculos de dipolo 3D")
