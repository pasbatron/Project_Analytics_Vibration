import sys
import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QGridLayout, QLabel, QPushButton, 
                            QSlider, QComboBox, QGroupBox, QFrame, QSplitter,
                            QFileDialog, QMessageBox, QProgressBar, QLCDNumber,
                            QDial, QCheckBox, QTabWidget, QTextEdit, QTableWidget,
                            QTableWidgetItem, QHeaderView, QScrollArea)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QMutex, QMutexLocker
from PyQt6.QtGui import (QFont, QColor, QPalette, QIcon, QPixmap, 
                         QPainter, QPen, QBrush)
import pandas as pd
from scipy import signal
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import welch, spectrogram
import time
from datetime import datetime
from collections import deque
import queue
import json

class AdvancedVibrationAnalysisThread(QThread):
    """Thread untuk analisis getaran real-time dengan fitur lanjutan"""
    data_updated = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.running = False
        self.mutex = QMutex()
        
        # Parameter
        self.sampling_rate = 4000
        self.duration = 2.0
        self.buffer_size = 10000
        
        # Motor parameters
        self.rpm = 1500
        self.load = 50
        self.bearing_condition = "Good"
        self.unbalance_level = 0.1
        self.misalignment = 0.05
        self.temperature = 45
        self.looseness = 0.0
        self.gear_condition = "Good"
        self.resonance_factor = 1.0
        
        # Data buffer
        self.time_buffer = deque(maxlen=self.buffer_size)
        self.vibration_buffer = deque(maxlen=self.buffer_size)
        
    def update_parameters(self, rpm, load, bearing, unbalance, misalignment, temp, looseness, gear, resonance):
        with QMutexLocker(self.mutex):
            self.rpm = rpm
            self.load = load
            self.bearing_condition = bearing
            self.unbalance_level = unbalance
            self.misalignment = misalignment
            self.temperature = temp
            self.looseness = looseness
            self.gear_condition = gear
            self.resonance_factor = resonance
            
    def generate_vibration_signal(self):
        """Generate sinyal getaran motor yang realistis dengan lebih banyak komponen"""
        t = np.linspace(0, self.duration, int(self.sampling_rate * self.duration))
        fundamental_freq = self.rpm / 60.0
        
        # Base signal
        base_signal = 0.3 * np.sin(2 * np.pi * fundamental_freq * t)
        
        # Unbalance (1x component)
        phase_mod = 0.1 * np.sin(2 * np.pi * 0.5 * t)
        unbalance_signal = self.unbalance_level * 5 * np.sin(2 * np.pi * fundamental_freq * t + phase_mod)
        
        # Misalignment (2x and 3x)
        misalignment_signal = (self.misalignment * 3 * np.sin(2 * np.pi * 2 * fundamental_freq * t) +
                             self.misalignment * 1.5 * np.sin(2 * np.pi * 3 * fundamental_freq * t))
        
        # Bearing noise
        bearing_noise = 0
        if self.bearing_condition != "Good":
            bpfo = fundamental_freq * 3.5
            bpfi = fundamental_freq * 5.5
            bsf = fundamental_freq * 2.3
            ftf = fundamental_freq * 0.4
            
            if self.bearing_condition == "Warning":
                bearing_noise = (0.3 * np.sin(2 * np.pi * bpfo * t) +
                               0.2 * np.sin(2 * np.pi * bpfi * t) +
                               0.1 * np.sin(2 * np.pi * bsf * t) +
                               0.1 * np.random.normal(0, 1, len(t)))
            else:
                bearing_noise = (0.8 * np.sin(2 * np.pi * bpfo * t) +
                               0.6 * np.sin(2 * np.pi * bpfi * t) +
                               0.5 * np.sin(2 * np.pi * 2 * bpfo * t) +
                               0.4 * np.sin(2 * np.pi * bsf * t) +
                               0.3 * np.sin(2 * np.pi * ftf * t) +
                               0.5 * np.random.normal(0, 1, len(t)))
        
        # Gear noise
        gear_noise = 0
        if self.gear_condition != "Good":
            gear_freq = fundamental_freq * 12  # 12 teeth
            if self.gear_condition == "Warning":
                gear_noise = 0.2 * np.sin(2 * np.pi * gear_freq * t) + 0.1 * np.random.normal(0, 1, len(t))
            else:
                gear_noise = (0.5 * np.sin(2 * np.pi * gear_freq * t) +
                            0.3 * np.sin(2 * np.pi * 2 * gear_freq * t) +
                            0.4 * np.random.normal(0, 1, len(t)))
        
        # Looseness effect
        looseness_signal = 0
        if self.looseness > 0:
            # Non-linear effects and subharmonics
            looseness_signal = (self.looseness * 2 * np.sin(2 * np.pi * fundamental_freq * t / 2) +
                              self.looseness * 1.5 * np.sin(2 * np.pi * fundamental_freq * t / 3) +
                              self.looseness * 0.8 * np.sin(2 * np.pi * fundamental_freq * t * 2))
        
        # Resonance effect
        resonance_signal = 0
        if self.resonance_factor > 1.0:
            resonance_freq = fundamental_freq * 4.2  # Typical resonance frequency
            resonance_signal = (self.resonance_factor - 1.0) * 2 * np.sin(2 * np.pi * resonance_freq * t)
        
        # Load effect
        load_factor = 1 + (self.load / 100.0) * 0.8
        
        # Combine all signals
        vibration = ((base_signal + unbalance_signal + misalignment_signal + 
                     bearing_noise + gear_noise + looseness_signal + resonance_signal) * load_factor)
        
        # Add environmental noise
        vibration += 0.1 * np.random.normal(0, 1, len(t))
        
        return t, vibration
        
    def calculate_advanced_metrics(self, t, vibration):
        """Hitung metrik getaran lanjutan"""
        # Basic metrics
        rms = np.sqrt(np.mean(vibration**2))
        peak = np.max(np.abs(vibration))
        crest_factor = peak / rms if rms > 0 else 0
        
        # Statistical metrics
        kurtosis = np.mean(((vibration - np.mean(vibration)) / np.std(vibration))**4) - 3
        skewness = np.mean(((vibration - np.mean(vibration)) / np.std(vibration))**3)
        
        # FFT Analysis
        fft_data = np.abs(fft(vibration))
        freq_data = fftfreq(len(vibration), 1/self.sampling_rate)
        
        # Dominant frequency
        positive_freq_idx = freq_data > 0
        dominant_freq_idx = np.argmax(fft_data[positive_freq_idx])
        dominant_freq = freq_data[positive_freq_idx][dominant_freq_idx]
        
        # Power Spectral Density
        f_psd, psd = welch(vibration, self.sampling_rate, nperseg=1024)
        
        # Spectrogram
        f_spec, t_spec, Sxx = spectrogram(vibration, self.sampling_rate, nperseg=256, noverlap=128)
        
        # Envelope analysis for bearing fault detection
        analytic_signal = signal.hilbert(np.abs(vibration))
        envelope = np.abs(analytic_signal)
        f_env, psd_env = welch(envelope, self.sampling_rate, nperseg=512)
        
        # Order analysis
        rpm_rps = self.rpm / 60.0
        order_resolution = 0.1
        max_order = 20
        orders = np.arange(0, max_order + order_resolution, order_resolution)
        order_frequencies = orders * rpm_rps
        
        # Cepstrum analysis
        log_spectrum = np.log(np.abs(fft(vibration)) + 1e-10)
        cepstrum = np.real(fftshift(fft(log_spectrum)))
        quefrency = np.linspace(-len(cepstrum)/2, len(cepstrum)/2, len(cepstrum)) / self.sampling_rate
        
        # Harmonic product spectrum (HPS) for fundamental frequency detection
        spectrum = np.abs(fft(vibration))[:len(vibration)//2]
        hps = spectrum.copy()
        for i in range(2, 6):  # Check harmonics 2-5
            hps *= np.concatenate([spectrum[::i], np.zeros(len(spectrum) - len(spectrum[::i]))])
        fundamental_peak_idx = np.argmax(hps)
        fundamental_detected = fundamental_peak_idx * self.sampling_rate / len(vibration)
        
        return {
            't': t,
            'vibration': vibration,
            'rms': rms,
            'peak': peak,
            'crest_factor': crest_factor,
            'kurtosis': kurtosis,
            'skewness': skewness,
            'fft_data': fft_data,
            'freq_data': freq_data,
            'dominant_freq': dominant_freq,
            'psd_freq': f_psd,
            'psd_data': psd,
            'spectrogram_f': f_spec,
            'spectrogram_t': t_spec,
            'spectrogram_Sxx': Sxx,
            'envelope_psd_freq': f_env,
            'envelope_psd_data': psd_env,
            'orders': orders,
            'order_frequencies': order_frequencies,
            'cepstrum': cepstrum,
            'quefrency': quefrency,
            'fundamental_detected': fundamental_detected,
            'harmonic_ratios': self.calculate_harmonic_ratios(freq_data, fft_data, fundamental_freq=self.rpm/60.0)
        }
        
    def calculate_harmonic_ratios(self, freq_data, fft_data, fundamental_freq):
        """Calculate harmonic ratios for fault diagnosis"""
        harmonics = [1, 2, 3, 4, 5]  # 1x, 2x, 3x, 4x, 5x
        ratios = {}
        
        for harmonic in harmonics:
            target_freq = fundamental_freq * harmonic
            # Find peak near target frequency
            freq_window = 5  # Hz window
            mask = (freq_data >= target_freq - freq_window) & (freq_data <= target_freq + freq_window)
            if np.any(mask):
                peak_idx = np.argmax(fft_data[mask])
                actual_freq = freq_data[mask][peak_idx]
                peak_magnitude = fft_data[mask][peak_idx]
                ratios[f'{harmonic}x'] = {
                    'frequency': actual_freq,
                    'magnitude': peak_magnitude,
                    'ratio': actual_freq / fundamental_freq if fundamental_freq > 0 else 0
                }
        
        return ratios
        
    def run(self):
        self.running = True
        while self.running:
            with QMutexLocker(self.mutex):
                # Generate and analyze signal
                t, vibration = self.generate_vibration_signal()
                metrics = self.calculate_advanced_metrics(t, vibration)
                
                # Emit signal with data
                self.data_updated.emit(metrics)
                
            # Sleep for next update
            self.msleep(50)  # 20 Hz update rate
            
    def stop(self):
        self.running = False

class CircularGauge(QWidget):
    """Custom circular gauge widget"""
    def __init__(self, title, min_val, max_val, unit, parent=None):
        super().__init__(parent)
        self.title = title
        self.min_val = min_val
        self.max_val = max_val
        self.unit = unit
        self.value = 0
        
        self.setMinimumSize(200, 200)
        
    def setValue(self, value):
        self.value = max(self.min_val, min(self.max_val, value))
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Get dimensions
        w = self.width()
        h = self.height()
        side = min(w, h)
        
        # Setup painter
        painter.translate(w / 2, h / 2)
        painter.scale(side / 200.0, side / 200.0)
        
        # Draw outer circle
        painter.setPen(QPen(QColor(100, 100, 100), 3))
        painter.setBrush(QBrush(QColor(26, 26, 26)))
        painter.drawEllipse(-90, -90, 180, 180)
        
        # Draw scale
        painter.setPen(QPen(QColor(150, 150, 150), 1))
        for i in range(11):
            angle = -135 + i * 27
            painter.save()
            painter.rotate(angle)
            painter.drawLine(0, -75, 0, -85)
            painter.restore()
            
        # Draw title
        painter.setPen(QPen(QColor(255, 255, 255)))
        painter.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        painter.drawText(-50, -40, 100, 20, Qt.AlignmentFlag.AlignCenter, self.title)
        
        # Draw unit
        painter.setFont(QFont("Arial", 8))
        painter.setPen(QPen(QColor(150, 150, 150)))
        painter.drawText(-30, 35, 60, 20, Qt.AlignmentFlag.AlignCenter, self.unit)
        
        # Draw value
        painter.setFont(QFont("Digital-7", 20))
        painter.setPen(QPen(QColor(0, 255, 136)))
        painter.drawText(-40, -10, 80, 30, Qt.AlignmentFlag.AlignCenter, f"{self.value:.1f}")
        
        # Draw needle
        normalized = (self.value - self.min_val) / (self.max_val - self.min_val)
        angle = -135 + normalized * 270
        
        painter.save()
        painter.rotate(angle)
        
        # Needle color based on value
        if normalized < 0.5:
            color = QColor(0, 255, 136)
        elif normalized < 0.8:
            color = QColor(255, 170, 0)
        else:
            color = QColor(255, 0, 68)
            
        painter.setPen(QPen(color, 3))
        painter.drawLine(0, 0, 0, -60)
        painter.restore()
        
        # Draw center cap
        painter.setBrush(QBrush(color))
        painter.setPen(QPen(color, 2))
        painter.drawEllipse(-5, -5, 10, 10)

class AdvancedMotorVibrationAnalyzer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Motor Vibration Analyzer Pro - Deep Analysis")
        self.setGeometry(50, 50, 1800, 1000)
        
        # Set dark theme
        self.set_dark_theme()
        
        # Initialize variables
        self.recording = False
        self.recorded_data = []
        self.analysis_thread = AdvancedVibrationAnalysisThread()
        self.analysis_thread.data_updated.connect(self.update_display)
        
        # Setup UI
        self.setup_ui()
        
        # Setup timers
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_time_display)
        self.update_timer.start(1000)
        
        # Initialize plots
        self.setup_plots()
        
        # Diagnostics data
        self.diagnostics_history = []
        
    def set_dark_theme(self):
        """Set dark theme for the application"""
        dark_palette = QPalette()
        dark_palette.setColor(QPalette.ColorRole.Window, QColor(15, 15, 15))
        dark_palette.setColor(QPalette.ColorRole.WindowText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Base, QColor(25, 25, 25))
        dark_palette.setColor(QPalette.ColorRole.AlternateBase, QColor(40, 40, 40))
        dark_palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.ToolTipText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Text, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.Button, QColor(45, 45, 45))
        dark_palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255))
        dark_palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 0, 0))
        dark_palette.setColor(QPalette.ColorRole.Link, QColor(0, 255, 136))
        dark_palette.setColor(QPalette.ColorRole.Highlight, QColor(0, 200, 150))
        dark_palette.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
        self.setPalette(dark_palette)
        
        # Set pyqtgraph background
        pg.setConfigOption('background', '#191919')
        pg.setConfigOption('foreground', '#ffffff')
        
    def setup_ui(self):
        """Setup the user interface"""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # Center panel
        center_panel = self.create_center_panel()
        splitter.addWidget(center_panel)
        
        # Right panel
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        # Set splitter sizes
        splitter.setSizes([350, 900, 400])
        
    def create_left_panel(self):
        """Create left control panel"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        scroll.setWidget(panel)
        
        # Motor Parameters Group
        motor_group = QGroupBox("Motor Parameters")
        motor_layout = QGridLayout(motor_group)
        
        # RPM Control
        motor_layout.addWidget(QLabel("RPM:"), 0, 0)
        self.rpm_lcd = QLCDNumber()
        self.rpm_lcd.setSegmentStyle(QLCDNumber.SegmentStyle.Flat)
        self.rpm_lcd.setDigitCount(4)
        self.rpm_lcd.display(1500)
        motor_layout.addWidget(self.rpm_lcd, 0, 1)
        
        self.rpm_slider = QSlider(Qt.Orientation.Horizontal)
        self.rpm_slider.setRange(0, 3600)
        self.rpm_slider.setValue(1500)
        self.rpm_slider.valueChanged.connect(self.update_rpm)
        motor_layout.addWidget(self.rpm_slider, 1, 0, 1, 2)
        
        # Load Control
        motor_layout.addWidget(QLabel("Load (%):"), 2, 0)
        self.load_lcd = QLCDNumber()
        self.load_lcd.setSegmentStyle(QLCDNumber.SegmentStyle.Flat)
        self.load_lcd.setDigitCount(3)
        self.load_lcd.display(50)
        motor_layout.addWidget(self.load_lcd, 2, 1)
        
        self.load_slider = QSlider(Qt.Orientation.Horizontal)
        self.load_slider.setRange(0, 100)
        self.load_slider.setValue(50)
        self.load_slider.valueChanged.connect(self.update_load)
        motor_layout.addWidget(self.load_slider, 3, 0, 1, 2)
        
        # Temperature Control
        motor_layout.addWidget(QLabel("Temp (°C):"), 4, 0)
        self.temp_lcd = QLCDNumber()
        self.temp_lcd.setSegmentStyle(QLCDNumber.SegmentStyle.Flat)
        self.temp_lcd.setDigitCount(3)
        self.temp_lcd.display(45)
        motor_layout.addWidget(self.temp_lcd, 4, 1)
        
        self.temp_slider = QSlider(Qt.Orientation.Horizontal)
        self.temp_slider.setRange(20, 120)
        self.temp_slider.setValue(45)
        self.temp_slider.valueChanged.connect(self.update_temperature)
        motor_layout.addWidget(self.temp_slider, 5, 0, 1, 2)
        
        layout.addWidget(motor_group)
        
        # Fault Simulation Group
        fault_group = QGroupBox("Fault Simulation")
        fault_layout = QGridLayout(fault_group)
        
        # Unbalance
        fault_layout.addWidget(QLabel("Unbalance:"), 0, 0)
        self.unbalance_dial = QDial()
        self.unbalance_dial.setRange(0, 100)
        self.unbalance_dial.setValue(10)
        self.unbalance_dial.valueChanged.connect(self.update_unbalance)
        fault_layout.addWidget(self.unbalance_dial, 0, 1)
        
        # Misalignment
        fault_layout.addWidget(QLabel("Misalignment:"), 1, 0)
        self.misalignment_dial = QDial()
        self.misalignment_dial.setRange(0, 100)
        self.misalignment_dial.setValue(5)
        self.misalignment_dial.valueChanged.connect(self.update_misalignment)
        fault_layout.addWidget(self.misalignment_dial, 1, 1)
        
        # Looseness
        fault_layout.addWidget(QLabel("Looseness:"), 2, 0)
        self.looseness_dial = QDial()
        self.looseness_dial.setRange(0, 100)
        self.looseness_dial.setValue(0)
        self.looseness_dial.valueChanged.connect(self.update_looseness)
        fault_layout.addWidget(self.looseness_dial, 2, 1)
        
        # Resonance
        fault_layout.addWidget(QLabel("Resonance:"), 3, 0)
        self.resonance_dial = QDial()
        self.resonance_dial.setRange(10, 200)
        self.resonance_dial.setValue(10)
        self.resonance_dial.valueChanged.connect(self.update_resonance)
        fault_layout.addWidget(self.resonance_dial, 3, 1)
        
        layout.addWidget(fault_group)
        
        # Component Conditions
        condition_group = QGroupBox("Component Conditions")
        condition_layout = QGridLayout(condition_group)
        
        # Bearing Condition
        condition_layout.addWidget(QLabel("Bearing:"), 0, 0)
        self.bearing_combo = QComboBox()
        self.bearing_combo.addItems(["Good", "Warning", "Critical"])
        self.bearing_combo.currentTextChanged.connect(self.update_bearing)
        condition_layout.addWidget(self.bearing_combo, 0, 1)
        
        # Gear Condition
        condition_layout.addWidget(QLabel("Gear:"), 1, 0)
        self.gear_combo = QComboBox()
        self.gear_combo.addItems(["Good", "Warning", "Critical"])
        self.gear_combo.currentTextChanged.connect(self.update_gear)
        condition_layout.addWidget(self.gear_combo, 1, 1)
        
        layout.addWidget(condition_group)
        
        # Gauges
        gauges_group = QGroupBox("Real-time Gauges")
        gauges_layout = QVBoxLayout(gauges_group)
        
        self.vibration_gauge = CircularGauge("VIBRATION", 0, 15, "mm/s")
        gauges_layout.addWidget(self.vibration_gauge)
        
        self.temp_gauge = CircularGauge("TEMPERATURE", 0, 120, "°C")
        gauges_layout.addWidget(self.temp_gauge)
        
        layout.addWidget(gauges_group)
        
        layout.addStretch()
        return scroll
        
    def create_center_panel(self):
        """Create center panel with plots"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Create tab widget for different plots
        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget)
        
        # Time domain tab
        self.time_widget = pg.PlotWidget(title="Time Domain - Vibration Signal")
        self.time_widget.setLabel('left', 'Amplitude', units='mm/s')
        self.time_widget.setLabel('bottom', 'Time', units='s')
        self.time_widget.showGrid(x=True, y=True, alpha=0.3)
        self.time_curve = self.time_widget.plot(pen=pg.mkPen('g', width=2))
        self.tab_widget.addTab(self.time_widget, "Time Domain")
        
        # Frequency domain tab
        self.freq_widget = pg.PlotWidget(title="Frequency Domain - FFT Analysis")
        self.freq_widget.setLabel('left', 'Magnitude')
        self.freq_widget.setLabel('bottom', 'Frequency', units='Hz')
        self.freq_widget.showGrid(x=True, y=True, alpha=0.3)
        self.freq_widget.setLogMode(False, True)
        self.freq_curve = self.freq_widget.plot(pen=pg.mkPen('r', width=2))
        self.tab_widget.addTab(self.freq_widget, "Frequency Domain")
        
        # Power Spectral Density tab
        self.psd_widget = pg.PlotWidget(title="Power Spectral Density")
        self.psd_widget.setLabel('left', 'PSD', units='(mm/s)²/Hz')
        self.psd_widget.setLabel('bottom', 'Frequency', units='Hz')
        self.psd_widget.showGrid(x=True, y=True, alpha=0.3)
        self.psd_widget.setLogMode(True, True)
        self.psd_curve = self.psd_widget.plot(pen=pg.mkPen('b', width=2))
        self.tab_widget.addTab(self.psd_widget, "PSD")
        
        # Spectrogram tab
        self.spec_widget = pg.PlotWidget(title="Spectrogram - Time-Frequency Analysis")
        self.spec_widget.setLabel('left', 'Frequency', units='Hz')
        self.spec_widget.setLabel('bottom', 'Time', units='s')
        self.spec_img = pg.ImageItem()
        self.spec_widget.addItem(self.spec_img)
        self.tab_widget.addTab(self.spec_widget, "Spectrogram")
        
        # Envelope Spectrum tab
        self.env_widget = pg.PlotWidget(title="Envelope Spectrum Analysis")
        self.env_widget.setLabel('left', 'Magnitude')
        self.env_widget.setLabel('bottom', 'Frequency', units='Hz')
        self.env_widget.showGrid(x=True, y=True, alpha=0.3)
        self.env_curve = self.env_widget.plot(pen=pg.mkPen('m', width=2))
        self.tab_widget.addTab(self.env_widget, "Envelope Analysis")
        
        # Order Analysis tab
        self.order_widget = pg.PlotWidget(title="Order Analysis")
        self.order_widget.setLabel('left', 'Magnitude')
        self.order_widget.setLabel('bottom', 'Order')
        self.order_widget.showGrid(x=True, y=True, alpha=0.3)
        self.order_curve = self.order_widget.plot(pen=pg.mkPen('c', width=2))
        self.tab_widget.addTab(self.order_widget, "Order Analysis")
        
        # Cepstrum Analysis tab
        self.cepstrum_widget = pg.PlotWidget(title="Cepstrum Analysis")
        self.cepstrum_widget.setLabel('left', 'Magnitude')
        self.cepstrum_widget.setLabel('bottom', 'Quefrency', units='s')
        self.cepstrum_widget.showGrid(x=True, y=True, alpha=0.3)
        self.cepstrum_curve = self.cepstrum_widget.plot(pen=pg.mkPen('y', width=2))
        self.tab_widget.addTab(self.cepstrum_widget, "Cepstrum")
        
        return panel
        
    def create_right_panel(self):
        """Create right panel with metrics and controls"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        scroll.setWidget(panel)
        
        # Metrics Group
        metrics_group = QGroupBox("Vibration Metrics")
        metrics_layout = QGridLayout(metrics_group)
        
        # Create metric displays
        self.metric_labels = {}
        metrics = [
            ("RMS", "mm/s"),
            ("Peak", "mm/s"),
            ("Crest Factor", ""),
            ("Dominant Freq", "Hz"),
            ("Kurtosis", ""),
            ("Skewness", ""),
            ("Detected RPM", "RPM")
        ]
        
        for i, (name, unit) in enumerate(metrics):
            label = QLabel(f"{name}:")
            label.setStyleSheet("font-weight: bold; color: white;")
            metrics_layout.addWidget(label, i, 0)
            
            value_label = QLabel("0.00")
            value_label.setStyleSheet("font-family: Consolas; font-size: 14px; color: #00ff88;")
            metrics_layout.addWidget(value_label, i, 1)
            
            if unit:
                unit_label = QLabel(unit)
                unit_label.setStyleSheet("color: #888888;")
                metrics_layout.addWidget(unit_label, i, 2)
                
            self.metric_labels[name.lower().replace(' ', '_')] = value_label
            
        layout.addWidget(metrics_group)
        
        # Harmonic Analysis Group
        harmonic_group = QGroupBox("Harmonic Analysis")
        harmonic_layout = QGridLayout(harmonic_group)
        
        self.harmonic_labels = {}
        harmonics = ["1x", "2x", "3x", "4x", "5x"]
        
        for i, harmonic in enumerate(harmonics):
            # Harmonic label
            label = QLabel(f"{harmonic}:")
            label.setStyleSheet("font-weight: bold; color: #aaffaa;")
            harmonic_layout.addWidget(label, i, 0)
            
            # Magnitude
            mag_label = QLabel("0.00")
            mag_label.setStyleSheet("font-family: Consolas; color: #00ffcc;")
            harmonic_layout.addWidget(mag_label, i, 1)
            
            # Ratio
            ratio_label = QLabel("1.00")
            ratio_label.setStyleSheet("font-family: Consolas; color: #00ccff;")
            harmonic_layout.addWidget(ratio_label, i, 2)
            
            self.harmonic_labels[harmonic] = {
                'magnitude': mag_label,
                'ratio': ratio_label
            }
            
        layout.addWidget(harmonic_group)
        
        # Diagnostics Group
        diagnostics_group = QGroupBox("Fault Diagnostics")
        diagnostics_layout = QVBoxLayout(diagnostics_group)
        
        self.diagnostics_text = QTextEdit()
        self.diagnostics_text.setMaximumHeight(200)
        self.diagnostics_text.setReadOnly(True)
        self.diagnostics_text.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a1a;
                color: #00ff88;
                font-family: Consolas;
                font-size: 12px;
            }
        """)
        diagnostics_layout.addWidget(self.diagnostics_text)
        
        layout.addWidget(diagnostics_group)
        
        # Alarm Status Group
        alarm_group = QGroupBox("Alarm Status")
        alarm_layout = QGridLayout(alarm_group)
        
        self.alarm_indicators = {}
        alarms = [
            ("Vibration", "rms"),
            ("Temperature", "temp"),
            ("Bearing", "bearing"),
            ("Gear", "gear"),
            ("Unbalance", "unbalance"),
            ("Misalignment", "misalignment"),
            ("Looseness", "looseness"),
            ("Resonance", "resonance")
        ]
        
        for i, (name, key) in enumerate(alarms):
            # LED indicator
            led = QLabel()
            led.setFixedSize(20, 20)
            led.setStyleSheet("background-color: #333333; border-radius: 10px;")
            alarm_layout.addWidget(led, i, 0)
            
            # Alarm name
            name_label = QLabel(name)
            alarm_layout.addWidget(name_label, i, 1)
            
            # Status
            status_label = QLabel("OK")
            status_label.setStyleSheet("color: #00ff88; font-weight: bold;")
            alarm_layout.addWidget(status_label, i, 2)
            
            self.alarm_indicators[key] = {
                'led': led,
                'status': status_label,
                'state': 'ok'
            }
            
        layout.addWidget(alarm_group)
        
        # Control Buttons
        control_group = QGroupBox("Controls")
        control_layout = QVBoxLayout(control_group)
        
        self.start_button = QPushButton("START ANALYSIS")
        self.start_button.setStyleSheet("""
            QPushButton {
                background-color: #00ff88;
                color: #000000;
                font-weight: bold;
                font-size: 14px;
                padding: 12px;
                border: none;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: #00cc66;
            }
            QPushButton:pressed {
                background-color: #009944;
            }
        """)
        self.start_button.clicked.connect(self.toggle_analysis)
        control_layout.addWidget(self.start_button)
        
        self.record_button = QPushButton("START RECORDING")
        self.record_button.setStyleSheet("""
            QPushButton {
                background-color: #0088ff;
                color: #ffffff;
                font-weight: bold;
                padding: 10px;
                border: none;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #0066cc;
            }
        """)
        self.record_button.clicked.connect(self.toggle_recording)
        control_layout.addWidget(self.record_button)
        
        export_button = QPushButton("EXPORT DATA")
        export_button.setStyleSheet("""
            QPushButton {
                background-color: #ff8800;
                color: #ffffff;
                font-weight: bold;
                padding: 10px;
                border: none;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #cc6600;
            }
        """)
        export_button.clicked.connect(self.export_data)
        control_layout.addWidget(export_button)
        
        diagnose_button = QPushButton("RUN DIAGNOSTICS")
        diagnose_button.setStyleSheet("""
            QPushButton {
                background-color: #aa00ff;
                color: #ffffff;
                font-weight: bold;
                padding: 10px;
                border: none;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #8800cc;
            }
        """)
        diagnose_button.clicked.connect(self.run_diagnostics)
        control_layout.addWidget(diagnose_button)
        
        reset_button = QPushButton("RESET SYSTEM")
        reset_button.setStyleSheet("""
            QPushButton {
                background-color: #ff4444;
                color: #ffffff;
                font-weight: bold;
                padding: 10px;
                border: none;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #cc3333;
            }
        """)
        reset_button.clicked.connect(self.reset_analysis)
        control_layout.addWidget(reset_button)
        
        layout.addWidget(control_group)
        
        # Status bar
        self.status_label = QLabel("SYSTEM READY - Advanced Vibration Analysis")
        self.status_label.setStyleSheet("color: #00ff88; font-weight: bold; font-size: 12px;")
        layout.addWidget(self.status_label)
        
        layout.addStretch()
        return scroll
        
    def setup_plots(self):
        """Initialize plot data"""
        # Time domain
        self.time_data = np.linspace(0, 2, 8000)
        self.vibration_data = np.zeros_like(self.time_data)
        self.time_curve.setData(self.time_data, self.vibration_data)
        
        # Frequency domain
        self.freq_data = np.linspace(0, 1000, 2000)
        self.fft_data = np.zeros_like(self.freq_data)
        self.freq_curve.setData(self.freq_data, self.fft_data)
        
        # Waterfall data
        self.waterfall_data = deque(maxlen=100)
        
    def update_display(self, metrics):
        """Update all displays with new data"""
        try:
            # Update time domain plot
            self.time_curve.setData(metrics['t'], metrics['vibration'])
            
            # Update frequency domain plot
            positive_freq_idx = metrics['freq_data'] > 0
            self.freq_curve.setData(metrics['freq_data'][positive_freq_idx], 
                                  metrics['fft_data'][positive_freq_idx])
            
            # Update PSD plot
            self.psd_curve.setData(metrics['psd_freq'], metrics['psd_data'])
            
            # Update spectrogram
            if hasattr(self, 'spec_img') and metrics['spectrogram_Sxx'].size > 0:
                self.spec_img.setImage(metrics['spectrogram_Sxx'].T, 
                                      levels=(0, metrics['spectrogram_Sxx'].max()),
                                      autoLevels=False)
                self.spec_widget.setLabel('left', 'Frequency', units='Hz')
                self.spec_widget.setLabel('bottom', 'Time', units='s')
            
            # Update envelope spectrum
            self.env_curve.setData(metrics['envelope_psd_freq'], metrics['envelope_psd_data'])
            
            # Update order analysis
            if 'orders' in metrics and 'order_frequencies' in metrics:
                # Simplified order analysis display
                order_magnitudes = np.sin(metrics['orders']) * metrics['rms']  # Dummy data
                self.order_curve.setData(metrics['orders'], np.abs(order_magnitudes))
            
            # Update cepstrum
            self.cepstrum_curve.setData(metrics['quefrency'], np.abs(metrics['cepstrum']))
            
            # Update metrics
            self.metric_labels['rms'].setText(f"{metrics['rms']:.3f}")
            self.metric_labels['peak'].setText(f"{metrics['peak']:.3f}")
            self.metric_labels['crest_factor'].setText(f"{metrics['crest_factor']:.2f}")
            self.metric_labels['dominant_freq'].setText(f"{metrics['dominant_freq']:.1f}")
            self.metric_labels['kurtosis'].setText(f"{metrics['kurtosis']:.2f}")
            self.metric_labels['skewness'].setText(f"{metrics['skewness']:.2f}")
            self.metric_labels['detected_rpm'].setText(f"{metrics['fundamental_detected'] * 60:.0f}")
            
            # Update harmonic analysis
            if 'harmonic_ratios' in metrics:
                for harmonic, data in metrics['harmonic_ratios'].items():
                    if harmonic in self.harmonic_labels:
                        self.harmonic_labels[harmonic]['magnitude'].setText(f"{data['magnitude']:.3f}")
                        self.harmonic_labels[harmonic]['ratio'].setText(f"{data['ratio']:.2f}")
            
            # Update gauges
            self.vibration_gauge.setValue(metrics['rms'])
            self.temp_gauge.setValue(self.temp_slider.value())
            
            # Update alarms
            self.update_alarms(metrics)
            
            # Update diagnostics
            self.update_diagnostics(metrics)
            
            # Record data if recording
            if self.recording:
                self.recorded_data.append({
                    'timestamp': datetime.now(),
                    'rpm': self.rpm_slider.value(),
                    'load': self.load_slider.value(),
                    'temperature': self.temp_slider.value(),
                    'rms': metrics['rms'],
                    'peak': metrics['peak'],
                    'crest_factor': metrics['crest_factor'],
                    'dominant_freq': metrics['dominant_freq'],
                    'kurtosis': metrics['kurtosis'],
                    'skewness': metrics['skewness'],
                    'bearing_condition': self.bearing_combo.currentText(),
                    'gear_condition': self.gear_combo.currentText(),
                    'unbalance_level': self.unbalance_dial.value() / 100.0,
                    'misalignment_level': self.misalignment_dial.value() / 100.0
                })
                
        except Exception as e:
            print(f"Display update error: {e}")
            
    def update_diagnostics(self, metrics):
        """Update diagnostic information"""
        diag_text = ""
        
        # Vibration severity
        if metrics['rms'] < 2.0:
            diag_text += "✓ VIBRATION: Normal operation\n"
        elif metrics['rms'] < 5.0:
            diag_text += "⚠ VIBRATION: Moderate levels - Monitor\n"
        else:
            diag_text += "✗ VIBRATION: High levels - Immediate attention\n"
            
        # Kurtosis analysis
        if metrics['kurtosis'] > 3.5:
            diag_text += "⚠ IMPACT: Detected - Check for mechanical impacts\n"
            
        # Harmonic analysis
        if 'harmonic_ratios' in metrics:
            for harmonic, data in metrics['harmonic_ratios'].items():
                if abs(data['ratio'] - float(harmonic[0])) > 0.1:  # If not exact harmonic
                    diag_text += f"⚠ {harmonic.upper()}: Frequency drift detected\n"
                    
        # Bearing analysis
        bearing_condition = self.bearing_combo.currentText()
        if bearing_condition == "Warning":
            diag_text += "⚠ BEARING: Early stage fault detected\n"
        elif bearing_condition == "Critical":
            diag_text += "✗ BEARING: Severe fault - Replace bearing\n"
            
        # Gear analysis
        gear_condition = self.gear_combo.currentText()
        if gear_condition == "Warning":
            diag_text += "⚠ GEAR: Wear detected - Lubrication check\n"
        elif gear_condition == "Critical":
            diag_text += "✗ GEAR: Severe wear - Immediate replacement\n"
            
        # Unbalance detection
        unbalance_level = self.unbalance_dial.value() / 100.0
        if unbalance_level > 0.5:
            diag_text += "⚠ UNBALANCE: Significant - Balance correction needed\n"
            
        # Misalignment detection
        misalignment_level = self.misalignment_dial.value() / 100.0
        if misalignment_level > 0.4:
            diag_text += "⚠ MISALIGNMENT: Detected - Check coupling alignment\n"
            
        # Looseness detection
        looseness_level = self.looseness_dial.value() / 100.0
        if looseness_level > 0.3:
            diag_text += "⚠ LOOSENESS: Detected - Check mounting bolts\n"
            
        # Resonance detection
        resonance_level = self.resonance_dial.value() / 100.0
        if resonance_level > 1.5:
            diag_text += "⚠ RESONANCE: Detected - Check structural stiffness\n"
            
        self.diagnostics_text.setText(diag_text)
        
    def update_alarms(self, metrics):
        """Update alarm indicators"""
        # Vibration alarm
        if metrics['rms'] < 2.5:
            self.set_alarm_state('rms', 'ok')
        elif metrics['rms'] < 5.0:
            self.set_alarm_state('rms', 'warning')
        else:
            self.set_alarm_state('rms', 'critical')
            
        # Temperature alarm
        temp = self.temp_slider.value()
        if temp < 70:
            self.set_alarm_state('temp', 'ok')
        elif temp < 90:
            self.set_alarm_state('temp', 'warning')
        else:
            self.set_alarm_state('temp', 'critical')
            
        # Bearing alarm
        bearing = self.bearing_combo.currentText()
        if bearing == "Good":
            self.set_alarm_state('bearing', 'ok')
        elif bearing == "Warning":
            self.set_alarm_state('bearing', 'warning')
        else:
            self.set_alarm_state('bearing', 'critical')
            
        # Gear alarm
        gear = self.gear_combo.currentText()
        if gear == "Good":
            self.set_alarm_state('gear', 'ok')
        elif gear == "Warning":
            self.set_alarm_state('gear', 'warning')
        else:
            self.set_alarm_state('gear', 'critical')
            
        # Unbalance alarm
        unbalance = self.unbalance_dial.value() / 100.0
        if unbalance < 0.3:
            self.set_alarm_state('unbalance', 'ok')
        elif unbalance < 0.7:
            self.set_alarm_state('unbalance', 'warning')
        else:
            self.set_alarm_state('unbalance', 'critical')
            
        # Misalignment alarm
        misalignment = self.misalignment_dial.value() / 100.0
        if misalignment < 0.3:
            self.set_alarm_state('misalignment', 'ok')
        elif misalignment < 0.7:
            self.set_alarm_state('misalignment', 'warning')
        else:
            self.set_alarm_state('misalignment', 'critical')
            
        # Looseness alarm
        looseness = self.looseness_dial.value() / 100.0
        if looseness < 0.2:
            self.set_alarm_state('looseness', 'ok')
        elif looseness < 0.6:
            self.set_alarm_state('looseness', 'warning')
        else:
            self.set_alarm_state('looseness', 'critical')
            
        # Resonance alarm
        resonance = self.resonance_dial.value() / 100.0
        if resonance < 1.2:
            self.set_alarm_state('resonance', 'ok')
        elif resonance < 1.8:
            self.set_alarm_state('resonance', 'warning')
        else:
            self.set_alarm_state('resonance', 'critical')
            
    def set_alarm_state(self, alarm_key, state):
        """Set alarm state"""
        if alarm_key in self.alarm_indicators:
            alarm = self.alarm_indicators[alarm_key]
            
            if state == 'ok':
                color = '#00ff88'
                text = 'OK'
            elif state == 'warning':
                color = '#ffaa00'
                text = 'WARNING'
            else:  # critical
                color = '#ff0044'
                text = 'CRITICAL'
                
            alarm['led'].setStyleSheet(f"background-color: {color}; border-radius: 10px;")
            alarm['status'].setText(text)
            alarm['status'].setStyleSheet(f"color: {color}; font-weight: bold;")
            
    def update_rpm(self, value):
        """Update RPM value"""
        self.rpm_lcd.display(value)
        self.update_all_parameters()
        
    def update_load(self, value):
        """Update load value"""
        self.load_lcd.display(value)
        self.update_all_parameters()
        
    def update_temperature(self, value):
        """Update temperature value"""
        self.temp_lcd.display(value)
        self.update_all_parameters()
        
    def update_bearing(self, value):
        """Update bearing condition"""
        self.update_all_parameters()
        
    def update_gear(self, value):
        """Update gear condition"""
        self.update_all_parameters()
        
    def update_unbalance(self, value):
        """Update unbalance level"""
        self.update_all_parameters()
        
    def update_misalignment(self, value):
        """Update misalignment level"""
        self.update_all_parameters()
        
    def update_looseness(self, value):
        """Update looseness level"""
        self.update_all_parameters()
        
    def update_resonance(self, value):
        """Update resonance factor"""
        self.update_all_parameters()
        
    def update_all_parameters(self):
        """Update all parameters in analysis thread"""
        self.analysis_thread.update_parameters(
            self.rpm_slider.value(),
            self.load_slider.value(),
            self.bearing_combo.currentText(),
            self.unbalance_dial.value() / 100.0,
            self.misalignment_dial.value() / 100.0,
            self.temp_slider.value(),
            self.looseness_dial.value() / 100.0,
            self.gear_combo.currentText(),
            self.resonance_dial.value() / 100.0
        )
        
    def toggle_analysis(self):
        """Start/stop analysis"""
        if not self.analysis_thread.isRunning():
            self.analysis_thread.start()
            self.start_button.setText("STOP ANALYSIS")
            self.start_button.setStyleSheet("""
                QPushButton {
                    background-color: #ff0044;
                    color: #ffffff;
                    font-weight: bold;
                    font-size: 14px;
                    padding: 12px;
                    border: none;
                    border-radius: 8px;
                }
                QPushButton:hover {
                    background-color: #cc0033;
                }
            """)
            self.status_label.setText("ANALYZING - Deep Vibration Analysis Active")
            self.status_label.setStyleSheet("color: #00ff88; font-weight: bold; font-size: 12px;")
        else:
            self.analysis_thread.stop()
            self.analysis_thread.wait()
            self.start_button.setText("START ANALYSIS")
            self.start_button.setStyleSheet("""
                QPushButton {
                    background-color: #00ff88;
                    color: #000000;
                    font-weight: bold;
                    font-size: 14px;
                    padding: 12px;
                    border: none;
                    border-radius: 8px;
                }
                QPushButton:hover {
                    background-color: #00cc66;
                }
            """)
            self.status_label.setText("STOPPED - System Ready")
            self.status_label.setStyleSheet("color: #ffaa00; font-weight: bold; font-size: 12px;")
            
    def toggle_recording(self):
        """Start/stop recording"""
        if not self.recording:
            self.recording = True
            self.record_button.setText("STOP RECORDING")
            self.record_button.setStyleSheet("""
                QPushButton {
                    background-color: #ff0044;
                    color: #ffffff;
                    font-weight: bold;
                    padding: 10px;
                    border: none;
                    border-radius: 6px;
                }
            """)
            self.recorded_data = []
            self.status_label.setText("RECORDING - Data Collection Active")
            self.status_label.setStyleSheet("color: #ff8800; font-weight: bold; font-size: 12px;")
        else:
            self.recording = False
            self.record_button.setText("START RECORDING")
            self.record_button.setStyleSheet("""
                QPushButton {
                    background-color: #0088ff;
                    color: #ffffff;
                    font-weight: bold;
                    padding: 10px;
                    border: none;
                    border-radius: 6px;
                }
            """)
            QMessageBox.information(self, "Recording", 
                                  f"Recording stopped. {len(self.recorded_data)} data points recorded.")
            self.status_label.setText("READY - Recording Completed")
            self.status_label.setStyleSheet("color: #00ff88; font-weight: bold; font-size: 12px;")
            
    def run_diagnostics(self):
        """Run comprehensive diagnostics"""
        if len(self.recorded_data) == 0:
            QMessageBox.warning(self, "No Data", "No recorded data available for diagnostics. Start recording first.")
            return
            
        # Perform advanced diagnostics
        diagnostics_report = self.generate_diagnostics_report()
        
        # Show diagnostics in message box
        msg = QMessageBox(self)
        msg.setWindowTitle("Comprehensive Diagnostics Report")
        msg.setText("Advanced Vibration Diagnostics Complete")
        msg.setDetailedText(diagnostics_report)
        msg.setStyleSheet("""
            QMessageBox {
                background-color: #1a1a1a;
                color: #ffffff;
            }
            QTextEdit {
                background-color: #2a2a2a;
                color: #00ff88;
            }
        """)
        msg.exec()
        
    def generate_diagnostics_report(self):
        """Generate detailed diagnostics report"""
        if not self.recorded_data:
            return "No data available for diagnostics."
            
        # Calculate statistics
        rms_values = [d['rms'] for d in self.recorded_data]
        peak_values = [d['peak'] for d in self.recorded_data]
        kurtosis_values = [d['kurtosis'] for d in self.recorded_data]
        
        report = f"""
ADVANCED VIBRATION DIAGNOSTICS REPORT
=====================================

Analysis Period: {len(self.recorded_data)} samples
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

VIBRATION STATISTICS:
--------------------
RMS Value:     {np.mean(rms_values):.3f} ± {np.std(rms_values):.3f} mm/s
Peak Value:    {np.mean(peak_values):.3f} ± {np.std(peak_values):.3f} mm/s
Kurtosis:      {np.mean(kurtosis_values):.2f} ± {np.std(kurtosis_values):.2f}

FREQUENCY ANALYSIS:
------------------
Dominant frequencies detected in the range of interest.

FAULT DETECTION:
---------------
Based on current parameters and analysis:
"""
        
        # Add fault-specific analysis
        bearing_faults = sum(1 for d in self.recorded_data if d['bearing_condition'] != "Good")
        gear_faults = sum(1 for d in self.recorded_data if d['gear_condition'] != "Good")
        high_vibration = sum(1 for d in self.recorded_data if d['rms'] > 4.0)
        
        report += f"""
Bearing Issues:     {bearing_faults}/{len(self.recorded_data)} samples
Gear Issues:        {gear_faults}/{len(self.recorded_data)} samples
High Vibration:     {high_vibration}/{len(self.recorded_data)} samples

RECOMMENDATIONS:
---------------
"""
        
        if np.mean(rms_values) > 4.0:
            report += "• Immediate maintenance recommended - High vibration levels detected\n"
        if bearing_faults > len(self.recorded_data) * 0.3:
            report += "• Bearing replacement recommended - Consistent bearing faults detected\n"
        if gear_faults > len(self.recorded_data) * 0.2:
            report += "• Gear inspection recommended - Gear wear detected\n"
        if np.mean(kurtosis_values) > 3.5:
            report += "• Impact analysis recommended - Mechanical impacts detected\n"
            
        report += """
• Continue monitoring vibration trends
• Schedule regular maintenance checks
• Verify mounting conditions and alignment
"""
        
        return report
        
    def export_data(self):
        """Export recorded data"""
        if len(self.recorded_data) == 0:
            QMessageBox.warning(self, "No Data", "No recorded data to export. Run recording first.")
            return
            
        filename, _ = QFileDialog.getSaveFileName(self, "Export Data", 
                                                f"vibration_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}", 
                                                "Excel Files (*.xlsx);;CSV Files (*.csv);;JSON Files (*.json);;All Files (*)")
        
        if filename:
            try:
                df = pd.DataFrame(self.recorded_data)
                
                if filename.endswith('.xlsx'):
                    df.to_excel(filename, index=False)
                elif filename.endswith('.json'):
                    df.to_json(filename, orient='records', indent=2)
                else:
                    df.to_csv(filename, index=False)
                    
                QMessageBox.information(self, "Export Successful", 
                                      f"Data exported to {filename}\n{len(self.recorded_data)} records exported.")
                
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Error exporting data: {str(e)}")
                
    def reset_analysis(self):
        """Reset analysis"""
        # Stop analysis
        if self.analysis_thread.isRunning():
            self.toggle_analysis()
            
        # Reset parameters
        self.rpm_slider.setValue(1500)
        self.load_slider.setValue(50)
        self.temp_slider.setValue(45)
        self.bearing_combo.setCurrentText("Good")
        self.gear_combo.setCurrentText("Good")
        self.unbalance_dial.setValue(10)
        self.misalignment_dial.setValue(5)
        self.looseness_dial.setValue(0)
        self.resonance_dial.setValue(10)
        
        # Clear recorded data
        self.recorded_data = []
        self.waterfall_data.clear()
        self.diagnostics_history.clear()
        
        # Reset plots
        self.setup_plots()
        
        # Reset alarms
        for alarm_key in self.alarm_indicators:
            self.set_alarm_state(alarm_key, 'ok')
            
        # Clear diagnostics
        self.diagnostics_text.clear()
            
        QMessageBox.information(self, "Reset", "Analysis system has been reset to default state.")
        
    def update_time_display(self):
        """Update time display in status bar"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if hasattr(self, 'statusBar'):
            self.statusBar().showMessage(current_time)

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern look
    
    # Set application icon if available
    try:
        app.setWindowIcon(QIcon('motor_icon.png'))
    except:
        pass
    
    analyzer = AdvancedMotorVibrationAnalyzer()
    analyzer.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
