# IoT Adaptive Data Reduction

**Anomaly-sensitive adaptive data reduction for end-to-cloud IoT communication.**

## Overview

IoT devices continuously generate sensor measurements that must be transmitted, stored, and processed by downstream systems. However, transmitting every measurement can consume significant network bandwidth, energy, and storage resources.

Data reduction techniques can address these constraints by limiting the amount of transmitted data. Nevertheless, aggressive reduction may remove measurements that are important for detecting abnormal system behavior.

This project investigates an adaptive data reduction approach designed to reduce IoT communication overhead while preserving the information required for reliable anomaly detection.

The research focuses on the relationship between edge-side data reduction and cloud-side anomaly detection.

## Research Objective

The primary objective is to evaluate whether an edge device can selectively reduce sensor transmissions without significantly compromising the cloud's ability to detect anomalies.

The proposed approach investigates:

- Adaptive transmission decisions based on sensor behavior.
- Preservation of measurements that may indicate abnormal activity.
- Reconstruction of policy-induced missing observations on the cloud side.
- Evaluation of the trade-off between communication reduction and anomaly detection performance.

## System Architecture

The conceptual architecture follows an edge-to-cloud communication model:

```text
+----------------------+
|     IoT Sensors      |
|  Physical / Dataset  |
+----------+-----------+
           |
           v
+----------------------+
|     Edge Device      |
|                      |
|  Data Acquisition    |
|  Adaptive Reduction  |
+----------+-----------+
           |
           | Reduced data
           v
+----------------------+
|   Communication      |
|   MQTT / Wi-Fi       |
+----------+-----------+
           |
           v
+----------------------+
|      Cloud Side      |
|                      |
|  Data Reconstruction |
|  Anomaly Detection   |
|  Performance Metrics |
+----------------------+
```

The architecture is intended to support experimentation with both dataset-driven simulations and, eventually, physical IoT devices.

## Methodology

The project follows an incremental experimental methodology.

### 1. Data Ingestion

The ingestion layer provides a unified interface for loading sensor recordings and their corresponding ground-truth labels.

The initial experimental dataset is [SKAB (Skoltech Anomaly Benchmark)](https://github.com/waico/SKAB).

### 2. Preprocessing

The preprocessing layer prepares recordings for experiments while preserving the original sensor measurements and timestamps.

Its responsibilities include:

- Recording inspection and profiling.
- Detection and characterization of missing observations.
- Validation and management of experimental dataset splits.
- Selection of sensor channels.

An important distinction is maintained between:

- **Source-induced missing observations:** measurements that were never recorded.
- **Policy-induced missing observations:** measurements that existed but were intentionally not transmitted by the edge device.

Preprocessing does not interpolate, reconstruct, or otherwise invent missing measurements.

### 3. Adaptive Data Reduction

The edge-side component will evaluate incoming measurements and decide whether they should be transmitted.

The approach investigates measurement significance using statistical deviation and temporal variation.

### 4. Cloud Reconstruction and Anomaly Detection

The cloud-side component will reconstruct policy-induced missing observations and evaluate the impact of data reduction on anomaly detection.

The evaluation will consider detection performance alongside communication and resource consumption.

## Evaluation Metrics

The experimental evaluation will consider:

| Metric | Purpose |
|---|---|
| Data Reduction Ratio (DRR) | Measures the reduction in transmitted data |
| Recall | Measures the proportion of detected anomalies |
| False Negative Rate (FNR) | Measures missed anomalies |
| F1-score | Evaluates the balance between precision and recall |
| Detection Delay | Measures the time required to detect an anomaly |
| CPU and Memory Usage | Evaluates computational overhead |
| Energy Consumption | Evaluates the energy cost where measurable |

## Technology Stack

The project currently uses or plans to investigate the following technologies:

- **Python** — experimental framework and data processing.
- **NumPy / Pandas / SciPy** — numerical and data operations.
- **Scikit-learn** — machine learning and anomaly detection.
- **Matplotlib** — experimental visualization.
- **pytest** — automated testing.
- **ESP32** — target edge hardware.
- **MQTT** — IoT communication protocol.
- **Docker** — reproducible experimental and deployment environments.

The technology stack may evolve as the research progresses.

## Project Structure

```text
adaptive-data-reduction/
├── configs/
├── src/
│   └── iot_reduction/
│       ├── domain/
│       ├── ingestion/
│       └── preprocessing/
├── tests/
│   ├── unit/
│   └── architecture/
├── pyproject.toml
├── README.md
└── .gitignore
```

The structure will evolve as additional components are implemented.

## Installation

Clone the repository:

```bash
git clone https://github.com/AboubacarSow/iot-adaptive-data-reduction.git
cd iot-adaptive-data-reduction
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
pip install -e ".[dev]"
```

## Running Tests

Run the test suite using:

```bash
pytest
```

## Research Status

This project is under active development.

Current work focuses on:

- Domain modeling.
- Dataset ingestion and validation.
- Sensor data profiling.
- Missing observation detection.
- Preprocessing and experimental data management.

Adaptive reduction, cloud reconstruction, and end-to-end evaluation will be developed incrementally.

## Research Context

This work is conducted as part of an undergraduate research project investigating anomaly-sensitive adaptive data reduction in end-to-cloud IoT communication.

## License

License to be determined.