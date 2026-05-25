# System Architecture v2.0

This document outlines the high-performance architecture of the NetGuard AI Anomaly Detection system, specifically tailored for the CIC-IoT 2023 dataset.

## System Flow

```mermaid
graph TD
    subgraph "1. Data Acquisition"
        A[CIC-IoT 2023 Dataset] --> B[Raw CSV Files]
    end

    subgraph "2. Comprehensive Preprocessing"
        B --> C[Log-Transformation]
        C --> D[IQR Clipping ±3xIQR]
        D --> E[Robust Scaling]
        E --> F[Sliding Windows SeqLen=10]
    end

    subgraph "3. Hybrid Model Training"
        F --> G{Is Normal?}
        G -- Yes --> H[LSTM Reservoir Encoder]
        H --> I[Bottleneck H-State]
        I --> J[MLP Decoder Training]
        J --> K[Reconstructed Sequence]
    end

    subgraph "4. Supervised Threshold Tuning"
        K --> L[Compute Val Errors]
        L --> M[Search Best F1 Threshold]
        M --> N[Final Threshold Json]
    end

    subgraph "5. Deployment & Monitoring"
        N --> O[FastAPI Backend]
        F --> O
        O --> P[Real-time SSE Stream]
        P --> Q[Interactive Dashboard]
        Q --> R[Evaluation Metrics & Alerts]
    end

    style H fill:#f9f,stroke:#333,stroke-width:2px
    style J fill:#bbf,stroke:#333,stroke-width:2px
    style Q fill:#dfd,stroke:#333,stroke-width:4px
```

## Key Components

### Reservoir LSTM Autoencoder
To bypass C++ DLL compatibility issues on Windows, the system uses a **Reservoir Computing** paradigm:
- **Encoder**: A randomly initialized, fixed LSTM that maps temporal sequences to a high-dimensional bottleneck.
- **Decoder**: A powerful MLP (Multi-Layer Perceptron) that learns to reconstruct the sequence from the reservoir's state.
- **Training**: Only the Decoder is updated, leading to extremely fast convergence and robust performance.

### Supervised Threshold Optimization
Unlike standard "one-class" models that guess a threshold, this system performs a fine-grained search across the validation set (Benign + Anomalous) to find the exact reconstruction error threshold that maximizes **Precision, Recall, and F1-score**.

### Real-time Simulation Loop
The FastAPI backend serves a simulation of live traffic using the `X_test` data, streaming predictions to the dashboard via **Server-Sent Events (SSE)**.
