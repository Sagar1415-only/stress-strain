# ML-Based Stress-Strain Prediction Demo

This project is a faculty-ready demo based on the reference PPT:
**ML-Based Prediction of Stress-Strain Behavior in Mechanical Components**.

It trains a lightweight machine learning model to predict stress-strain curves
from material properties and loading conditions. The model uses a NumPy-based
ridge regression pipeline, so it works without heavy ML frameworks.

## What It Demonstrates

- Material inputs: Young's modulus, yield strength, Poisson's ratio
- Load inputs: force, cross-section area, boundary constraint, loading type
- ML prediction of full stress-strain curve
- Comparison with a mechanics-inspired reference curve
- Fast browser-based visualization for presentation/demo use

## Project Structure

```text
.
|-- app.py                  # Local web server for the demo
|-- requirements.txt        # Minimal Python dependencies
|-- src/
|   |-- mechanics.py         # Synthetic stress-strain data generator
|   |-- generate_dataset.py  # Creates training data
|   `-- train_model.py       # Trains and exports the ML model
|-- assets/
|   `-- model.json           # Trained model used by the web demo
`-- web/
    |-- index.html
    |-- styles.css
    `-- app.js
```

## Quick Start

Run the demo:

```powershell
python app.py
```

Then open:

```text
http://localhost:8000
```

## Rebuild the Model

```powershell
python src/generate_dataset.py
python src/train_model.py
```

The trained model is saved to `assets/model.json`.

## Presentation Flow

1. Open the browser demo.
2. Start with default material values and show the predicted curve.
3. Increase force or reduce area to show higher stress response.
4. Change loading type from tensile to bending/torsion.
5. Compare ML prediction with the reference curve and discuss speed vs. FEA/testing.

## Note

The dataset is synthetic and generated from mechanics-inspired equations. For a
final research project, replace `data/stress_strain_dataset.csv` with real
tensile-test or FEA data and retrain using the same pipeline.
