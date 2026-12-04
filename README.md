# lqg-polymer-field-generator

Research code for polymer-quantised field operators and a "field strength" controller model, based on the polymer quantisation used in loop quantum gravity research. It includes a sinc(πμ) polymer correction term, an SU(2) gauge-field model, example scripts, and uncertainty-quantification (UQ) checks.

**Status: prototype and exploratory model. No polymer-field generator has been built.** The physics is a theoretical extension. Whether polymer corrections of this size occur in nature is not established, and nothing here has been measured. Earlier text in this README described the generator as the "first essential component" of an FTL drive, and claimed that it operates "entirely within current technological constraints" and avoids the need for exotic matter. Those statements are not supported by the code and have been removed.

## Layout

| Area | Location | Notes |
|---|---|---|
| Polymer quantisation | `src/core/polymer_quantization.py` | `PolymerQuantization` and `PolymerFieldGenerator` |
| Field operators | `src/core/field_operators.py` | Polymer field operators and a quantum-geometric operator algebra |
| Field-strength controller | `src/core/gravitational_field_strength_controller.py` | Configuration and SU(2) gauge-field model |
| Examples | `examples/basic_field_generation.py`, `examples/complete_demonstration.py`, `examples/enhanced_simulation_integration_example.py` | Demonstration scripts |
| Integration | `polymer_field_fusion_integration.py` | Example integration with other repositories in the set |
| UQ | `src/validation/uq_analysis.py` | UQ analysis script |
| Tests | `tests/` | Pytest tests, including integration and UQ tests |
| Docs | `docs/` | Notes, changelog and some historical status reports |

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The requirements file is long because it includes notebook and linting tools. The core examples need `numpy`, `scipy`, `sympy` and `matplotlib`.

## Running

```bash
python examples/basic_field_generation.py
python examples/complete_demonstration.py
python src/validation/uq_analysis.py

# Tests
python -m pytest tests/
```

The scripts do not take command-line arguments. Edit the parameters at the top of each script to change a run.

## Limitations

- The sinc(πμ) factor depends on the polymer parameter μ, which is an input. Results depend on that choice.
- Numerical outputs are sensitive to solver tolerances and discretisation. Check the sensitivity before comparing results.
- Integration examples depend on other repositories. Pin their commit IDs if you need a reproducible combined result.
- The UQ analysis checks the model's internal consistency under the chosen inputs. It is not an experimental validation.

## Licence

See [LICENSE](LICENSE).
