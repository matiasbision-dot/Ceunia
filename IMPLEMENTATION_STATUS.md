# CEUNIA 3-6-9 — Implementation status

## Corrected reference implementation

`ceunia_369.py` is the causal reference implementation for offline research:
- Nine features are represented by the single `FEATURE_DIM` constant.
- Predictions at index `t` use rows through `t` only.
- The supervised target is the close-to-close return from `t` to `t+1`.
- Online model updates occur after the next-period outcome is observed.
- Long and short directional agreement are treated symmetrically.
- The output is a simulated signal, not a broker order or investment recommendation.

## Tests

Run:
```bash
python -m unittest discover -s tests -v
```

Tests cover feature dimensionality, invalid model dimensions, temporal causality, next-period target alignment and sequential simulation output.

## Limitations

This is not a validated trading strategy. It uses synthetic data in the repository's example context. It does not model market impact, realistic execution, spread/commission accounting in portfolio returns, slippage, survivorship bias, walk-forward validation, capital constraints or regulatory obligations. No broker integration or real-money execution is included.

The original single-block README experiment is retained as historical material. Use `ceunia_369.py` as the corrected reference implementation; do not infer performance from the legacy block.
