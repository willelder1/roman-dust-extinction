# roman-dust-extinction

A standalone, instrument-agnostic **Galactic dust-extinction + sky-placement layer**
for [mejiro](https://github.com/AstroMusers/mejiro) simulations. Give a simulation a
real place on the sky (a pointing or a survey footprint) and it applies the correct
**dust extinction** — dimming *and* reddening — to catalogs and images.

It does **not** modify mejiro; it post-processes mejiro's outputs. Everything is
**off by default** (identical to vanilla mejiro until you opt in).

Single file: `pointing_extensions.py`.

## Install

```bash
pip install astropy dustmaps dust_extinction        # core dust
pip install astroquery pandas pyyaml                # optional (stars, footprints, yaml)
python3 -c "import pointing_extensions as pe; pe.fetch_dust_data()"   # one-time SFD dust-map download
```

## What it does

`pointing -> E(B-V) (SFD98 map) -> A_V = R_V·E(B-V) -> A_lambda (Fitzpatrick99 curve) -> dim each band`

Because A_λ is larger at bluer wavelengths, magnitudes both **dim** and **redden**.
`R_V = 3.1` (Milky-Way default) is adjustable.

## Calling it on mejiro inputs

**1. Redden a mejiro magnitude catalog** (feeds photo-z):

```python
import pandas as pd
from pointing_extensions import EnvironmentConfig, Environment

env = Environment(EnvironmentConfig(enabled=True, ra=9.5, dec=-44.0, apply_dust=True))
cat = env.redden_catalog(pd.read_csv("catalog_source.csv"), instrument="roman")
# every mag_<band> column is now dimmed by A_lambda for that pointing
```

**2. Extinct mejiro images** (the exposure cutouts):

```python
import h5py, numpy as np
from pointing_extensions import extinct_image, SkyPointing

bands = ["F106","F129","F158","F184"]
L = h5py.File("mejiro_output.h5","r")["images"]["strong_lens_00000000"]
stack = np.stack([L[k][...] for b in bands for k in L if k.startswith("exposure") and b in k])

# pass a real pointing (looks up E(B-V)), or a value directly
ext = extinct_image(stack, bands, pointing=SkyPointing(9.5, -44.0))   # dust-dimmed & reddened
ext = extinct_image(stack, bands, ebv=0.05)                           # explicit E(B-V)
```

**3. Vary dust across a survey footprint** (per-object sightlines):

```python
env = Environment(EnvironmentConfig(enabled=True, pointing_map="footprint.csv", apply_dust=True))
cat = env.assign_and_redden(catalog_df, instrument="roman")   # adds ra, dec, ebv per object
```

`pointing_map` accepts a CSV with ra/dec columns, an (N,2) `.npy`, or a HEALPix `.fits`.

## Also included (same config drives them)

- **`StellarPopulation`** — foreground Milky-Way star density/magnitudes from
  **TRILEGAL** (Girardi+2005), Gaia, or a toy model; `assign_stellar(df)` varies it
  across the footprint.
- **`Environment` / `EnvironmentConfig`** — one toggleable config (single pointing or
  `pointing_map`) that drives dust *and* stars consistently, for any instrument.

## Tunable

- `rv` (default 3.1) — dust-law shape; change only for special sightlines.
- `dust_map` — `"sfd"` (default) or `"planck"`.
- `instrument` — `"roman"`, `"lsst"`, or a custom `{band: wavelength_micron}` dict.

## References

- Schlegel, Finkbeiner & Davis 1998, *ApJ* 500, 525 — SFD dust map
- Fitzpatrick 1999, *PASP* 111, 63 — reddening law (R_V=3.1)
- Green 2018, *JOSS* 3, 695 — `dustmaps`; Gordon 2024, *JOSS* — `dust_extinction`
- Girardi et al. 2005 — TRILEGAL
