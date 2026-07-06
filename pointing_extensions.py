"""
pointing_extensions.py — instrument/survey-agnostic, toggleable sky-condition layer.

STANDALONE. Does NOT import or modify the mejiro package.

Design:
  * This layer runs BEFORE an instrument/survey is chosen. You define a pointing
    (RA, Dec) and switch effects on/off. The effects are expressed in
    instrument-independent terms (E(B-V); a stellar density model), and are only
    realized in concrete bands once you tell it which instrument's filter set to use.
  * Everything is OFF by default -> identical to vanilla mejiro until you opt in.
  * Works with ANY instrument/survey: band realization is driven by a filter
    registry (BAND_WAVELENGTHS) you can extend, or a custom {band: wl_micron} dict.

Pieces:
  EnvironmentConfig : the on/off switches + pointing + model choices (dataclass / YAML)
  Environment       : orchestrator; pass-through when disabled
  SkyPointing       : (RA,Dec) -> Galactic (l,b)
  DustExtinction    : E(B-V) at the pointing -> per-band A_lambda; redden magnitudes
  StellarPopulation : foreground stars at the pointing (toy | gaia | trilegal file)

Optional deps (install only what you use):
  pip install astropy dustmaps dust_extinction astroquery pyyaml

Research priors (see notes at each method):
  dust map     : SFD98 (Schlegel, Finkbeiner & Davis 1998) / Planck
  reddening law: Fitzpatrick (1999), R_V=3.1
  star counts  : TRILEGAL (Girardi et al. 2005) / Besancon / Gaia DR3
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

# Effective wavelengths [micron] per band, per instrument. Extend freely; the
# layer stays instrument-agnostic by looking band wavelengths up here.
BAND_WAVELENGTHS = {
    "roman": {"F062": 0.620, "F087": 0.869, "F106": 1.060, "F129": 1.293,
              "F146": 1.464, "F158": 1.577, "F184": 1.842, "F213": 2.125},
    "lsst":  {"u": 0.368, "g": 0.478, "r": 0.622, "i": 0.763, "z": 0.905, "y": 1.005},
    # add 'jwst', 'hst', 'hwo' ... as needed, or pass a custom dict at call time
}


# --------------------------------------------------------------------------- #
class PointingMap:
    """A survey footprint = a set of pointing centers (RA, Dec), optional weights.

    Load whatever you generated on jupiter via from_file():
      * a CSV / whitespace table with ra/dec columns (auto-detected)
      * an (N, 2) .npy array of [ra, dec]
      * a HEALPix map .fits (pixels with value>0 become weighted pointings)
    Then sample() draws per-object positions across the footprint.
    """

    def __init__(self, ra, dec, weight=None):
        self.ra = np.asarray(ra, float)
        self.dec = np.asarray(dec, float)
        self.weight = np.ones(len(self.ra)) if weight is None else np.asarray(weight, float)

    @classmethod
    def from_file(cls, path, ra_col=None, dec_col=None, weight_col=None):
        if path.endswith(".npy"):
            a = np.load(path)
            return cls(a[:, 0], a[:, 1])
        if path.endswith((".fits", ".fit", ".fits.gz")):
            try:  # HEALPix map?
                import healpy as hp
                m = hp.read_map(path)
                nside = hp.get_nside(m)
                pix = np.where(m > 0)[0]
                th, ph = hp.pix2ang(nside, pix)
                return cls(np.degrees(ph), 90.0 - np.degrees(th), m[pix])
            except Exception:
                from astropy.table import Table
                df = Table.read(path).to_pandas()
        else:
            import pandas as pd
            try:
                df = pd.read_csv(path)
            except Exception:
                df = pd.read_csv(path, delim_whitespace=True, comment="#")

        def find(cands):
            for c in df.columns:
                if c.lower() in cands:
                    return c
            raise ValueError(f"no RA/Dec column among {cands}; columns={list(df.columns)}")

        rc = ra_col or find({"ra", "ra_deg", "ra_center", "racen", "ra_cen"})
        dc = dec_col or find({"dec", "dec_deg", "dec_center", "deccen", "dec_cen"})
        w = df[weight_col].to_numpy() if weight_col else None
        return cls(df[rc].to_numpy(), df[dc].to_numpy(), w)

    def coords(self):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        return SkyCoord(self.ra * u.deg, self.dec * u.deg)

    def sample(self, n, rng=None):
        """Draw n (ra, dec) positions, weighted by the footprint weights."""
        rng = rng or np.random.default_rng()
        idx = rng.choice(len(self.ra), size=n, p=self.weight / self.weight.sum())
        return self.ra[idx], self.dec[idx]


# --------------------------------------------------------------------------- #
@dataclass
class EnvironmentConfig:
    """All switches in one place. enabled=False -> the whole layer is a no-op."""
    enabled: bool = False            # master on/off
    ra: float | None = None          # single pointing [deg]
    dec: float | None = None
    pointing_map: str | None = None  # OR a footprint file (overrides ra/dec); area mode
    # per-effect toggles (only consulted when enabled)
    apply_dust: bool = True
    add_stars: bool = True
    # dust options
    dust_map: str = "sfd"            # 'sfd' | 'planck'
    rv: float = 3.1
    # stellar options
    stellar_model: str = "toy"            # 'toy' | 'gaia' | 'trilegal'
    trilegal_file: str | None = None      # path to a downloaded TRILEGAL catalog
    trilegal_area_deg2: float = 1.0       # field area [deg^2] used in the TRILEGAL query
    stellar_band: str = "F129"            # Roman band for star counts (Roman-only for now)
    g_limit: float = 27.0

    @classmethod
    def from_yaml(cls, path):
        import yaml
        with open(path) as fh:
            return cls(**(yaml.safe_load(fh).get("environment", {})))


# --------------------------------------------------------------------------- #
class SkyPointing:
    def __init__(self, ra_deg, dec_deg, frame="icrs"):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        self.coord = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame=frame)
        g = self.coord.galactic
        self.l, self.b = float(g.l.deg), float(g.b.deg)

    def __repr__(self):
        return f"SkyPointing(ra={self.coord.icrs.ra.deg:.4f}, dec={self.coord.icrs.dec.deg:.4f}; l={self.l:.3f}, b={self.b:.3f})"


# --------------------------------------------------------------------------- #
class DustExtinction:
    """Galactic reddening -> per-band extinction. Bands supplied at call time, so
    this is instrument-agnostic. Prior: SFD98 map + Fitzpatrick99 law (R_V=3.1)."""

    def __init__(self, rv=3.1):
        self.rv = rv

    def ebv(self, pointing, which="sfd"):
        if which == "sfd":
            from dustmaps.sfd import SFDQuery
            return float(SFDQuery()(pointing.coord))
        if which == "planck":
            from dustmaps.planck import PlanckQuery
            return float(PlanckQuery()(pointing.coord))
        raise ValueError("dust_map must be 'sfd' or 'planck'")

    def a_lambda(self, ebv, bands: dict):
        """bands = {band_name: eff_wavelength_micron}. Returns {band: A_mag}."""
        av = self.rv * ebv
        try:
            from dust_extinction.parameter_averages import F99
            import astropy.units as u
            law = F99(Rv=self.rv)
            return {b: float(law(wl * u.micron) * av) for b, wl in bands.items()}
        except Exception:
            # rough fallback only if dust_extinction is unavailable
            return {b: float((wl / 0.55) ** -1.7 * av) for b, wl in bands.items()}


def extinct_image(images, bands, ebv=None, pointing=None, rv=3.1, instrument="roman"):
    """Apply Galactic dust extinction to an image cutout (uniform foreground screen).

    images     : ndarray, (H, W) for one band or (n_bands, H, W) for a stack.
    bands      : band name (str) for a 2-D image, or list of names for a stack.
    ebv        : E(B-V) to use directly; if None, looked up from `pointing`.
    pointing   : a SkyPointing (used when ebv is None) -> E(B-V) from the dust map.
    instrument : which BAND_WAVELENGTHS table to read effective wavelengths from.

    Returns the dimmed (and, across bands, reddened) image(s), same shape. Each band
    is multiplied by 10**(-0.4 * A_lambda). NOTE: this scales the whole exposure
    (incl. sky/noise); exact for a noiseless source image, approximate for a noisy
    exposure but negligible error at high Galactic latitude (small E(B-V)).
    """
    dust = DustExtinction(rv)
    if ebv is None:
        if pointing is None:
            raise ValueError("give either ebv=... or pointing=SkyPointing(...)")
        ebv = dust.ebv(pointing)
    table = BAND_WAVELENGTHS.get(instrument, {}) if isinstance(instrument, str) else dict(instrument)

    images = np.asarray(images, float)
    single = images.ndim == 2
    band_list = [bands] if single else list(bands)
    stack = images[None] if single else images
    a = dust.a_lambda(ebv, {b: table[b] for b in band_list if b in table})
    out = stack.copy()
    for i, b in enumerate(band_list):
        out[i] = stack[i] * 10 ** (-0.4 * a.get(b, 0.0))
    return out[0] if single else out


# --------------------------------------------------------------------------- #
def read_trilegal(path):
    """Read a TRILEGAL output catalog (Girardi et al. 2005): a whitespace-separated
    table whose first row is the column header (filter mags, Gc, logAge, Av, ...)."""
    import pandas as pd
    return pd.read_csv(path, sep=r"\s+", comment="#")


class TrilegalPrior:
    """Stellar number counts + magnitudes from a downloaded TRILEGAL catalog.

    Query TRILEGAL once per field (web form or the `ezpadova` package) for the Roman
    photometric system, then pass the output file and the FIELD AREA used in that
    query [deg^2]. Gives a research-grade stellar density (stars/deg^2) and a
    magnitude sample. Citation: Girardi et al. (2005).

    Roman query params (typical): photometric system = Roman/WFIRST, your field's
    (l, b), an area of ~0.1-1 deg^2, and a limiting magnitude fainter than your cut.
    """

    def __init__(self, path, area_deg2, l=None, b=None):
        self.df = read_trilegal(path)
        self.area = float(area_deg2)
        self.l, self.b = l, b

    def column(self, band):
        """Find the TRILEGAL magnitude column for a Roman band like 'F129'."""
        code = "".join(ch for ch in band if ch.isdigit())          # 'F129' -> '129'
        cands = [c for c in self.df.columns if code in c]
        if not cands:
            raise KeyError(f"no TRILEGAL column matches band {band}; "
                           f"columns={list(self.df.columns)}")
        for c in cands:                                            # prefer a Roman-ish prefix
            if c[0].upper() in ("F", "R", "W"):
                return c
        return cands[0]

    def density(self, band="F129", mag_limit=27.0):
        col = self.column(band)
        return float((self.df[col] < mag_limit).sum()) / self.area

    def magnitudes(self, band="F129", mag_limit=27.0):
        col = self.column(band)
        v = self.df[col].to_numpy(float)
        return v[v < mag_limit]


class TrilegalGrid:
    """Several TRILEGAL fields at known (l, b) -> a density that varies across a
    footprint. Build from a list of TrilegalPrior objects (each with l, b set);
    density_at() returns the nearest field's value (swap in smoother interpolation
    once you sample the grid densely)."""

    def __init__(self, priors):
        self.priors = list(priors)
        self.lb = np.array([[p.l, p.b] for p in self.priors], float)

    def density_at(self, l, b, band="F129", mag_limit=27.0):
        i = int(np.argmin((self.lb[:, 0] - l) ** 2 + (self.lb[:, 1] - b) ** 2))
        return self.priors[i].density(band, mag_limit)


# --------------------------------------------------------------------------- #
class StellarPopulation:
    """Foreground Milky-Way stars at a pointing. Model is selectable:
       'toy'      -> offline analytic density (NOT calibrated; placeholder)
       'gaia'     -> real Gaia DR3 stars (bright end, G<~21)
       'trilegal' -> TRILEGAL catalog (Girardi+2005); research-grade, needs a
                     downloaded file + the query's field area [deg^2]."""

    def __init__(self, pointing, model="toy", trilegal_file=None,
                 trilegal_area_deg2=1.0, band="F129"):
        self.p = pointing
        self.model = model
        self.trilegal_file = trilegal_file
        self.trilegal_area = trilegal_area_deg2
        self.band = band
        self._prior = None

    def _trilegal(self):
        if self._prior is None:
            if not self.trilegal_file:
                raise ValueError("stellar_model='trilegal' needs trilegal_file=<path> "
                                 "and trilegal_area_deg2=<query area>")
            self._prior = TrilegalPrior(self.trilegal_file, self.trilegal_area,
                                        getattr(self.p, "l", None), getattr(self.p, "b", None))
        return self._prior

    def density(self, mag_limit=27.0):
        if self.model == "trilegal":
            return self._trilegal().density(self.band, mag_limit)
        if self.model == "gaia":
            from astroquery.gaia import Gaia
            import astropy.units as u
            t = Gaia.cone_search_async(self.p.coord, radius=2 * u.arcmin).get_results()
            return len(t) / (np.pi * (2 / 60.0) ** 2)             # stars/deg^2 (G<~21)
        # toy: PLACEHOLDER exponential in |b| -- not calibrated
        base = 5.0e4 * np.exp(-abs(self.p.b) / 20.0) + 2.0e3
        return float(base * 10 ** (0.3 * (mag_limit - 24.0)))

    def sample(self, fov_arcsec, mag_limit=27.0, rng=None):
        rng = rng or np.random.default_rng()
        n = rng.poisson(self.density(mag_limit) * (fov_arcsec / 3600.0) ** 2)
        xs, ys = rng.uniform(0, fov_arcsec, n), rng.uniform(0, fov_arcsec, n)
        if self.model == "trilegal":
            pool = self._trilegal().magnitudes(self.band, mag_limit)
            mags = rng.choice(pool, n) if len(pool) else np.full(n, np.nan)
        else:
            mags = mag_limit + (1 / 0.3) * np.log10(rng.uniform(0, 1, n) + 1e-9)
        return list(zip(xs, ys, mags))


# --------------------------------------------------------------------------- #
class Environment:
    """The toggleable, instrument-agnostic front layer. Construct it BEFORE you
    pick an instrument/survey; apply its effects once you know the bands."""

    def __init__(self, config: EnvironmentConfig):
        self.cfg = config
        self.map = (PointingMap.from_file(config.pointing_map)
                    if config.enabled and config.pointing_map else None)
        self.pointing = (SkyPointing(config.ra, config.dec)
                         if config.enabled and config.ra is not None else None)
        self._ebv = None

    # ---- dust -------------------------------------------------------------- #
    def ebv(self):
        if not (self.cfg.enabled and self.cfg.apply_dust):
            return 0.0
        if self._ebv is None:
            self._ebv = DustExtinction(self.cfg.rv).ebv(self.pointing, self.cfg.dust_map)
        return self._ebv

    def bands_for(self, instrument, mag_columns):
        """Map mag_<band> columns to effective wavelengths for the chosen instrument."""
        table = BAND_WAVELENGTHS.get(instrument, {}) if isinstance(instrument, str) else dict(instrument)
        out = {}
        for c in mag_columns:
            b = c[len("mag_"):]
            if b in table:
                out[b] = table[b]
        return out

    def redden_catalog(self, df, instrument):
        """Redden mag_<band> columns for the selected instrument. No-op if disabled."""
        if not (self.cfg.enabled and self.cfg.apply_dust):
            return df
        mag_cols = [c for c in df.columns if c.startswith("mag_")]
        bands = self.bands_for(instrument, mag_cols)
        a = DustExtinction(self.cfg.rv).a_lambda(self.ebv(), bands)
        out = df.copy()
        for c in mag_cols:
            out[c] = out[c] + a.get(c[len("mag_"):], 0.0)
        return out

    def assign_and_redden(self, df, instrument, rng=None):
        """AREA MODE: give each row a real (RA, Dec) drawn from the pointing map,
        look up its OWN E(B-V), and redden by that — so extinction varies across
        the footprint. Adds ra/dec/ebv columns. Falls back to single-pointing
        reddening if no map is set; no-op if disabled or dust off."""
        if not (self.cfg.enabled and self.cfg.apply_dust):
            return df
        if self.map is None:
            return self.redden_catalog(df, instrument)
        rng = rng or np.random.default_rng()
        ra, dec = self.map.sample(len(df), rng)
        from dustmaps.sfd import SFDQuery
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        ebv = np.asarray(SFDQuery()(SkyCoord(ra * u.deg, dec * u.deg)), float)

        mag_cols = [c for c in df.columns if c.startswith("mag_")]
        bands = self.bands_for(instrument, mag_cols)
        # per-band A/E(B-V) coefficient (scalar), then vectorized over all rows
        try:
            from dust_extinction.parameter_averages import F99
            law = F99(Rv=self.cfg.rv)
            coeff = {b: float(law(wl * u.micron)) * self.cfg.rv for b, wl in bands.items()}
        except Exception:
            coeff = {b: (wl / 0.55) ** -1.7 * self.cfg.rv for b, wl in bands.items()}

        out = df.copy()
        out["ra"], out["dec"], out["ebv"] = ra, dec, ebv
        for c in mag_cols:
            b = c[len("mag_"):]
            if b in coeff:
                out[c] = out[c] + coeff[b] * ebv
        return out

    # ---- stars ------------------------------------------------------------- #
    def stellar_field(self, fov_arcsec):
        """Star list for a cutout at this pointing. Empty if disabled."""
        if not (self.cfg.enabled and self.cfg.add_stars):
            return []
        sp = StellarPopulation(self.pointing, self.cfg.stellar_model, self.cfg.trilegal_file,
                               self.cfg.trilegal_area_deg2, self.cfg.stellar_band)
        return sp.sample(fov_arcsec, self.cfg.g_limit)

    def set_trilegal_grid(self, priors):
        """Attach a TrilegalGrid (list of TrilegalPrior at different l,b) so stellar
        density varies across the footprint instead of using one field everywhere."""
        self.trilegal_grid = TrilegalGrid(priors)
        return self

    def assign_stellar(self, df, rng=None):
        """AREA MODE: tag each row with the local foreground stellar density
        [stars/deg^2] at its footprint position. Adds 'l', 'b', 'stellar_density'.
        Reuses ra/dec if assign_and_redden already added them. No-op if disabled or
        stars off. With stellar_model='trilegal': uses an attached grid if present,
        else the single field's density (constant across the footprint, with l,b varying)."""
        if not (self.cfg.enabled and self.cfg.add_stars):
            return df
        rng = rng or np.random.default_rng()
        if {"ra", "dec"}.issubset(df.columns):
            ra, dec = df["ra"].to_numpy(float), df["dec"].to_numpy(float)
        elif self.map is not None:
            ra, dec = self.map.sample(len(df), rng)
        elif self.pointing is not None:
            ra = np.full(len(df), self.pointing.coord.icrs.ra.deg)
            dec = np.full(len(df), self.pointing.coord.icrs.dec.deg)
        else:
            return df
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        gal = SkyCoord(ra * u.deg, dec * u.deg).galactic
        l, b = gal.l.deg, gal.b.deg
        mlim = self.cfg.g_limit

        if self.cfg.stellar_model == "trilegal" and getattr(self, "trilegal_grid", None):
            dens = np.array([self.trilegal_grid.density_at(li, bi, self.cfg.stellar_band, mlim)
                             for li, bi in zip(l, b)])
        elif self.cfg.stellar_model == "trilegal":
            d0 = StellarPopulation(self.pointing, "trilegal", self.cfg.trilegal_file,
                                   self.cfg.trilegal_area_deg2, self.cfg.stellar_band).density(mlim)
            dens = np.full(len(df), d0)
        else:  # toy: vectorized exponential in |b|
            dens = (5.0e4 * np.exp(-np.abs(b) / 20.0) + 2.0e3) * 10 ** (0.3 * (mlim - 24.0))

        out = df.copy()
        out["l"], out["b"], out["stellar_density"] = l, b, dens
        return out

    def summary(self):
        if not self.cfg.enabled:
            return "Environment: DISABLED (vanilla mejiro behavior)"
        s = [f"Environment ENABLED at {self.pointing}"]
        if self.cfg.apply_dust:
            s.append(f"  dust: {self.cfg.dust_map}, E(B-V)={self.ebv():.4f}")
        if self.cfg.add_stars:
            s.append(f"  stars: model={self.cfg.stellar_model}")
        return "\n".join(s)


def fetch_dust_data():
    """One-time SFD dust-map download."""
    import dustmaps.sfd
    dustmaps.sfd.fetch()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("ra", type=float); ap.add_argument("dec", type=float)
    ap.add_argument("--instrument", default="roman")
    ap.add_argument("--off", action="store_true", help="show the disabled (no-op) path")
    args = ap.parse_args()

    cfg = EnvironmentConfig(enabled=not args.off, ra=args.ra, dec=args.dec)
    env = Environment(cfg)
    print(env.summary())
    if cfg.enabled:
        print("example A_lambda for", args.instrument, ":")
        bands = BAND_WAVELENGTHS.get(args.instrument, {})
        for b, a in DustExtinction(cfg.rv).a_lambda(env.ebv(), bands).items():
            print(f"   {b}: {a:.4f}")
        print(f"~{len(env.stellar_field(8.0))} stars in an 8\" cutout (model={cfg.stellar_model})")
