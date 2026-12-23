"""SXS catalog interface.

Wraps the ``sxs`` package (≥ 2025.0.0) to provide access to the
Simulating eXtreme Spacetimes (SXS) catalog of numerical-relativity BBH
waveforms stored on Zenodo.

Key design decisions
--------------------
* **Singleton pattern** – ``load()`` stores its result in ``_sxs_catalog_singleton``
  so that repeated calls don't re-parse the ~2000-entry catalog JSON.  Pass
  ``download=True`` or call ``reload()`` to force a fresh download.

* **Lazy path resolution** – individual simulation file paths are resolved on
  demand via ``waveform_filepath_from_simname()`` rather than upfront (which
  would require ~2000 ``sxs.load()`` calls at catalog-load time).  The
  ``_add_paths_to_metadata()`` helper seeds stub empty strings so downstream
  code that checks for key presence never sees a ``KeyError``.

* **Auto-supersede** – ``get()`` passes ``auto_supersede=True`` to
  ``sxs.load()`` so deprecated simulation IDs are resolved transparently.

Public classes
--------------
SXSCatalog
    Registered under the tag ``"SXS"`` in the catalog plugin registry.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

import os
from copy import deepcopy
from pathlib import Path
import sxs
from nrcats import catalog, waveform
from nrcats.registry import register_catalog

# Module-level singleton — same stale-result fix as RITCatalog.
_sxs_catalog_singleton = None

# Extrapolation orders carried by ``ExtraWaveforms.h5`` in the v3 layout, as
# groups ``/Strain_N{k}.dir``.  The default order lives in its own
# ``Strain_N{k}.h5`` and is discovered from the file listing instead, so it is
# deliberately absent here.  ``Strain_Outer`` is also present in that file but
# is an extraction radius rather than an extrapolation order, so it is not an
# integer member of this sequence and callers wanting it must ask by name.
_EXTRA_STRAIN_ORDERS = (3, 4)


@register_catalog("SXS")
class SXSCatalog(catalog.CatalogBase):
    """Catalog interface for the SXS (SpEC) NR waveform collection.

    Wraps the ``sxs`` package to provide a ``CatalogBase``-compatible
    interface over the SXS Zenodo-hosted catalog.  Key design points:

    - Metadata is loaded via ``sxs.load("catalog", download=None)``,
      which returns a ``sxs.Catalog`` dict of all ~2000 simulations.
    - Path columns in the metadata are set to empty strings at load
      time (lazy stub) because resolving real on-disk paths would
      require one ``sxs.load()`` call per simulation (~2000 requests).
      Paths are resolved on demand inside ``get()``.
    - ``get()`` delegates to ``sxs.load(sim_name, auto_supersede=True)``
      and wraps the returned ``sxs.WaveformModes`` in the local
      ``WaveformModes`` subclass.
    - A module-level singleton prevents redundant catalog loads when
      ``load()`` is called multiple times in the same process.

    Example:
        >>> import nrcats as nrcat
        >>> cat = nrcat.SXSCatalog.load(download=False)
        >>> wfm = cat.get("SXS:BBH:0001")
    """

    CATALOG_TYPE = "SXS"

    def __init__(
        self, simulations_dict: dict | None = None, verbosity: int = 0, **kwargs
    ) -> None:
        """Initialise SXSCatalog, loading the sxs catalog if *simulations_dict* is None.

        Args:
            simulations_dict (dict or None): Pre-built simulations dict keyed
                by simulation name → metadata dict.  Pass ``None`` (default)
                to call :meth:`load` automatically.
            verbosity (int): Logging verbosity level. Defaults to 0.
            **kwargs: Forwarded to :meth:`load`.
        """
        if simulations_dict is not None:
            super().__init__(simulations_dict)
        else:
            obj = type(self).load(verbosity=verbosity, **kwargs)
            super().__init__(obj._simulations)
            self._sxs_simulations = obj._sxs_simulations
        self._verbosity = verbosity
        self._add_paths_to_metadata()

    @classmethod
    def load(
        cls, download: bool | None = None, verbosity: int = 0, **kwargs
    ) -> SXSCatalog:
        """Load the SXS catalog.

        This is a wrapper around ``sxs.load``.  The result is cached in a
        module-level singleton; pass ``download=True`` or call
        ``SXSCatalog.reload()`` to force a fresh download.

        Parameters
        ----------
        download : {None, bool}, optional
            If False, this function will look for the catalog in the cache and
            raise an error if it is not found.  If True, this function will
            download the catalog and raise an error if the download fails.
            If None (the default), it will try to download the file, warn but
            fall back to the cache if that fails, and only raise an error if
            the catalog is not found in the cache.
        """
        global _sxs_catalog_singleton
        if _sxs_catalog_singleton is not None and download is not True:
            return _sxs_catalog_singleton

        sxs_sims = sxs.load("simulations", download=download, **kwargs)
        simulations_dict = {k: dict(v) for k, v in sxs_sims.items()}
        _sxs_catalog_singleton = cls(
            simulations_dict=simulations_dict, verbosity=verbosity
        )
        _sxs_catalog_singleton._sxs_simulations = sxs_sims
        return _sxs_catalog_singleton

    @classmethod
    def reload(cls, **kwargs) -> SXSCatalog:
        """Force a fresh download and replace the cached singleton.

        Equivalent to calling ``sxs.Simulations.reload()`` and then reloading.
        """
        global _sxs_catalog_singleton
        import sxs

        if hasattr(sxs.Simulations, "reload"):
            sxs.Simulations.reload()
        _sxs_catalog_singleton = None
        return cls.load(download=True, **kwargs)

    def waveform_filename_from_simname(self, sim_name: str) -> str:
        """Return the bare filename for the strain waveform file.

        Resolves the path on demand by calling ``sxs.load(sim_name,
        download=False)`` and extracting ``sim.strain_path[0]``.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: Filename component only (no directory).
        """
        return os.path.basename(self.waveform_filepath_from_simname(sim_name))

    def waveform_filepath_from_simname(self, sim_name: str) -> str:
        """Return the absolute local path for the strain waveform file.

        Path resolution is lazy: this calls ``sxs.load(sim_name,
        download=False)`` each time it is invoked.  The file may not yet
        exist locally if it has never been downloaded.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: POSIX-style absolute path string.
        """
        sim = sxs.load(sim_name, download=False)
        # The strain_path property returns a tuple (file_name, group)
        waveform_filename = sim.strain_path[0]
        file_path = Path(sim.__file__) / waveform_filename
        if not os.path.exists(file_path):
            if self._verbosity > 2:
                logger.info(
                    f"WARNING: Could not resolve path for {sim_name}"
                    f"..best calculated path = {file_path}"
                )
        return file_path.as_posix()

    def metadata_filename_from_simname(self, sim_name: str) -> str:
        """Return the bare filename for the per-simulation metadata file.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: Filename component only (no directory).
        """
        return os.path.basename(self.metadata_filepath_from_simname(sim_name))

    def metadata_filepath_from_simname(self, sim_name: str) -> str:
        """Return the absolute local path for the per-simulation metadata file.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: POSIX-style absolute path string.
        """
        sim = sxs.load(sim_name, download=False)
        metadata_filename = sim.metadata_path
        file_path = Path(sim.__file__) / metadata_filename
        if not os.path.exists(file_path):
            if self._verbosity > 2:
                logger.info(
                    f"WARNING: Could not resolve path for {sim_name}"
                    f"..best calculated path = {file_path}"
                )
        return file_path.as_posix()

    def psi4_filename_from_simname(self, sim_name: str) -> str:
        """Return the bare filename for the psi4 data file.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: Filename component only (no directory).
        """
        return os.path.basename(self.psi4_filepath_from_simname(sim_name))

    def psi4_filepath_from_simname(self, sim_name: str) -> str:
        """Return the absolute local path for the psi4 data file.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: POSIX-style absolute path string.
        """
        sim = sxs.load(sim_name, download=False)
        # The psi4_path property returns a tuple (file_name, group)
        psi4_filename = sim.psi4_path[0]
        file_path = Path(sim.__file__) / psi4_filename
        if not os.path.exists(file_path):
            if self._verbosity > 2:
                logger.info(
                    f"WARNING: Could not resolve path for {sim_name}"
                    f"..best calculated path = {file_path}"
                )
        return file_path.as_posix()

    def psi4_url_from_simname(self, sim_name: str) -> str:
        """Return the remote download URL for the psi4 data file.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            str: Full HTTP(S) URL from the SXS file manifest.
        """
        sim = sxs.load(sim_name, download=False)
        psi4_filename = sim.psi4_path[0]
        return sim.files.get(psi4_filename)["link"]

    def download_psi4_data(self, sim_name: str) -> None:
        """Download the psi4 data for *sim_name* via the ``sxs`` package.

        Accesses ``sim.psi4`` to trigger the download; the file is cached
        in the ``sxs`` package's own cache directory.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.
        """
        sim = sxs.load(sim_name, download=True)
        # Accessing the psi4 property triggers the download as a side effect
        sim.psi4  # noqa: B018

    def get(
        self,
        sim_name: str,
        extrapolation_order: int = 2,
        download: bool = True,
        lev: int | None = None,
    ) -> waveform.WaveformModes:
        """Load the strain waveform for *sim_name* and return a WaveformModes object.

        Overrides ``CatalogBase.get()`` because SXS waveform loading goes
        entirely through the ``sxs`` package rather than via direct HDF5 reads.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.
                Deprecated IDs are resolved automatically via
                ``auto_supersede=True``.
            extrapolation_order (int): Order of the polynomial extrapolation to
                future null infinity.  Defaults to 2, which is the SXS default
                and the only order stored in ``Strain_N2.h5``; orders 3 and 4
                are read from ``ExtraWaveforms.h5``.  Comparing waveforms across
                orders bounds the systematic error of the extraction to null
                infinity, which is a distinct component of the numerical error
                budget from finite-resolution truncation error.  Raises if the
                requested order is not the one obtained.
            download (bool): Whether to download the waveform if not cached.
                Defaults to True.
            lev (int or None): Resolution level (``LevN``) to load.  ``None``
                (the default) loads the highest level published, which is what
                every result computed before this argument existed used.  Most
                SXS simulations publish two or more levels
                (:meth:`available_levs`), and the mismatch between the two
                highest at a fixed extrapolation order is the standard estimate
                of the finite-resolution truncation error -- the other component
                of the numerical error budget, which the order comparison does
                not see.  Raises if the level obtained is not the one requested.

        Returns:
            nrcats.waveform.WaveformModes: Waveform object with the
            catalog metadata attached.  ``lev_number`` records the level that
            was actually loaded, whether it was chosen or defaulted.
        """
        # sxs >= 2024 uses a Simulation_v3 object; access .strain for WaveformModes.
        # auto_supersede=True resolves deprecated simulation IDs automatically.
        #
        # `extrapolation` is passed to sxs.load() up front rather than only as an
        # exception fallback.  Simulation_v3 reads it in __init__ and its
        # `strain_path` property routes accordingly: the default order comes from
        # Strain_N{k}.h5, while any other order comes from ExtraWaveforms.h5 under
        # the group /Strain_N{k}.dir.  Requesting a non-default order therefore
        # succeeds normally and never raises, so a fallback-only implementation
        # meant `extrapolation_order` was silently ignored and every caller got
        # the default N2 -- including anyone who passed 3 or 4 explicitly.
        extrapolation = f"N{extrapolation_order}"
        # The level rides on the location string, which is the only way the
        # sxs package takes it ("SXS:BBH:1234/Lev5"); a bare ID means the
        # highest level.  auto_supersede carries the suffix across to the
        # superseding simulation.
        location = sim_name if lev is None else f"{sim_name}/Lev{int(lev)}"
        sim_obj = sxs.load(
            location,
            download=download,
            auto_supersede=True,
            extrapolation=extrapolation,
        )
        # Fail loudly here too: a level that silently fell back to the
        # highest would make a "resolution comparison" compare a waveform
        # with itself.  The sxs package raises for an absent level today; this
        # is the guard against that changing under us.
        lev_obtained = getattr(sim_obj, "lev_number", None)
        if lev is not None and lev_obtained != int(lev):
            raise ValueError(
                f"{sim_name}: requested Lev{int(lev)}, got Lev{lev_obtained}. "
                f"Available levels: {self.available_levs(sim_name)}."
            )
        raw_obj = sim_obj.strain

        # Fail loudly rather than silently returning a different order than asked
        # for: the whole point of selecting an order is to compare orders, and a
        # silent substitution would make two "different" waveforms identical.
        actual = getattr(sim_obj, "extrapolation", extrapolation)
        if actual != extrapolation:
            raise ValueError(
                f"{sim_name}: requested extrapolation {extrapolation}, "
                f"got {actual}. Available orders vary by catalog version; "
                f"check sim.files for Strain_*/ExtraWaveforms entries."
            )

        # Get the sim metadata (from our catalog dict, keyed by sim_name)
        sim_metadata = self.get_metadata(sim_name)

        # Build a WaveformModes object; strip keys the parent class doesn't accept
        meta = dict(raw_obj._metadata)
        meta.update({"waveform_data_location": "", "lev_number": lev_obtained})
        meta.pop("metadata", None)  # avoid nested dict conflict
        meta.pop("time", None)
        # What SXS did to this file (centre-of-mass correction, memory), from
        # the sidecar sxs parsed while loading it, under the key sxs itself
        # registers modifications in.  waveform.frame.harmonize undoes these.
        json_data = getattr(raw_obj, "json_data", None)
        if json_data is not None:
            meta["modifications"] = deepcopy(json_data.get("modifications", {}))
        # `metadata`, not `sim_metadata`: WaveformModes.sim_metadata reads
        # _metadata["metadata"], which is the key waveform/loaders.py sets for
        # RIT and MAYA.  Passing it under a different name left every SXS
        # waveform raising KeyError from .sim_metadata, and so from .metadata,
        # .get_parameters() and .label.  The pop above is what makes the name
        # free to reuse here.
        return waveform.WaveformModes(
            raw_obj.data, raw_obj.time, metadata=sim_metadata, **meta
        )

    def available_levs(self, sim_name: str) -> list[int]:
        """Return the resolution levels (``LevN``) published for *sim_name*.

        ``sxs`` reads them from the simulation index, so it costs no download
        and can be called over a whole batch.  Sorted ascending; the last
        entry is the level :meth:`get` loads by default.  A deprecated ID
        lists its successor's levels, which are the ones :meth:`get` loads:
        they differ from its own for 341 of the 394 deprecated BBH IDs.  A
        simulation with one entry publishes a single level, and its truncation
        error cannot be estimated from the catalog.

        Over the v3 catalog's 4,150 BBH simulations, 3,964 publish two or
        more levels.  (Earlier docstrings in this module said the catalog
        publishes one level per simulation; that was wrong, and is the reason
        the resolution floor was not measured sooner.)
        """
        sim = sxs.load(sim_name, download=False, auto_supersede=True)
        return sorted(int(x) for x in sim.lev_numbers)

    def available_extrapolation_orders(
        self, sim_name: str, download: bool = False
    ) -> list[int]:
        """Return the extrapolation orders available for *sim_name*.

        Determined from the simulation's **file listing**, which is already
        cached with the catalog, so this costs no download and can be called
        over a whole batch cheaply.

        The v3 layout stores the default order in ``Strain_N{k}.h5`` and every
        other order in ``ExtraWaveforms.h5`` under groups ``/Strain_N{k}.dir``.
        Group names inside that file cannot be read without fetching it (~21 MB
        per simulation), so when ``ExtraWaveforms.h5`` is present the orders it
        conventionally carries are reported without opening it.  Pass
        ``download=True`` to verify against the actual groups instead of the
        convention -- worth doing once when surveying a new catalog release,
        not per simulation in a loop.

        Args:
            sim_name (str): SXS simulation name.
            download (bool): Open ``ExtraWaveforms.h5`` and read its real group
                names rather than assuming the convention.  Defaults to False.

        Returns:
            list[int]: Sorted extrapolation orders, e.g. ``[2, 3, 4]``.  Only
            the default order is returned when no ``ExtraWaveforms.h5`` exists.

        Note:
            The extrapolation order is **not** the resolution.  Varying the
            order bounds the error of the extraction to null infinity; the
            finite-resolution truncation error is estimated from two levels
            at one order (see :meth:`available_levs` and ``get(..., lev=)``).
            They are different components of the error budget.
        """
        import re

        sim_obj = sxs.load(sim_name, download=False, auto_supersede=True)
        files = getattr(sim_obj, "files", {}) or {}

        orders = set()
        for key in files:
            m = re.search(r"Strain_N(\d+)\.h5$", key)
            if m:
                orders.add(int(m.group(1)))

        has_extra = any(re.search(r"ExtraWaveforms\.h5$", k) for k in files)
        if has_extra:
            if download:
                # Verify by loading.  This is the only honest way to enumerate
                # the groups: they live inside the file, so knowing they exist
                # means fetching it.
                for order in _EXTRA_STRAIN_ORDERS:
                    try:
                        self.get(sim_name, extrapolation_order=order, download=True)
                        orders.add(order)
                    except Exception:  # noqa: BLE001 - this order is absent
                        pass
            else:
                orders.update(_EXTRA_STRAIN_ORDERS)

        return sorted(orders)

    @staticmethod
    def clear_cache(
        sim_names: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict:
        """Delete cached waveform files, freeing disk between processing batches.

        A full pass over the catalog needs far more disk than the waveforms are
        worth keeping: 637 quasi-circular simulations at ~21 MB of
        ``ExtraWaveforms.h5`` each is ~13 GB, and that is before strain files.
        Processing in chunks and clearing between them turns an impossible run
        into a bounded one, at the cost of re-downloading anything needed twice.

        **Only per-simulation waveform directories are removed.**  The catalog
        index (``simulations_*.bz2``, ``catalog.zip``) is deliberately kept: it
        is a few megabytes, it is expensive to rebuild, and every call into the
        catalog needs it.  Deleting it would turn a disk-space optimisation into
        a repeated multi-minute stall.

        Args:
            sim_names (list[str] or None): Simulations to clear, e.g.
                ``["SXS:BBH:1419"]``.  Version suffixes are matched
                automatically, so ``SXS:BBH:1419`` clears ``SXS:BBH:1419v3.0``.
                ``None`` clears **every** cached simulation.
            dry_run (bool): Report what would be freed without deleting.

        Returns:
            dict: ``{"removed": [paths], "bytes_freed": int, "dry_run": bool}``.

        Note:
            Cached data is a pure download cache -- everything removed can be
            fetched again -- so this is safe to call between chunks.  It is not
            safe to call *while* another process is reading the same cache.
        """
        import shutil

        cache = Path(sxs.sxs_directory("cache"))
        if not cache.is_dir():
            return {"removed": [], "bytes_freed": 0, "dry_run": dry_run}

        wanted = None
        if sim_names is not None:
            # Match on the stem so a caller need not know the version suffix.
            wanted = {
                n.split("v")[0] if "v" in n.rsplit(":", 1)[-1] else n for n in sim_names
            }

        removed, freed = [], 0
        for entry in sorted(cache.iterdir()):
            if not entry.is_dir():
                continue  # catalog index files -- never touched
            stem = entry.name
            for marker in ("v",):
                idx = stem.rfind(marker)
                if idx > 0 and stem[idx + 1 :].replace(".", "").isdigit():
                    stem = stem[:idx]
                    break
            if wanted is not None and stem not in wanted:
                continue
            size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            removed.append(str(entry))
            freed += size
            if not dry_run:
                shutil.rmtree(entry, ignore_errors=True)

        return {"removed": removed, "bytes_freed": freed, "dry_run": dry_run}

    def download_waveform_data(self, sim_name: str) -> object:
        """Download the strain waveform data for *sim_name* via ``sxs.load()``.

        First fetches the simulation metadata JSON, then downloads the
        ``rhOverM`` strain file.  Both are handled by the ``sxs`` package's
        download and caching machinery.

        Args:
            sim_name (str): SXS simulation name, e.g. ``"SXS:BBH:0001"``.

        Returns:
            sxs.WaveformModes: Raw waveform object returned by ``sxs.load()``.
        """
        sxs.load(f"{sim_name}/metadata.json")
        return sxs.load(f"{sim_name}/rhOverM")

    def waveform_url_from_simname(self, _sim_name: str) -> str:
        """Not implemented for SXS; downloads are managed by ``sxs.load()``.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("This shouldn't be called.")

    def metadata_url_from_simname(self, _sim_name: str) -> str:
        """Not implemented for SXS; use ``sxs.load()`` instead.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Direct URL access not supported for SXS; use sxs.load()."
        )

    def to_sxs(self) -> "sxs.Simulations":
        """Return the live ``sxs.Simulations`` object backing this catalog."""
        return self._sxs_simulations

    @property
    def simulations_dataframe(self):
        """Return the sxs.SimulationsDataFrame for this catalog."""
        return self._sxs_simulations.dataframe

    @property
    def table(self):
        """Alias for simulations_dataframe."""
        return self.simulations_dataframe

    @property
    def tag(self) -> str:
        """Return the git tag of the catalog snapshot."""
        return self._sxs_simulations.tag

    @property
    def published_at(self) -> str:
        """Return the ISO timestamp from GitHub Releases."""
        return self._sxs_simulations.published_at

    @property
    def modified(self) -> str:
        """Approximate the modified property using published_at."""
        return self.published_at

    def _add_paths_to_metadata(self):
        """Seed per-simulation metadata with empty stub path/URL columns.

        Resolving actual file paths for every SXS simulation would require
        calling ``sxs.load(sim_name)`` ~2000 times at catalog-load time,
        which is prohibitively slow and would trigger unwanted downloads.
        Instead, this method sets empty string placeholders for the six
        path/link columns so that downstream code checking for key presence
        never sees a ``KeyError``.  Actual paths are resolved lazily in
        ``waveform_filepath_from_simname()`` and ``metadata_filepath_from_simname()``.
        """
        metadata_dict = self._simulations
        if not metadata_dict:
            return
        existing_cols = list(next(iter(metadata_dict.values())).keys())
        stub_cols = {
            "metadata_link": "",
            "metadata_location": "",
            "waveform_data_link": "",
            "waveform_data_location": "",
            "psi4_data_link": "",
            "psi4_data_location": "",
        }
        missing = [c for c in stub_cols if c not in existing_cols]
        if missing:
            for sim_meta in metadata_dict.values():
                for col in missing:
                    sim_meta[col] = stub_cols[col]
