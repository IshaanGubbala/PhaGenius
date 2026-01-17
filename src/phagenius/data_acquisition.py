"""
Data acquisition module for PhaGenius.

This module handles downloading and managing genomic data from:
- INPHARED: Curated phage genome database
- NCBI: Bacterial pathogen genomes via datasets CLI
- PhageScope: Computational phage-host predictions (supplementary)

The module provides both programmatic API and CLI interfaces.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator
from urllib.error import HTTPError, URLError

import pandas as pd

from .config import DATA_DIR, RAW_DIR, PHAGE_GENOME_DIR, BACTERIA_GENOME_DIR

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration and Constants
# =============================================================================

# INPHARED moved to S3 hosting in late 2024
INPHARED_BASE_URL = "https://millardlab-inphared.s3.climb.ac.uk/"
INPHARED_FILES = {
    "metadata": "{date}_data.tsv.gz",
    "metadata_no_refseq": "{date}_data_excluding_refseq.tsv.gz",
    "genomes_fasta": "{date}_genomes.fa.gz",
    "genomes_no_refseq": "{date}_genomes_excluding_refseq.fa.gz",
    "proteins": "{date}_vConTACT2_proteins.faa.gz",
    "gene_to_genome": "{date}_vConTACT2_gene_to_genome.csv.gz",
}

# Target pathogens for LMIC focus
TARGET_PATHOGENS = {
    "klebsiella_pneumoniae": {
        "taxon": "Klebsiella pneumoniae",
        "ncbi_taxid": 573,
        "priority": 1,
        "description": "Carbapenem-resistant K. pneumoniae - critical priority pathogen",
    },
    "acinetobacter_baumannii": {
        "taxon": "Acinetobacter baumannii",
        "ncbi_taxid": 470,
        "priority": 1,
        "description": "Carbapenem-resistant A. baumannii - critical priority pathogen",
    },
    "pseudomonas_aeruginosa": {
        "taxon": "Pseudomonas aeruginosa",
        "ncbi_taxid": 287,
        "priority": 1,
        "description": "Carbapenem-resistant P. aeruginosa - critical priority pathogen",
    },
    "escherichia_coli": {
        "taxon": "Escherichia coli",
        "ncbi_taxid": 562,
        "priority": 2,
        "description": "ESBL-producing and carbapenem-resistant E. coli",
    },
    "enterobacter_cloacae": {
        "taxon": "Enterobacter cloacae complex",
        "ncbi_taxid": 550,
        "priority": 2,
        "description": "Carbapenem-resistant Enterobacter",
    },
    "staphylococcus_aureus": {
        "taxon": "Staphylococcus aureus",
        "ncbi_taxid": 1280,
        "priority": 2,
        "description": "Methicillin-resistant S. aureus (MRSA)",
    },
}


@dataclass
class DownloadProgress:
    """Track download progress."""

    total_bytes: int = 0
    downloaded_bytes: int = 0
    filename: str = ""
    start_time: datetime = field(default_factory=datetime.now)

    @property
    def percent(self) -> float:
        if self.total_bytes == 0:
            return 0.0
        return (self.downloaded_bytes / self.total_bytes) * 100

    @property
    def elapsed_seconds(self) -> float:
        return (datetime.now() - self.start_time).total_seconds()

    @property
    def speed_mbps(self) -> float:
        if self.elapsed_seconds == 0:
            return 0.0
        return (self.downloaded_bytes / 1024 / 1024) / self.elapsed_seconds


@dataclass
class DownloadResult:
    """Result of a download operation."""

    success: bool
    filepath: Path | None
    message: str
    size_bytes: int = 0
    checksum: str = ""
    elapsed_seconds: float = 0.0


# =============================================================================
# INPHARED Data Acquisition
# =============================================================================

class INPHAREDDownloader:
    """
    Download and manage INPHARED phage genome database.

    INPHARED (INfrastructure for a PHAge REference Database) provides
    curated, annotated phage genomes with quality-controlled metadata.
    """

    def __init__(
        self,
        output_dir: Path | None = None,
        date: str | None = None,
    ):
        """
        Initialize INPHARED downloader.

        Args:
            output_dir: Directory to store downloaded files
            date: INPHARED release date (format: 1Jul2024). If None, uses latest.
        """
        self.output_dir = output_dir or (RAW_DIR / "phages" / "inphared")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Default to a known working date if not specified
        self.date = date or self._get_latest_date()

        self._progress_callback: Callable[[DownloadProgress], None] | None = None

    def _get_latest_date(self) -> str:
        """
        Get the latest available INPHARED release date.

        Tries to fetch the latest date from the S3 bucket.
        Falls back to a known recent date if fetching fails.
        """
        # Known working dates on S3 (format varies: 14Apr2025, 6Nov2024, 1Sep2024)
        known_dates = [
            "14Apr2025",
            "6Nov2024",
            "1Sep2024",
            "1Jun2024",
            "1Mar2024",
            "1Jan2024",
        ]

        for date in known_dates:
            test_url = INPHARED_BASE_URL + INPHARED_FILES["metadata"].format(date=date)
            try:
                req = urllib.request.Request(test_url, method="HEAD")
                urllib.request.urlopen(req, timeout=10)
                logger.info(f"Found INPHARED release: {date}")
                return date
            except (HTTPError, URLError):
                continue

        # Fallback to a known working date
        logger.warning("Could not determine latest INPHARED date, using fallback")
        return "6Nov2024"

    def _decompress_gzip(self, gz_path: Path, output_path: Path | None = None) -> Path:
        """
        Decompress a gzipped file.

        Args:
            gz_path: Path to the .gz file
            output_path: Output path (defaults to removing .gz extension)

        Returns:
            Path to the decompressed file
        """
        if output_path is None:
            output_path = gz_path.with_suffix("")

        logger.info(f"Decompressing {gz_path.name}...")
        with gzip.open(gz_path, 'rb') as f_in:
            with open(output_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)

        return output_path

    def set_progress_callback(
        self, callback: Callable[[DownloadProgress], None]
    ) -> None:
        """Set a callback function for download progress updates."""
        self._progress_callback = callback

    def _download_file(
        self,
        url: str,
        output_path: Path,
        description: str = "",
    ) -> DownloadResult:
        """
        Download a file with progress tracking.

        Args:
            url: URL to download from
            output_path: Local path to save file
            description: Human-readable description for progress

        Returns:
            DownloadResult with success status and file info
        """
        progress = DownloadProgress(filename=description or output_path.name)

        try:
            # Get file size
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as response:
                progress.total_bytes = int(
                    response.headers.get("Content-Length", 0)
                )

            # Download with progress
            def reporthook(block_num: int, block_size: int, total_size: int) -> None:
                progress.downloaded_bytes = block_num * block_size
                if progress.total_bytes == 0:
                    progress.total_bytes = total_size
                if self._progress_callback:
                    self._progress_callback(progress)

            # Use temporary file then move to avoid partial downloads
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp_path = Path(tmp.name)

            urllib.request.urlretrieve(url, tmp_path, reporthook)

            # Calculate checksum
            sha256 = hashlib.sha256()
            with open(tmp_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            checksum = sha256.hexdigest()

            # Move to final location
            shutil.move(tmp_path, output_path)

            return DownloadResult(
                success=True,
                filepath=output_path,
                message=f"Downloaded {output_path.name}",
                size_bytes=output_path.stat().st_size,
                checksum=checksum,
                elapsed_seconds=progress.elapsed_seconds,
            )

        except HTTPError as e:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"HTTP Error {e.code}: {e.reason}",
            )
        except URLError as e:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"URL Error: {e.reason}",
            )
        except Exception as e:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"Download failed: {str(e)}",
            )

    def download_metadata(self, decompress: bool = True) -> DownloadResult:
        """
        Download INPHARED metadata TSV file.

        The metadata file contains:
        - Accession numbers
        - Host information
        - Taxonomy
        - Genome statistics
        - Quality metrics

        Args:
            decompress: If True, decompress the .gz file after download

        Returns:
            DownloadResult with path to the (decompressed) file
        """
        filename = INPHARED_FILES["metadata"].format(date=self.date)
        url = INPHARED_BASE_URL + filename
        output_path = self.output_dir / filename
        decompressed_path = self.output_dir / filename.replace(".gz", "")

        # Check if decompressed file exists
        if decompress and decompressed_path.exists():
            logger.info(f"Metadata file already exists: {decompressed_path}")
            return DownloadResult(
                success=True,
                filepath=decompressed_path,
                message="File already exists (decompressed)",
                size_bytes=decompressed_path.stat().st_size,
            )

        # Check if compressed file exists
        if output_path.exists() and not decompress:
            logger.info(f"Metadata file already exists: {output_path}")
            return DownloadResult(
                success=True,
                filepath=output_path,
                message="File already exists",
                size_bytes=output_path.stat().st_size,
            )

        # Download if needed
        if not output_path.exists():
            logger.info(f"Downloading INPHARED metadata from {url}")
            result = self._download_file(url, output_path, "INPHARED metadata")
            if not result.success:
                return result

        # Decompress if requested
        if decompress:
            try:
                self._decompress_gzip(output_path, decompressed_path)
                # Optionally remove compressed file
                output_path.unlink()
                return DownloadResult(
                    success=True,
                    filepath=decompressed_path,
                    message="Downloaded and decompressed",
                    size_bytes=decompressed_path.stat().st_size,
                )
            except Exception as e:
                return DownloadResult(
                    success=False,
                    filepath=None,
                    message=f"Decompression failed: {e}",
                )

        return DownloadResult(
            success=True,
            filepath=output_path,
            message="Downloaded",
            size_bytes=output_path.stat().st_size,
        )

    def download_genomes_fasta(self) -> DownloadResult:
        """
        Download INPHARED genome sequences in FASTA format.

        Note: GenBank format is no longer provided by INPHARED.
        For annotated sequences, use the full database archive.
        """
        filename = INPHARED_FILES["genomes_fasta"].format(date=self.date)
        url = INPHARED_BASE_URL + filename
        output_path = self.output_dir / filename
        decompressed_path = self.output_dir / filename.replace(".gz", "")

        if decompressed_path.exists():
            logger.info(f"FASTA file already exists: {decompressed_path}")
            return DownloadResult(
                success=True,
                filepath=decompressed_path,
                message="File already exists (decompressed)",
                size_bytes=decompressed_path.stat().st_size,
            )

        if output_path.exists():
            logger.info(f"Compressed file exists, decompressing: {output_path}")
        else:
            logger.info(f"Downloading INPHARED genomes (FASTA) from {url}")
            result = self._download_file(url, output_path, "INPHARED genomes (FASTA)")
            if not result.success:
                return result

        # Decompress
        try:
            logger.info(f"Decompressing {output_path}")
            with gzip.open(output_path, "rb") as f_in:
                with open(decompressed_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)

            output_path.unlink()

            return DownloadResult(
                success=True,
                filepath=decompressed_path,
                message="Downloaded and decompressed",
                size_bytes=decompressed_path.stat().st_size,
            )
        except Exception as e:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"Decompression failed: {str(e)}",
            )

    def download_proteins(self) -> DownloadResult:
        """
        Download INPHARED protein sequences.

        Pre-computed protein FASTA for vConTACT2 clustering.
        """
        filename = INPHARED_FILES["proteins"].format(date=self.date)
        url = INPHARED_BASE_URL + filename
        output_path = self.output_dir / filename
        decompressed_path = self.output_dir / filename.replace(".gz", "")

        if decompressed_path.exists():
            logger.info(f"Proteins file already exists: {decompressed_path}")
            return DownloadResult(
                success=True,
                filepath=decompressed_path,
                message="File already exists (decompressed)",
                size_bytes=decompressed_path.stat().st_size,
            )

        if output_path.exists():
            logger.info(f"Compressed file exists, decompressing: {output_path}")
        else:
            logger.info(f"Downloading INPHARED proteins from {url}")
            result = self._download_file(url, output_path, "INPHARED proteins")
            if not result.success:
                return result

        # Decompress
        try:
            logger.info(f"Decompressing {output_path}")
            with gzip.open(output_path, "rb") as f_in:
                with open(decompressed_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)

            output_path.unlink()

            return DownloadResult(
                success=True,
                filepath=decompressed_path,
                message="Downloaded and decompressed",
                size_bytes=decompressed_path.stat().st_size,
            )
        except Exception as e:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"Decompression failed: {str(e)}",
            )

    def download_all(self) -> dict[str, DownloadResult]:
        """
        Download all INPHARED files.

        Returns:
            Dictionary mapping file type to download result
        """
        results = {}

        results["metadata"] = self.download_metadata()
        results["genomes_fasta"] = self.download_genomes_fasta()
        results["proteins"] = self.download_proteins()

        return results

    def get_metadata_path(self) -> Path | None:
        """Get path to downloaded metadata file if it exists."""
        # Check for decompressed file first
        filename = INPHARED_FILES["metadata"].format(date=self.date).replace(".gz", "")
        path = self.output_dir / filename
        if path.exists():
            return path
        # Check for compressed file
        path = self.output_dir / INPHARED_FILES["metadata"].format(date=self.date)
        return path if path.exists() else None

    def get_fasta_path(self) -> Path | None:
        """Get path to downloaded FASTA file if it exists."""
        filename = INPHARED_FILES["genomes_fasta"].format(date=self.date).replace(".gz", "")
        path = self.output_dir / filename
        return path if path.exists() else None

    def load_metadata(self) -> pd.DataFrame | None:
        """
        Load INPHARED metadata as DataFrame.

        Returns:
            DataFrame with phage metadata or None if not downloaded
        """
        path = self.get_metadata_path()
        if path is None:
            logger.warning("Metadata not downloaded, call download_metadata() first")
            return None

        return pd.read_csv(path, sep="\t")


# =============================================================================
# NCBI Bacterial Genome Acquisition
# =============================================================================

class NCBIDownloader:
    """
    Download bacterial genomes from NCBI using the datasets CLI.

    Focuses on priority pathogens for antimicrobial resistance research,
    particularly those relevant to low- and middle-income countries.
    """

    def __init__(
        self,
        output_dir: Path | None = None,
        datasets_path: Path | str | None = None,
    ):
        """
        Initialize NCBI downloader.

        Args:
            output_dir: Directory to store downloaded genomes
            datasets_path: Path to NCBI datasets CLI executable
        """
        self.output_dir = output_dir or (RAW_DIR / "bacteria" / "ncbi")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Find datasets CLI
        if datasets_path:
            self.datasets_path = Path(datasets_path)
        else:
            self.datasets_path = self._find_datasets_cli()

        self._progress_callback: Callable[[str], None] | None = None

    def _find_datasets_cli(self) -> Path:
        """
        Find the NCBI datasets CLI executable.

        Checks:
        1. Project tools directory
        2. System PATH
        3. Common installation locations
        """
        # Check project tools directory first
        project_root = Path(__file__).resolve().parents[2]
        project_datasets = project_root / "datasets"
        if project_datasets.exists() and os.access(project_datasets, os.X_OK):
            return project_datasets

        # Check system PATH
        datasets_in_path = shutil.which("datasets")
        if datasets_in_path:
            return Path(datasets_in_path)

        # Common locations
        common_paths = [
            Path.home() / "bin" / "datasets",
            Path("/usr/local/bin/datasets"),
            Path("/opt/ncbi/datasets"),
        ]

        for path in common_paths:
            if path.exists() and os.access(path, os.X_OK):
                return path

        # Return project path even if not found (will error on use)
        return project_datasets

    def set_progress_callback(self, callback: Callable[[str], None]) -> None:
        """Set a callback for progress messages."""
        self._progress_callback = callback

    def _log_progress(self, message: str) -> None:
        """Log progress message and call callback if set."""
        logger.info(message)
        if self._progress_callback:
            self._progress_callback(message)

    def check_cli_available(self) -> bool:
        """Check if NCBI datasets CLI is available and working."""
        if not self.datasets_path.exists():
            return False

        try:
            result = subprocess.run(
                [str(self.datasets_path), "--version"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.returncode == 0
        except Exception:
            return False

    def install_cli(self) -> bool:
        """
        Download and install NCBI datasets CLI.

        Automatically detects platform and downloads appropriate binary.
        """
        import platform

        system = platform.system().lower()
        machine = platform.machine().lower()

        # Map platform to NCBI download path
        platform_map = {
            ("darwin", "x86_64"): "mac-amd64",
            ("darwin", "arm64"): "mac-arm64",
            ("linux", "x86_64"): "linux-amd64",
            ("linux", "aarch64"): "linux-arm64",
        }

        # Normalize machine names
        if machine in ("amd64", "x86-64"):
            machine = "x86_64"
        elif machine in ("arm64", "aarch64"):
            machine = "arm64" if system == "darwin" else "aarch64"

        platform_key = (system, machine)
        if platform_key not in platform_map:
            logger.error(f"Unsupported platform: {system}/{machine}")
            return False

        ncbi_platform = platform_map[platform_key]
        url = f"https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/{ncbi_platform}/datasets"

        try:
            self._log_progress(f"Downloading NCBI datasets CLI for {ncbi_platform}")

            # Download to project root
            project_root = Path(__file__).resolve().parents[2]
            output_path = project_root / "datasets"

            urllib.request.urlretrieve(url, output_path)

            # Make executable
            os.chmod(output_path, 0o755)

            self.datasets_path = output_path
            self._log_progress(f"Installed datasets CLI to {output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to install datasets CLI: {e}")
            return False

    def _fetch_accessions_for_taxon(
        self,
        taxon: str,
        assembly_level: str,
        limit: int,
    ) -> list[str]:
        """Fetch a limited list of accessions for a taxon."""
        cmd = [
            str(self.datasets_path),
            "summary",
            "genome",
            "taxon",
            taxon,
            "--report",
            "ids_only",
            "--limit",
            str(limit),
            "--as-json-lines",
        ]

        if assembly_level:
            cmd.extend(["--assembly-level", assembly_level])

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )

        if result.returncode != 0:
            logger.error("Failed to fetch accessions: %s", result.stderr.strip())
            return []

        accessions: list[str] = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            accessions.extend(self._extract_accessions(record))

        seen = set()
        ordered = []
        for acc in accessions:
            if acc not in seen:
                seen.add(acc)
                ordered.append(acc)

        return ordered[:limit]

    @staticmethod
    def _extract_accessions(record: object) -> list[str]:
        """Recursively extract assembly accessions from summary records."""
        matches: list[str] = []
        pattern = re.compile(r"(GCF|GCA)_\d+\.\d+")

        def walk(obj: object) -> None:
            if isinstance(obj, str):
                for match in pattern.finditer(obj):
                    matches.append(match.group(0))
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)
            elif isinstance(obj, dict):
                for value in obj.values():
                    walk(value)

        walk(record)
        return matches

    @staticmethod
    def _write_accessions_file(accessions: list[str], output_dir: Path) -> str:
        output_dir.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="accessions_", suffix=".txt", dir=output_dir)
        with os.fdopen(fd, "w") as handle:
            handle.write("\n".join(accessions))
        return path

    def download_pathogen_genomes(
        self,
        pathogen_key: str,
        assembly_level: str = "complete",
        limit: int | None = None,
        include_gbff: bool = True,
    ) -> DownloadResult:
        """
        Download genomes for a specific pathogen.

        Args:
            pathogen_key: Key from TARGET_PATHOGENS dict
            assembly_level: Assembly level filter (complete, chromosome, scaffold, contig)
            limit: Maximum number of genomes to download
            include_gbff: Include GenBank flat files (needed for annotation)

        Returns:
            DownloadResult with download status
        """
        if pathogen_key not in TARGET_PATHOGENS:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"Unknown pathogen: {pathogen_key}. Available: {list(TARGET_PATHOGENS.keys())}",
            )

        if not self.check_cli_available():
            self._log_progress("datasets CLI not found, attempting to install...")
            if not self.install_cli():
                return DownloadResult(
                    success=False,
                    filepath=None,
                    message="NCBI datasets CLI not available and could not be installed",
                )

        pathogen = TARGET_PATHOGENS[pathogen_key]
        taxon = pathogen["taxon"]

        # Prepare output path
        safe_name = pathogen_key.replace(" ", "_")
        output_zip = self.output_dir / f"{safe_name}.zip"
        output_dir = self.output_dir / safe_name

        if output_dir.exists() and any(output_dir.iterdir()):
            self._log_progress(f"Genomes already downloaded for {taxon}")
            return DownloadResult(
                success=True,
                filepath=output_dir,
                message="Genomes already exist",
            )

        include_arg = "genome,gff3,gbff" if include_gbff else "genome,gff3"

        if limit:
            self._log_progress(f"Fetching {limit} accessions for {taxon}...")
            accessions = self._fetch_accessions_for_taxon(
                taxon=taxon,
                assembly_level=assembly_level,
                limit=limit,
            )
            if not accessions:
                return DownloadResult(
                    success=False,
                    filepath=None,
                    message="No accessions returned for requested taxon/limit",
                )

            accessions_file = self._write_accessions_file(accessions, output_dir)

            self._log_progress(f"Downloading {len(accessions)} accessions for {taxon}...")
            cmd = [
                str(self.datasets_path),
                "download",
                "genome",
                "accession",
                "--inputfile",
                accessions_file,
                "--assembly-level",
                assembly_level,
                "--include",
                include_arg,
                "--filename",
                str(output_zip),
            ]
        else:
            # Build command without limit
            cmd = [
                str(self.datasets_path),
                "download",
                "genome",
                "taxon",
                taxon,
                "--assembly-level",
                assembly_level,
                "--include",
                include_arg,
                "--filename",
                str(output_zip),
            ]

        self._log_progress(f"Downloading {taxon} genomes...")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600,  # 1 hour timeout for large downloads
            )

            if result.returncode != 0:
                return DownloadResult(
                    success=False,
                    filepath=None,
                    message=f"Download failed: {result.stderr}",
                )

            # Extract zip
            if output_zip.exists():
                self._log_progress(f"Extracting {output_zip}")
                shutil.unpack_archive(output_zip, output_dir)

                # Optionally remove zip to save space
                # output_zip.unlink()

            return DownloadResult(
                success=True,
                filepath=output_dir,
                message=f"Downloaded {taxon} genomes to {output_dir}",
            )

        except subprocess.TimeoutExpired:
            return DownloadResult(
                success=False,
                filepath=None,
                message="Download timed out (1 hour limit)",
            )
        except Exception as e:
            return DownloadResult(
                success=False,
                filepath=None,
                message=f"Download failed: {str(e)}",
            )

    def download_all_priority_pathogens(
        self,
        assembly_level: str = "complete",
        limit_per_pathogen: int | None = None,
    ) -> dict[str, DownloadResult]:
        """
        Download genomes for all priority pathogens.

        Args:
            assembly_level: Assembly level filter
            limit_per_pathogen: Max genomes per pathogen

        Returns:
            Dict mapping pathogen key to download result
        """
        results = {}

        for pathogen_key in TARGET_PATHOGENS:
            self._log_progress(f"Processing {pathogen_key}")
            results[pathogen_key] = self.download_pathogen_genomes(
                pathogen_key,
                assembly_level=assembly_level,
                limit=limit_per_pathogen,
            )

        return results

    def list_downloaded_genomes(self, pathogen_key: str) -> list[Path]:
        """
        List all downloaded genome files for a pathogen.

        Returns:
            List of paths to genome files (FASTA/GenBank)
        """
        safe_name = pathogen_key.replace(" ", "_")
        pathogen_dir = self.output_dir / safe_name

        if not pathogen_dir.exists():
            return []

        genomes = []
        for ext in (".fna", ".fasta", ".fa", ".gbff", ".gb"):
            genomes.extend(pathogen_dir.rglob(f"*{ext}"))

        return sorted(genomes)

    def get_assembly_report(self, pathogen_key: str) -> pd.DataFrame | None:
        """
        Load NCBI assembly report for downloaded genomes.

        Returns:
            DataFrame with assembly metadata
        """
        safe_name = pathogen_key.replace(" ", "_")
        pathogen_dir = self.output_dir / safe_name

        # Look for assembly report
        report_files = list(pathogen_dir.rglob("assembly_data_report.jsonl"))
        if not report_files:
            return None

        records = []
        for report_file in report_files:
            with open(report_file) as f:
                for line in f:
                    records.append(json.loads(line))

        return pd.DataFrame(records)


# =============================================================================
# Combined Data Acquisition Manager
# =============================================================================

class DataAcquisitionManager:
    """
    Unified interface for all data acquisition operations.

    Coordinates downloading from multiple sources and maintains
    a manifest of available data.
    """

    def __init__(self, data_dir: Path | None = None):
        """
        Initialize data acquisition manager.

        Args:
            data_dir: Base directory for all data
        """
        self.data_dir = data_dir or DATA_DIR
        self.raw_dir = self.data_dir / "raw"

        self.inphared = INPHAREDDownloader(
            output_dir=self.raw_dir / "phages" / "inphared"
        )
        self.ncbi = NCBIDownloader(
            output_dir=self.raw_dir / "bacteria" / "ncbi"
        )

        self.manifest_path = self.data_dir / "data_manifest.json"

    def download_all_phage_data(self) -> dict[str, DownloadResult]:
        """Download all INPHARED phage data."""
        return self.inphared.download_all()

    def download_all_bacteria_data(
        self,
        limit_per_pathogen: int | None = None,
    ) -> dict[str, DownloadResult]:
        """Download genomes for all priority pathogens."""
        return self.ncbi.download_all_priority_pathogens(
            limit_per_pathogen=limit_per_pathogen
        )

    def download_all(
        self,
        include_phages: bool = True,
        include_bacteria: bool = True,
        bacteria_limit: int | None = None,
    ) -> dict[str, dict[str, DownloadResult]]:
        """
        Download all required data.

        Args:
            include_phages: Download INPHARED phage data
            include_bacteria: Download NCBI bacterial genomes
            bacteria_limit: Limit genomes per bacterial pathogen

        Returns:
            Nested dict with results by source and file type
        """
        results = {}

        if include_phages:
            logger.info("Downloading phage data from INPHARED...")
            results["inphared"] = self.download_all_phage_data()

        if include_bacteria:
            logger.info("Downloading bacterial genomes from NCBI...")
            results["ncbi"] = self.download_all_bacteria_data(
                limit_per_pathogen=bacteria_limit
            )

        # Update manifest
        self._update_manifest(results)

        return results

    def _update_manifest(self, results: dict) -> None:
        """Update data manifest with download results."""
        manifest = {
            "last_updated": datetime.now().isoformat(),
            "downloads": {},
        }

        # Load existing manifest if present
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                manifest = json.load(f)

        manifest["last_updated"] = datetime.now().isoformat()

        for source, source_results in results.items():
            if source not in manifest["downloads"]:
                manifest["downloads"][source] = {}

            for file_type, result in source_results.items():
                manifest["downloads"][source][file_type] = {
                    "success": result.success,
                    "path": str(result.filepath) if result.filepath else None,
                    "message": result.message,
                    "size_bytes": result.size_bytes,
                    "timestamp": datetime.now().isoformat(),
                }

        with open(self.manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    def get_data_summary(self) -> dict:
        """
        Get summary of available data.

        Returns:
            Dict with counts and paths of available data
        """
        summary = {
            "phages": {
                "metadata_available": self.inphared.get_metadata_path() is not None,
                "genbank_available": self.inphared.get_genbank_path() is not None,
            },
            "bacteria": {},
        }

        for pathogen_key in TARGET_PATHOGENS:
            genomes = self.ncbi.list_downloaded_genomes(pathogen_key)
            summary["bacteria"][pathogen_key] = {
                "count": len(genomes),
                "available": len(genomes) > 0,
            }

        return summary

    def get_phage_metadata(self) -> pd.DataFrame | None:
        """Get INPHARED phage metadata as DataFrame."""
        return self.inphared.load_metadata()

    def get_bacteria_metadata(self, pathogen_key: str) -> pd.DataFrame | None:
        """Get NCBI assembly report for a pathogen."""
        return self.ncbi.get_assembly_report(pathogen_key)


# =============================================================================
# CLI Functions
# =============================================================================

def print_progress(progress: DownloadProgress) -> None:
    """Print download progress to console."""
    bar_width = 40
    filled = int(bar_width * progress.percent / 100)
    bar = "=" * filled + "-" * (bar_width - filled)

    print(
        f"\r[{bar}] {progress.percent:.1f}% "
        f"({progress.downloaded_bytes / 1024 / 1024:.1f} MB) "
        f"@ {progress.speed_mbps:.2f} MB/s",
        end="",
        flush=True,
    )


def main():
    """CLI entry point for data acquisition."""
    import argparse

    parser = argparse.ArgumentParser(
        description="PhaGenius Data Acquisition Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # INPHARED download command
    inphared_parser = subparsers.add_parser(
        "inphared", help="Download INPHARED phage database"
    )
    inphared_parser.add_argument(
        "--date", help="INPHARED release date (e.g., 1Jul2024)"
    )
    inphared_parser.add_argument(
        "--output-dir", type=Path, help="Output directory"
    )
    inphared_parser.add_argument(
        "--file",
        choices=["metadata", "genomes_gb", "genomes_fasta", "proteins", "all"],
        default="all",
        help="Which file to download",
    )

    # NCBI download command
    ncbi_parser = subparsers.add_parser(
        "ncbi", help="Download NCBI bacterial genomes"
    )
    ncbi_parser.add_argument(
        "--pathogen",
        choices=list(TARGET_PATHOGENS.keys()) + ["all"],
        default="all",
        help="Which pathogen to download",
    )
    ncbi_parser.add_argument(
        "--limit", type=int, help="Max genomes per pathogen"
    )
    ncbi_parser.add_argument(
        "--assembly-level",
        choices=["complete", "chromosome", "scaffold", "contig"],
        default="complete",
        help="Assembly level filter",
    )

    # Summary command
    subparsers.add_parser("summary", help="Show data summary")

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.command == "inphared":
        downloader = INPHAREDDownloader(
            output_dir=args.output_dir,
            date=args.date,
        )
        downloader.set_progress_callback(print_progress)

        if args.file == "all":
            results = downloader.download_all()
            print()  # Newline after progress bar
            for name, result in results.items():
                status = "OK" if result.success else "FAILED"
                print(f"{name}: {status} - {result.message}")
        else:
            method = getattr(downloader, f"download_{args.file}")
            result = method()
            print()
            print(f"{'OK' if result.success else 'FAILED'}: {result.message}")

    elif args.command == "ncbi":
        downloader = NCBIDownloader()

        if args.pathogen == "all":
            results = downloader.download_all_priority_pathogens(
                assembly_level=args.assembly_level,
                limit_per_pathogen=args.limit,
            )
            for pathogen, result in results.items():
                status = "OK" if result.success else "FAILED"
                print(f"{pathogen}: {status} - {result.message}")
        else:
            result = downloader.download_pathogen_genomes(
                args.pathogen,
                assembly_level=args.assembly_level,
                limit=args.limit,
            )
            print(f"{'OK' if result.success else 'FAILED'}: {result.message}")

    elif args.command == "summary":
        manager = DataAcquisitionManager()
        summary = manager.get_data_summary()

        print("\n=== PhaGenius Data Summary ===\n")

        print("PHAGE DATA (INPHARED):")
        print(f"  Metadata: {'Available' if summary['phages']['metadata_available'] else 'Not downloaded'}")
        print(f"  GenBank:  {'Available' if summary['phages']['genbank_available'] else 'Not downloaded'}")

        print("\nBACTERIAL DATA (NCBI):")
        for pathogen, info in summary["bacteria"].items():
            status = f"{info['count']} genomes" if info["available"] else "Not downloaded"
            print(f"  {pathogen}: {status}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
