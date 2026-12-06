"""
vcf_parser.py
--------------
Lightweight VCF (Variant Call Format) reader for WeNome.

We deliberately avoid heavy dependencies like cyvcf2 (which needs compiled
htslib) since the goal is a project that runs anywhere, including plain
VS Code + pip, with no GPU and no system-level build tools required.

A VCF file is really just a tab-separated file with a header. We only need
a handful of fields to do pharmacogenomic lookups:
    CHROM, POS, ID (rsid), REF, ALT, INFO (contains GENE=...), FORMAT, SAMPLE (contains GT)
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class Variant:
    chrom: str
    pos: int
    rsid: str
    ref: str
    alt: str
    gene: Optional[str]
    genotype_raw: str  # e.g. "0/1", "1/1"

    def zygosity(self) -> str:
        """Classify the raw GT call into a human-readable zygosity label."""
        alleles = self.genotype_raw.replace("|", "/").split("/")
        if len(alleles) != 2:
            return "unknown"
        a, b = alleles
        if a == "0" and b == "0":
            return "homozygous_reference"
        if a == b:
            return "homozygous_alternate"
        return "heterozygous"


def parse_vcf(file_path: str) -> Dict[str, Variant]:
    """
    Parse a VCF file and return a dict keyed by rsid -> Variant.

    Any file that isn't a real rsid-bearing row (e.g. missing '.' IDs) is
    skipped for lookup purposes but the parser won't crash on it.
    """
    variants: Dict[str, Variant] = {}

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                # header row, skip
                continue

            fields = line.split("\t")
            if len(fields) < 10:
                continue

            chrom, pos, rsid, ref, alt, qual, filt, info, fmt, sample = fields[:10]

            gene = None
            for kv in info.split(";"):
                if kv.startswith("GENE="):
                    gene = kv.split("=", 1)[1]

            # FORMAT tells us the order of fields in SAMPLE (e.g. "GT")
            fmt_keys = fmt.split(":")
            sample_vals = sample.split(":")
            gt = "unknown"
            if "GT" in fmt_keys:
                gt = sample_vals[fmt_keys.index("GT")]

            key = rsid if rsid and rsid != "." else f"{chrom}:{pos}"
            variants[key] = Variant(
                chrom=chrom,
                pos=int(pos) if pos.isdigit() else -1,
                rsid=key,
                ref=ref,
                alt=alt,
                gene=gene,
                genotype_raw=gt,
            )

    return variants


def get_genotype_for_gene(variants: Dict[str, Variant], gene: str) -> Optional[Variant]:
    """Find the parsed variant belonging to a given gene symbol."""
    for v in variants.values():
        if v.gene and v.gene.upper() == gene.upper():
            return v
    return None


if __name__ == "__main__":
    # quick manual test
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_vcf/demo_patient.vcf"
    parsed = parse_vcf(path)
    for rsid, v in parsed.items():
        print(f"{rsid:15s} gene={v.gene or '-':10s} GT={v.genotype_raw:5s} -> {v.zygosity()}")
