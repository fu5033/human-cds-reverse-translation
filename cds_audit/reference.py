import gzip
import hashlib
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate, product
from pathlib import Path

import numpy as np


RELEASE = "GCF_000001405.40-RS_2023_03"
FILENAME = "GCF_000001405.40_GRCh38.p14_cds_from_genomic.fna.gz"
SOURCE = f"https://ftp.ncbi.nlm.nih.gov/genomes/all/annotation_releases/9606/{RELEASE}/{FILENAME}"
SOURCE_SHA256 = "50f246d9df9dde2ac69ab7f2410c37986d1984ef4ac408e5968bc74cbc7e1c4c"
RADIUS = 32
MIN_CDS_LENGTH_WITH_STOP = 19
SPLIT_SEED = 2026
SITE_SEED = 2026

TRIPLETS = tuple(map("".join, product("TCAG", repeat=3)))
GENETIC_CODE = dict(zip(TRIPLETS, "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG", strict=True))
CODONS = tuple(sorted(codon for codon in TRIPLETS if GENETIC_CODE[codon] != "*"))
AMINO_ACIDS = tuple(sorted(set(GENETIC_CODE.values()) - {"*"}))
CODON_TO_AA = np.array([AMINO_ACIDS.index(GENETIC_CODE[codon]) for codon in CODONS])
SYNONYMS = np.arange(len(AMINO_ACIDS))[:, None] == CODON_TO_AA[None, :]
CODON_BASES = np.array([["ACGT".index(base) for base in codon] for codon in CODONS])
CODON_INDEX = {codon: index for index, codon in enumerate(CODONS)}
SENSE_IDS = np.array([CODON_INDEX.get(codon, -1) for codon in TRIPLETS])
BASE_IDS = np.full(256, -1, dtype=np.int16)
BASE_IDS[list(b"TCAG")] = np.arange(4)

PRIMARY_CHROMOSOMES = {f"NC_{number:06d}" for number in range(1, 25)}
FEATURE = re.compile(r"\[([^=\[\]]+)=([^\]]*)\]")
GENE = re.compile(r"(?:^|,)GeneID:(\d+)(?:,|$)")


@dataclass(frozen=True, slots=True)
class Site:
    gene: str
    digest: str
    codons: np.ndarray
    length: int


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def fasta_records(handle):
    header = None
    chunks = []
    for line in handle:
        line = line.strip()
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(chunks).upper()
            header, chunks = line[1:], []
        elif header is not None:
            chunks.append(line)
    if header is not None:
        yield header, "".join(chunks).upper()


def native_site(header, sequence):
    record = header.split(maxsplit=1)[0]
    features = dict(FEATURE.findall(header))
    chromosome = record.removeprefix("lcl|").split(".", 1)[0]
    if chromosome not in PRIMARY_CHROMOSOMES:
        return None, "not_primary_nuclear"
    if not features.get("protein_id", "").startswith("NP_"):
        return None, "not_refseq_np"
    gene = GENE.search(features.get("db_xref", ""))
    if gene is None:
        return None, "missing_gene_id"
    location = features.get("location", "")
    if (
        not location or "<" in location or ">" in location
        or features.keys() & {"exception", "transl_except", "partial", "pseudo", "pseudogene"}
        or features.get("transl_table", "1") != "1"
        or features.get("codon_start", "1") != "1"
    ):
        return None, "nonstandard_annotation"
    if len(sequence) % 3 or not sequence.startswith("ATG") or GENETIC_CODE.get(sequence[-3:]) != "*":
        return None, "invalid_cds_boundaries"
    if len(sequence) // 3 < MIN_CDS_LENGTH_WITH_STOP:
        return None, "too_short_for_window"

    raw = sequence.encode("ascii")
    bases = BASE_IDS[np.frombuffer(raw, dtype=np.uint8)]
    if (bases < 0).any():
        return None, "ambiguous_base"
    tokens = SENSE_IDS[16 * bases[:-3:3] + 4 * bases[1:-3:3] + bases[2:-3:3]]
    if (tokens < 0).any():
        return None, "internal_stop"

    return Site(gene.group(1), hashlib.sha256(raw[:-3]).hexdigest(), tokens.astype(np.int16), len(tokens)), None


def load_reference(path):
    digest = sha256(path)
    if digest != SOURCE_SHA256:
        raise ValueError(f"参考文件 SHA-256 不匹配：{digest}；仅接受 {RELEASE} 的固定文件。")
    exclusions = Counter()
    sites = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for header, sequence in fasta_records(handle):
            site, reason = native_site(header, sequence)
            if site is None:
                exclusions[reason] += 1
                continue
            key = site.gene, site.digest
            if key in sites:
                exclusions["duplicate_within_gene"] += 1
            else:
                sites[key] = site
    return list(sites.values()), dict(exclusions)


def gene_components(sites):
    parents = {site.gene: site.gene for site in sites}
    first_gene = {}

    def root(gene):
        while parents[gene] != gene:
            parents[gene] = parents[parents[gene]]
            gene = parents[gene]
        return gene

    for site in sites:
        donor = first_gene.setdefault(site.digest, site.gene)
        parents[root(site.gene)] = root(donor)

    components = defaultdict(list)
    for gene in sorted(parents, key=int):
        components[root(gene)].append(gene)
    return sorted(components.values(), key=lambda group: int(group[0]))


def reserve_tenth(groups, seed, keep):
    if len(groups) <= keep:
        raise ValueError("独立基因组不足，无法划分 90/10。")
    groups = list(groups)
    random.Random(seed).shuffle(groups)
    counts = list(accumulate(map(len, groups)))
    boundary = min(range(len(groups) - keep), key=lambda index: abs(10 * counts[index] - counts[-1])) + 1
    return groups[boundary:], groups[:boundary]


def split_reference(sites):
    components = gene_components(sites)
    outer_train, held_out = reserve_tenth(components, SPLIT_SEED, keep=2)
    fit, dev = reserve_tenth(outer_train, SPLIT_SEED + 1, keep=1)
    gene_ids = {
        name: sorted((gene for group in groups for gene in group), key=int)
        for name, groups in (("fit", fit), ("dev", dev), ("held_out", held_out))
    }
    membership = {gene: name for name, genes in gene_ids.items() for gene in genes}
    partitions = {name: [] for name in gene_ids}
    digest_owner = {}
    for site in sites:
        name = membership[site.gene]
        if digest_owner.setdefault(site.digest, name) != name:
            raise ValueError("检测到完全相同的 CDS 跨集合。")
        partitions[name].append(site)
    return partitions, gene_ids, len(components)
